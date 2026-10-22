import AppKit
import Foundation
import UniformTypeIdentifiers

struct Choice: Codable, Identifiable {
    let id: String
    let title: String
    var detail: String? = nil
}
struct PolicyChoice: Codable, Identifiable {
    let id: String
    let title: String
    let detail: String
    let manifest: String
}
struct Catalog: Codable {
    let version: Int
    let models: [PolicyChoice]
    let characters: [Choice]
    let stages: [Choice]

    static func load(_ root: URL) throws -> Catalog {
        let data = try Data(contentsOf: root.appendingPathComponent("models.json"))
        let catalog = try JSONDecoder().decode(Catalog.self, from: data)
        guard catalog.version == 1, Set(catalog.models.map(\.id)) == ["o65", "pi_ref", "o59"],
              !catalog.characters.isEmpty, !catalog.stages.isEmpty,
              catalog.models.allSatisfy({ !$0.manifest.hasPrefix("/") && !$0.manifest.split(separator: "/").contains("..") }) else {
            throw SettingsError.invalid
        }
        return catalog
    }
}
enum SettingsError: LocalizedError {
    case invalid
    var errorDescription: String? { "HAL Play settings or bundled models are invalid." }
}
struct PlaySettings: Codable, Equatable {
    var version = 4
    var slippi = ""
    var iso = ""
    var mode = "play"
    var character = "FOX"
    var player1_character = "FOX"
    var player1_sd_stocks = 0
    var player2_sd_stocks = 0
    var stage = "BATTLEFIELD"
    var model = "o65"
    var lambda_value = 1.0
    var percentile = 0.95
    var o59_timing = "6/3"

    static func load(_ url: URL, catalog: Catalog) throws -> PlaySettings {
        guard FileManager.default.fileExists(atPath: url.path) else { return PlaySettings() }
        let data = try Data(contentsOf: url)
        guard var raw = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let version = raw["version"] as? Int, CFGetTypeID(raw["version"] as CFTypeRef) != CFBooleanGetTypeID() else {
            throw SettingsError.invalid
        }
        let fields: Set<String> = ["version", "slippi", "iso", "mode", "character", "stage"]
        let v2 = fields.union(["model", "lambda_value", "percentile"])
        let v3 = v2.union(["player1_character", "player1_sd_stocks", "player2_sd_stocks"])
        let v4 = v3.union(["o59_timing"])
        guard (1...4).contains(version), Set(raw.keys) == [fields, v2, v3, v4][version - 1] else { throw SettingsError.invalid }
        if version < 2 { raw["model"] = "o65"; raw["lambda_value"] = 1.0; raw["percentile"] = 0.95 }
        if version < 3 { raw["player1_character"] = raw["character"]; raw["player1_sd_stocks"] = 0; raw["player2_sd_stocks"] = 0 }
        if version < 4 { raw["o59_timing"] = "6/3" }
        raw["version"] = 4
        let settings = try JSONDecoder().decode(PlaySettings.self, from: JSONSerialization.data(withJSONObject: raw))
        guard settings.lambda_value.isFinite, (0.01...100).contains(settings.lambda_value),
              settings.percentile.isFinite, (0.1...0.999).contains(settings.percentile),
              (0...4).contains(settings.player1_sd_stocks), (0...4).contains(settings.player2_sd_stocks),
              ["4/2", "6/3"].contains(settings.o59_timing),
              ["play", "watch"].contains(settings.mode),
              catalog.characters.contains(where: { $0.id == settings.character }),
              catalog.characters.contains(where: { $0.id == settings.player1_character }),
              catalog.stages.contains(where: { $0.id == settings.stage }),
              catalog.models.contains(where: { $0.id == settings.model }) else { throw SettingsError.invalid }
        return settings
    }
    func save(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: url, options: .atomic)
    }
}

@MainActor
final class MatchController: ObservableObject {
    @Published var settings: PlaySettings
    @Published var status = "Ready for your next match"
    @Published var running = false
    @Published var stopping = false
    @Published var waiting = false
    private var completedGame = 0
    private var requestedGame = 0
    @Published var failed = false
    let catalog: Catalog
    let directory: URL
    let resources: URL
    private let runtime: URL
    private var process: Process?
    private var output: URL?
    private var log: FileHandle?
    private var timer: Timer?
    private var stoppedAt: Date?
    private var restarting = false
    private var conditionRevision = 0
    private var sentCondition: [Double]?
    var onStopped: (() -> Void)?

    init(resources: URL, runtime: URL, directory: URL) throws {
        self.resources = resources; self.runtime = runtime; self.directory = directory
        catalog = try Catalog.load(resources)
        settings = try PlaySettings.load(directory.appendingPathComponent("settings.json"), catalog: catalog)
        let installed = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/Slippi Launcher/netplay/Slippi Dolphin.app")
        if settings.slippi.isEmpty && FileManager.default.fileExists(atPath: installed.path) { settings.slippi = installed.path }
    }
    var ready: Bool { !settings.slippi.isEmpty && !settings.iso.isEmpty }
    var selectedPolicy: PolicyChoice { catalog.models.first(where: { $0.id == settings.model })! }
    func persist() throws {
        try settings.save(directory.appendingPathComponent("settings.json"))
        if process != nil, let output, sentCondition != [settings.lambda_value, settings.percentile] {
            conditionRevision += 1
            try publishConditioning(output, revision: conditionRevision)
        }
    }
    private func publishConditioning(_ output: URL, revision: Int) throws {
        struct Message: Encodable {
            let version = 1
            let revision: Int
            let lambda_value: Double
            let percentile: Double
        }
        let message = Message(revision: revision, lambda_value: settings.lambda_value, percentile: settings.percentile)
        try JSONEncoder().encode(message).write(to: output.appendingPathComponent("conditioning.json"), options: .atomic)
        sentCondition = [settings.lambda_value, settings.percentile]
    }

    func chooseFile(slippi: Bool) {
        let panel = NSOpenPanel()
        panel.title = slippi ? "Choose Slippi Dolphin" : "Choose your Melee disc image"
        panel.canChooseDirectories = false; panel.canChooseFiles = true; panel.allowsMultipleSelection = false
        panel.treatsFilePackagesAsDirectories = false
        let types = ["iso", "ciso", "gcm"].compactMap { UTType(filenameExtension: $0, conformingTo: .data) }
        guard slippi || types.count == 3 else { show(SettingsError.invalid); return }
        panel.allowedContentTypes = slippi ? [.application] : types
        if panel.runModal() == .OK, let url = panel.url {
            if slippi { settings.slippi = url.path } else { settings.iso = url.path }
            do { try persist() } catch { show(error) }
        }
    }
    func show(_ error: Error) { failed = true; status = error.localizedDescription }
    func start() {
        if process != nil {
            guard waiting, let output else { return }
            do {
                try persist()
                struct Request: Encodable {
                    let version = 1
                    let revision: Int
                    let character: String
                    let player1_character: String
                    let player1_sd_stocks: Int
                    let player2_sd_stocks: Int
                    let stage: String
                }
                let request = Request(revision: completedGame, character: settings.character,
                                      player1_character: settings.player1_character, player1_sd_stocks: settings.player1_sd_stocks,
                                      player2_sd_stocks: settings.player2_sd_stocks, stage: settings.stage)
                try JSONEncoder().encode(request).write(to: output.appendingPathComponent("next-game.json"), options: .atomic)
                requestedGame = completedGame; waiting = false; status = "Starting next game..."
            } catch { show(error) }
            return
        }
        guard ready else { return }
        do {
            try persist()
            let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
            let output = directory.appendingPathComponent("matches/\(stamp)-\(UUID().uuidString.prefix(6))")
            try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            conditionRevision = 0
            try publishConditioning(output, revision: 0)
            let logURL = output.appendingPathComponent("match.log")
            guard FileManager.default.createFile(atPath: logURL.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
            let handle = try FileHandle(forWritingTo: logURL)
            let worker = Process()
            worker.executableURL = runtime
            worker.arguments = ["--worker", directory.appendingPathComponent("settings.json").path,
                                resources.appendingPathComponent(selectedPolicy.manifest).path, output.path]
            worker.standardOutput = handle; worker.standardError = handle
            worker.terminationHandler = { [weak self] completed in
                guard let owner = self else { return }
                let pid = completed.processIdentifier
                DispatchQueue.main.async {
                    guard owner.process?.processIdentifier == pid else { return }
                    owner.poll()
                }
            }
            do { try worker.run() } catch { try? handle.close(); throw error }
            self.output = output; self.log = handle; process = worker
            running = true; stopping = false; waiting = false; completedGame = 0; requestedGame = 0; failed = false; stoppedAt = nil
            status = "Preparing \(selectedPolicy.title)..."
            let timer = Timer(timeInterval: 0.1, repeats: true) { [weak self] _ in
                guard let owner = self else { return }
                DispatchQueue.main.async { owner.poll() }
            }
            self.timer = timer
            RunLoop.main.add(timer, forMode: .common)
        } catch { show(error) }
    }
    func stop(rematch: Bool = false) {
        if rematch && waiting { start(); return }
        restarting = rematch
        guard let worker = process else { if rematch { start() }; return }
        if stoppedAt == nil {
            stoppedAt = Date(); stopping = true; status = rematch ? "Preparing a rematch..." : "Finishing match..."
            if kill(worker.processIdentifier, SIGTERM) != 0 && errno != ESRCH {
                show(NSError(domain: NSPOSIXErrorDomain, code: Int(errno)))
            }
        }
    }
    private func dolphinPID() -> Int32? {
        guard let output, let text = try? String(contentsOf: output.appendingPathComponent("dolphin.pid")),
              let pid = Int32(text), pid > 1 else { return nil }
        return pid
    }
    func forceStop() {
        guard let worker = process else { return }
        if let pid = dolphinPID() { kill(-pid, SIGKILL) }
        kill(-worker.processIdentifier, SIGKILL)
        if worker.isRunning { kill(worker.processIdentifier, SIGKILL) }
    }
    func poll() {
        guard let worker = process else { return }
        if worker.isRunning {
            if let stoppedAt, Date().timeIntervalSince(stoppedAt) >= 3 { forceStop(); return }
            if !stopping, let output {
                struct State: Decodable { let version: Int; let state: String; let game: Int }
                if let data = try? Data(contentsOf: output.appendingPathComponent("session-state.json")),
                   let state = try? JSONDecoder().decode(State.self, from: data), state.version == 1 {
                    completedGame = state.game
                    waiting = state.state == "waiting" && state.game > requestedGame
                    if waiting { status = "Game finished. Choose characters and stage, then start another."; return }
                }
                let replays = (try? FileManager.default.contentsOfDirectory(atPath: output.appendingPathComponent("replays").path)) ?? []
                if replays.contains(where: { $0.hasSuffix(".slp") }) { status = settings.mode == "watch" ? "Watching bots" : "Match in progress" }
                else if dolphinPID() != nil { status = settings.mode == "play" ? "Choose your character in Dolphin" : "Starting Dolphin..." }
            }
            return
        }
        let code = worker.terminationStatus
        exerciseNote("Worker exited with code \(code)")
        forceStop(); process = nil; output = nil; running = false; stopping = false; waiting = false
        try? log?.close(); log = nil; timer?.invalidate(); timer = nil
        failed = code != 0 && stoppedAt == nil
        status = failed ? "The match stopped. Open logs for details." : "Ready for another match"
        stoppedAt = nil
        let again = restarting; restarting = false
        if let onStopped { self.onStopped = nil; onStopped() }
        else if again { start() }
    }
    func openLogs() {
        do { try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true); NSWorkspace.shared.open(directory) }
        catch { show(error) }
    }
}
