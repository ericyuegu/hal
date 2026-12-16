import AppKit
import Foundation
import UniformTypeIdentifiers

func practiceEmulator(saved: String, helper: URL) -> String {
    let previous = URL(fileURLWithPath: saved)
    if saved.isEmpty || !FileManager.default.fileExists(atPath: saved) ||
        (previous.lastPathComponent == "Slippi Local.app" &&
         ["HAL", "Helpers"].contains(previous.deletingLastPathComponent().lastPathComponent)) {
        return helper.path
    }
    return saved
}

struct Choice: Codable, Identifiable {
    let id: String
    let title: String
    var detail: String?
    let searchText: String
    enum CodingKeys: String, CodingKey { case id, title, detail }
    init(id: String, title: String, detail: String? = nil) {
        self.id = id; self.title = title; self.detail = detail
        self.searchText = (title + " " + id).lowercased()
    }
    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.init(id: try values.decode(String.self, forKey: .id), title: try values.decode(String.self, forKey: .title),
                  detail: try values.decodeIfPresent(String.self, forKey: .detail))
    }
}
func matchingChoices(_ choices: [Choice], query: String) -> [Choice] {
    let query = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return Array(choices.lazy.filter { query.isEmpty || $0.searchText.contains(query) }.prefix(100))
}
func validIdentitySelection(_ value: String) -> Bool {
    value == "masked" || ["rank:PLATINUM", "rank:DIAMOND", "rank:MASTER"].contains(value) ||
        (value.hasPrefix("code:") && value.count > 5 && value == value.trimmingCharacters(in: .whitespacesAndNewlines) &&
         !value.unicodeScalars.contains(where: { $0.value < 32 }))
}
func parsePercentile(_ text: String) throws -> Double {
    guard let value = Double(text.trimmingCharacters(in: .whitespacesAndNewlines)), value.isFinite,
          (0.1...0.999).contains(value) else { throw SettingsError.invalid }
    return value
}
struct PolicyChoice: Codable, Identifiable {
    let id: String
    let title: String
    let detail: String
    let manifest: String
    let identities: [Choice]
}
struct Catalog: Codable {
    let version: Int
    let models: [PolicyChoice]
    let characters: [Choice]
    let stages: [Choice]

    static func load(_ root: URL) throws -> Catalog {
        let data = try Data(contentsOf: root.appendingPathComponent("models.json"))
        let catalog = try JSONDecoder().decode(Catalog.self, from: data)
        guard catalog.version == 3, catalog.models.count == 4,
              Set(catalog.models.map(\.id)) == ["o65", "pi_ref", "o59", "u3584"],
              !catalog.characters.isEmpty, !catalog.stages.isEmpty,
              catalog.models.allSatisfy({ !$0.manifest.hasPrefix("/") && !$0.manifest.split(separator: "/").contains("..") &&
                  $0.identities.first?.id == "masked" && Set($0.identities.map(\.id)).count == $0.identities.count &&
                  $0.identities.allSatisfy({ validIdentitySelection($0.id) }) }) else {
            throw SettingsError.invalid
        }
        return catalog
    }
}
enum SettingsError: LocalizedError {
    case invalid
    var errorDescription: String? { "HAL settings or bundled models are invalid." }
}
struct PlaySettings: Codable, Equatable {
    var version = 7
    var u3584_replan = 4
    var uncapped = false
    var slippi = ""
    var iso = ""
    var mode = "play"
    var character = "FOX"
    var player1_character = "CPTFALCON"
    var player1_sd_stocks = 0
    var player2_sd_stocks = 0
    var stage = "BATTLEFIELD"
    var model = "o59"
    var lambda_value = 1.0
    var percentile = 0.95
    var o59_timing = "3/3"
    var player1_identity = "masked"
    var player2_identity = "masked"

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
        let v5 = v4.union(["player1_identity", "player2_identity"])
        let v6 = v5.union(["uncapped"])
        guard (1...7).contains(version), Set(raw.keys) == [fields, v2, v3, v4, v5, v6, v6.union(["u3584_replan"])][version - 1] else { throw SettingsError.invalid }
        if version < 2 { raw["model"] = "o65"; raw["lambda_value"] = 1.0; raw["percentile"] = 0.95 }
        if version < 3 { raw["player1_character"] = raw["character"]; raw["player1_sd_stocks"] = 0; raw["player2_sd_stocks"] = 0 }
        if version < 4 { raw["o59_timing"] = "6/3" }
        if version < 5 { raw["player1_identity"] = "masked"; raw["player2_identity"] = "masked" }
        if version < 6 { raw["uncapped"] = false }
        if version < 7 { raw["u3584_replan"] = 4 }
        raw["version"] = 7
        let settings = try JSONDecoder().decode(PlaySettings.self, from: JSONSerialization.data(withJSONObject: raw))
        guard (1...4).contains(settings.u3584_replan), settings.lambda_value.isFinite, (0.01...100).contains(settings.lambda_value),
              settings.percentile.isFinite, (0.1...0.999).contains(settings.percentile),
              (0...4).contains(settings.player1_sd_stocks), (0...4).contains(settings.player2_sd_stocks),
              ["2/1", "2/2", "3/3", "4/2", "6/3", "8/4"].contains(settings.o59_timing),
              validIdentitySelection(settings.player1_identity), validIdentitySelection(settings.player2_identity),
              ["play", "watch", "cpu"].contains(settings.mode),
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
    @Published var autoRematch = true
    @Published var bestOf = 0
    @Published private(set) var tournament: Tournament?
    @Published private(set) var setNote = ""
    private var scoredGame = 0
    private var dolphinExit: DispatchSourceProcess?
    private var setFile: URL { directory.appendingPathComponent("tournament.json") }
    private var sentCharacter = ""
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
    private var saveTask: Task<Void, Never>?
    private var conditionTask: Task<Void, Never>?
    private let identityIDs: [String: Set<String>]

    init(resources: URL, runtime: URL, directory: URL) throws {
        self.resources = resources; self.runtime = runtime; self.directory = directory
        catalog = try Catalog.load(resources)
        identityIDs = Dictionary(uniqueKeysWithValues: catalog.models.map { ($0.id, Set($0.identities.map(\.id))) })
        settings = try PlaySettings.load(directory.appendingPathComponent("settings.json"), catalog: catalog)
        let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/Slippi Local.app")
        guard FileManager.default.fileExists(atPath: helper.path) else {
            throw CheckFailure(message: "Slippi Local is missing. Copy HAL from the disk image again.")
        }
        settings.slippi = practiceEmulator(saved: settings.slippi, helper: helper)
        if FileManager.default.fileExists(atPath: setFile.path) {
            do {
                let saved = try JSONDecoder().decode(Tournament.self, from: Data(contentsOf: setFile))
                try saved.validate(catalog)
                bestOf = saved.bestOf
                settings.mode = "play"
                settings.character = saved.character
                tournament = saved
            } catch {
                show(CheckFailure(message: "Could not restore the saved set."))
            }
        }
    }

    private func saveSet(_ value: Tournament) throws {
        try value.validate(catalog)
        try JSONEncoder().encode(value).write(to: setFile, options: .atomic)
        tournament = value
    }

    func endSet() {
        do {
            if FileManager.default.fileExists(atPath: setFile.path) {
                try FileManager.default.removeItem(at: setFile)
            }
            tournament = nil
            setNote = ""
            failed = false
            stop()
        } catch { show(error) }
    }

    func anotherSet() {
        guard let current = tournament, current.finished, waiting || !running else { return }
        do {
            try saveSet(Tournament(bestOf: current.bestOf, character: current.character))
            setNote = ""
            start()
        } catch { show(error) }
    }

    private func readResult(_ output: URL, game: Int) throws {
        guard var current = tournament, game > scoredGame else { return }
        let folder = game == 1 ? output : output.appendingPathComponent(String(format: "games/%04d", game))
        let data = try Data(contentsOf: folder.appendingPathComponent("result.json"))
        let report = try JSONDecoder().decode(GameReport.self, from: data)
        try current.record(report, game: game, catalog: catalog)
        try saveSet(current)
        scoredGame = game
        switch report.status {
        case .completed: setNote = ""
        case .quit: setNote = "No contest. Replay this game."
        case .unverified: setNote = "Result unavailable. Replay this game."
        }
    }
    var identitiesValid: Bool {
        guard let ids = identityIDs[settings.model] else { return false }
        return ids.contains(settings.player2_identity) && (settings.mode != "watch" || ids.contains(settings.player1_identity))
    }
    var ready: Bool { !settings.slippi.isEmpty && !settings.iso.isEmpty && identitiesValid }
    var readinessMessage: String {
        if !identitiesValid { return "Choose identities available in this model." }
        return settings.slippi.isEmpty ? "Select Slippi Local under Game files." : "Select your Melee disc image under Game files."
    }
    var selectedPolicy: PolicyChoice { catalog.models.first(where: { $0.id == settings.model })! }
    func settingsChanged() {
        saveTask?.cancel()
        saveTask = Task { @MainActor [weak self] in
            do { try await Task.sleep(nanoseconds: 200_000_000) } catch { return }
            guard let self else { return }
            self.saveTask = nil
            do { try self.persist() } catch { self.show(error) }
        }
        guard process != nil, conditionTask == nil else { return }
        conditionTask = Task { @MainActor [weak self] in
            do { try await Task.sleep(nanoseconds: 50_000_000) } catch { return }
            guard let self else { return }
            self.conditionTask = nil
            do { try self.publishPendingControls() } catch { self.show(error) }
        }
    }
    func persist() throws {
        saveTask?.cancel(); saveTask = nil
        conditionTask?.cancel(); conditionTask = nil
        try settings.save(directory.appendingPathComponent("settings.json"))
        try publishPendingControls()
    }
    private func publishPendingControls() throws {
        if process != nil, let output, settings.mode == "play", settings.character != sentCharacter {
            struct Selection: Encodable {
                let version = 1
                let character: String
            }
            let data = try JSONEncoder().encode(Selection(character: settings.character))
            try data.write(to: output.appendingPathComponent("character.json"), options: .atomic)
            sentCharacter = settings.character
        }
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
        if slippi { panel.directoryURL = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers") }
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
        guard tournament?.finished != true, !stopping else { return }
        if process != nil {
            guard waiting, let output else { return }
            do {
                try persist()
                struct Request: Encodable {
                    let version = 2
                    let revision: Int
                    let character: String
                    let player1_character: String
                    let player1_sd_stocks: Int
                    let player2_sd_stocks: Int
                    let stage: String
                    let player1_identity: String
                    let player2_identity: String
                }
                let request = Request(revision: completedGame, character: settings.character,
                                      player1_character: settings.player1_character, player1_sd_stocks: settings.player1_sd_stocks,
                                      player2_sd_stocks: settings.player2_sd_stocks, stage: settings.stage,
                                      player1_identity: settings.player1_identity, player2_identity: settings.player2_identity)
                try JSONEncoder().encode(request).write(to: output.appendingPathComponent("next-game.json"), options: .atomic)
                requestedGame = completedGame; waiting = false; status = "Starting next game..."
            } catch { show(error) }
            return
        }
        guard ready else { return }
        do {
            try persist()
            if settings.mode == "play" && bestOf != 0 && tournament == nil {
                try saveSet(Tournament(bestOf: bestOf, character: settings.character))
            }
            let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
            let output = directory.appendingPathComponent("matches/\(stamp)-\(UUID().uuidString.prefix(6))")
            try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            sentCharacter = settings.character
            conditionRevision = 0
            try publishConditioning(output, revision: 0)
            let logURL = output.appendingPathComponent("match.log")
            guard FileManager.default.createFile(atPath: logURL.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
            let handle = try FileHandle(forWritingTo: logURL)
            let worker = Process()
            worker.executableURL = runtime
            worker.arguments = [tournament == nil ? "--worker" : "--set-worker", directory.appendingPathComponent("settings.json").path,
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
            scoredGame = 0
            setNote = ""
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
    private func updateStatus(_ value: String) { if status != value { status = value } }
    private func resultText() -> String? {
        guard let output else { return nil }
        let folder = completedGame <= 1 ? output : output.appendingPathComponent(String(format: "games/%04d", completedGame))
        struct Metrics: Decodable { let fps: Double; let frames: Int }
        guard let data = try? Data(contentsOf: folder.appendingPathComponent("metrics.json")),
              let result = try? JSONDecoder().decode(Metrics.self, from: data), result.frames > 0 else { return nil }
        return String(format: "%.1f fps average over %d frames", result.fps, result.frames)
    }
    func poll() {
        guard let worker = process else { return }
        if worker.isRunning {
            if let stoppedAt, Date().timeIntervalSince(stoppedAt) >= 3 { forceStop(); return }
            if !stopping, let output {
                if tournament != nil, dolphinExit == nil, let pid = dolphinPID() {
                    let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .main)
                    source.setEventHandler { [weak self] in
                        guard let self, self.output == output else { return }
                        self.stop()
                    }
                    dolphinExit = source
                    source.resume()
                    if kill(pid, 0) != 0 && errno == ESRCH { stop(); return }
                }
                struct State: Decodable { let version: Int; let state: String; let game: Int }
                if let data = try? Data(contentsOf: output.appendingPathComponent("session-state.json")),
                   let state = try? JSONDecoder().decode(State.self, from: data), state.version == 1 {
                    completedGame = state.game
                    let nextWaiting = state.state == "waiting" && state.game > requestedGame
                    if waiting != nextWaiting {
                        waiting = nextWaiting
                        if waiting {
                            updateStatus(resultText() ?? "Game finished")
                            if tournament != nil {
                                do { try readResult(output, game: state.game) }
                                catch { stop(); show(error); return }
                                if tournament?.finished == true { return }
                            }
                            if (tournament != nil || autoRematch) && settings.mode == "play" && ready { start(); return }
                        }
                    }
                    if waiting { return }
                }
                if status == "Watching bots" || status == "Match in progress" { return }
                let replays = (try? FileManager.default.contentsOfDirectory(atPath: output.appendingPathComponent("replays").path)) ?? []
                if replays.contains(where: { $0.hasSuffix(".slp") }) { updateStatus(settings.mode == "watch" ? "Watching bots" : "Match in progress") }
                else if dolphinPID() != nil { updateStatus(settings.mode == "play" ? "Press Start, then choose a stage in Dolphin" : "Starting Dolphin...") }
            }
            return
        }
        dolphinExit?.cancel(); dolphinExit = nil
        let code = worker.terminationStatus
        exerciseNote("Worker exited with code \(code)")
        if let output, tournament != nil, scoredGame < requestedGame + 1 {
            do { try readResult(output, game: requestedGame + 1) }
            catch CocoaError.fileReadNoSuchFile { setNote = "" }
            catch { setNote = "Could not save the last result. Replay this game." }
        }
        let result = resultText()
        forceStop(); process = nil; output = nil; running = false; stopping = false; waiting = false
        try? log?.close(); log = nil; timer?.invalidate(); timer = nil
        failed = code != 0 && stoppedAt == nil
        status = failed ? "The match stopped. Open logs for details." : (result ?? "Ready for another match")
        if let current = tournament {
            failed = !current.finished
            if failed { status = "Set paused. Resume from the saved score." }
        }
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
