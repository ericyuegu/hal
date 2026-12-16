import AppKit
import Foundation

struct CheckFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}
func require(_ condition: Bool, _ message: String) throws { if !condition { throw CheckFailure(message: message) } }

@MainActor
func nativeSelfCheck(resources: URL, report: URL) throws {
    let root = report.deletingLastPathComponent().appendingPathComponent("native-check-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    let catalog = try Catalog.load(resources)
    let path = root.appendingPathComponent("settings.json")
    let old: [String: Any] = ["version": 1, "slippi": "", "iso": "", "mode": "watch", "character": "FOX", "stage": "BATTLEFIELD"]
    try JSONSerialization.data(withJSONObject: old).write(to: path)
    var migrated = try PlaySettings.load(path, catalog: catalog)
    try require(migrated.model == "o65" && migrated.percentile == 0.95 && migrated.lambda_value == 1, "settings migration failed")
    try require(migrated.o59_timing == "6/3" && migrated.version == 7 && migrated.u3584_replan == 4 && !migrated.uncapped, "059 timing migration failed")
    migrated.model = "u3584"
    migrated.u3584_replan = 3
    try migrated.save(path)
    try require(try PlaySettings.load(path, catalog: catalog) == migrated, "U3584 interval failed")
    migrated.model = "o59"; migrated.o59_timing = "4/2"; migrated.percentile = 0.3; migrated.lambda_value = 10
    try require(migrated.player1_identity == "masked" && migrated.player2_identity == "masked", "identity migration failed")
    migrated.player1_identity = "rank:MASTER"; migrated.player2_identity = "rank:DIAMOND"
    try require(try parsePercentile(" 0.91234 ") == 0.91234, "typed percentile lost precision")
    for value in ["", "nan", "inf", "0.09", "1.0", "abc"] {
        var refused = false; do { _ = try parsePercentile(value) } catch { refused = true }
        try require(refused, "invalid typed percentile accepted")
    }
    let identities = catalog.models.first(where: { $0.id == "o59" })!.identities
    try require(matchingChoices(identities, query: "").count == 100, "identity menu exceeds display limit")
    let last = identities.last!
    try require(matchingChoices(identities, query: last.title.lowercased()).contains(where: { $0.id == last.id }), "identity search missed a checkpoint player")
    migrated.character = "FALCO"; migrated.player1_character = "MARTH"
    migrated.player1_sd_stocks = 2; migrated.player2_sd_stocks = 1
    try migrated.save(path)
    try require(try PlaySettings.load(path, catalog: catalog) == migrated, "settings round trip failed")
    var invalid = try JSONSerialization.jsonObject(with: Data(contentsOf: path)) as! [String: Any]
    invalid["percentile"] = 2.0
    try JSONSerialization.data(withJSONObject: invalid).write(to: path)
    var rejected = false
    do { _ = try PlaySettings.load(path, catalog: catalog) } catch { rejected = true }
    try require(rejected, "invalid conditioning accepted")

    let script = root.appendingPathComponent("worker.py")
    let source = """
    import os,sys,signal,subprocess,time
    from pathlib import Path
    if os.getpgrp()!=os.getpid():os.setsid()
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    out=Path(sys.argv[4])
    child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)
    (out/'dolphin.pid').write_text(str(child.pid))
    (out/'worker.pid').write_text(str(os.getpid()))
    (out/'replays').mkdir()
    (out/'replays/test.slp').write_text('test')
    while True:time.sleep(.1)
    """
    try source.write(to: script, atomically: true, encoding: .utf8)
    let launcher = root.appendingPathComponent("test runtime")
    try "#!/bin/sh\nexec /usr/bin/python3 \"$(dirname \"$0\")/worker.py\" \"$@\"\n".write(to: launcher, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: launcher.path)
    let controller = try MatchController(resources: resources, runtime: launcher, directory: root.appendingPathComponent("live settings"))
    try require(controller.settings.mode == "play" && !controller.settings.uncapped && controller.autoRematch, "practice defaults failed")
    let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/Slippi Local.app")
    try require(controller.settings.slippi == helper.path, "fresh install did not select the embedded emulator")
    let legacy = root.appendingPathComponent("HAL/Slippi Local.app")
    let external = root.appendingPathComponent("Slippi Dolphin.app")
    for app in [legacy, external] { try FileManager.default.createDirectory(at: app, withIntermediateDirectories: true) }
    try require(practiceEmulator(saved: legacy.path, helper: helper) == helper.path, "old HAL installation still selected")
    try require(practiceEmulator(saved: external.path, helper: helper) == external.path, "custom emulator changed")
    controller.autoRematch = false
    controller.settings.slippi = "/Applications/Slippi Dolphin.app"; controller.settings.iso = "/tmp/Melee game.ciso"
    func outputs() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: controller.directory.appendingPathComponent("matches"), includingPropertiesForKeys: nil)) ?? []).sorted { $0.path < $1.path }
    }
    func wait(_ predicate: () -> Bool) throws {
        let deadline = Date().addingTimeInterval(12)
        while !predicate() && Date() < deadline {
            controller.poll()
            RunLoop.current.run(until: Date().addingTimeInterval(0.02))
        }
        try require(predicate(), "native process check timed out: \(controller.status)")
    }
    controller.start()
    defer { controller.forceStop() }
    try wait { outputs().count == 1 && FileManager.default.fileExists(atPath: outputs()[0].appendingPathComponent("dolphin.pid").path) }
    controller.settings.lambda_value = 2; controller.settings.percentile = 0.6; try controller.persist()
    let live = try JSONSerialization.jsonObject(with: Data(contentsOf: outputs()[0].appendingPathComponent("conditioning.json"))) as! [String: Any]
    try require(live["revision"] as? Int == 1 && live["percentile"] as? Double == 0.6, "native live update failed")
    let first = outputs()[0]
    let workerPID = try String(contentsOf: first.appendingPathComponent("worker.pid"))
    controller.settings.character = "MARTH"
    controller.settingsChanged()
    let choice = first.appendingPathComponent("character.json")
    try wait { FileManager.default.fileExists(atPath: choice.path) }
    let selection = try JSONSerialization.jsonObject(with: Data(contentsOf: choice)) as! [String: Any]
    try require(selection["version"] as? Int == 1 && selection["character"] as? String == "MARTH", "practice character update failed")
    try "{\"fps\":123.4,\"frames\":900}".write(to: first.appendingPathComponent("metrics.json"), atomically: true, encoding: .utf8)
    try "{\"version\":1,\"state\":\"waiting\",\"game\":1}".write(to: first.appendingPathComponent("session-state.json"), atomically: true, encoding: .utf8)
    controller.poll()
    try require(controller.status.contains("123.4 fps"), "average frame rate missing")
    try require(controller.waiting, "completed game did not enable selection")
    controller.settings.player1_character = "MARTH"; controller.settings.character = "FALCO"; controller.settings.stage = "DREAMLAND"
    controller.settings.player1_sd_stocks = 2; controller.settings.player2_sd_stocks = 1
    controller.settings.player1_identity = "rank:MASTER"; controller.settings.player2_identity = "rank:DIAMOND"
    controller.start()
    let request = try JSONSerialization.jsonObject(with: Data(contentsOf: first.appendingPathComponent("next-game.json"))) as! [String: Any]
    try require(request["player1_character"] as? String == "MARTH" && request["character"] as? String == "FALCO" && request["stage"] as? String == "DREAMLAND", "next matchup request failed")
    try require(request["version"] as? Int == 2 && request["player1_identity"] as? String == "rank:MASTER" && request["player2_identity"] as? String == "rank:DIAMOND", "next game identities failed")
    try require(request["player1_sd_stocks"] as? Int == 2 && request["player2_sd_stocks"] as? Int == 1, "stock handicap request failed")
    try require(!controller.waiting && outputs().count == 1 && (try String(contentsOf: first.appendingPathComponent("worker.pid"))) == workerPID, "next game replaced the worker")
    controller.autoRematch = true
    controller.settings.character = "FOX"
    try "{\"version\":1,\"state\":\"waiting\",\"game\":2}".write(to: first.appendingPathComponent("session-state.json"), atomically: true, encoding: .utf8)
    controller.poll()
    let automatic = try JSONSerialization.jsonObject(with: Data(contentsOf: first.appendingPathComponent("next-game.json"))) as! [String: Any]
    try require(!controller.waiting && automatic["revision"] as? Int == 2 && automatic["character"] as? String == "FOX" && outputs().count == 1, "automatic rematch failed")
    controller.stop(rematch: true)
    try wait { outputs().count == 2 && FileManager.default.fileExists(atPath: outputs()[1].appendingPathComponent("dolphin.pid").path) }
    controller.stop()
    try wait { !controller.running }
    var longSet = Tournament(bestOf: 5, character: "FOX")
    for (index, winner) in [2, 1, 1, 2, 2].enumerated() {
        let score = SetGame(stage: "BATTLEFIELD", winner: winner, human: 1, bot: 1)
        let report = GameReport(version: 1, game: index + 1, status: .completed, result: score)
        try longSet.record(report, game: index + 1, catalog: catalog)
        try require(longSet.finished == (index == 4), "Bo5 ended at the wrong score")
    }
    try require(longSet.losses == 3 && longSet.wins == 2, "incorrect Bo5 score")
    controller.bestOf = 3
    controller.start()
    try wait { outputs().count == 3 && FileManager.default.fileExists(atPath: outputs()[2].appendingPathComponent("worker.pid").path) }
    let setFolder = outputs()[2]
    func finishGame(_ game: Int, winner: Int?) throws {
        let folder = game == 1 ? setFolder : setFolder.appendingPathComponent(String(format: "games/%04d", game))
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var report: [String: Any] = ["version": 1, "game": game, "status": winner == nil ? "quit" : "completed"]
        if let winner { report["result"] = ["stage": "BATTLEFIELD", "winner": winner, "human": 2, "bot": 0] as [String: Any] }
        try JSONSerialization.data(withJSONObject: report).write(to: folder.appendingPathComponent("result.json"), options: .atomic)
        let state: [String: Any] = ["version": 1, "game": game, "state": "waiting"]
        try JSONSerialization.data(withJSONObject: state).write(to: setFolder.appendingPathComponent("session-state.json"), options: .atomic)
        controller.poll()
        controller.poll()
    }
    try finishGame(1, winner: 1)
    let pick = controller.tournament?.counterpick
    try require(pick != nil && pick != "BATTLEFIELD" && controller.tournament?.wins == 1, "missing counterpick")
    try finishGame(2, winner: nil)
    try require(controller.tournament?.games.count == 1 && controller.tournament?.counterpick == pick, "quit changed score")
    let restored = try MatchController(resources: resources, runtime: launcher, directory: controller.directory)
    try require(restored.tournament?.wins == 1 && restored.tournament?.counterpick == pick, "lost saved set")
    try finishGame(3, winner: 2)
    try require(controller.tournament?.counterpick == nil && controller.tournament?.losses == 1, "player counterpick missing")
    try finishGame(4, winner: 1)
    try require(controller.waiting && controller.tournament?.finished == true, "missed results screen")
    controller.anotherSet()
    controller.poll()
    try require(!controller.waiting && controller.tournament?.games.isEmpty == true && outputs().count == 3, "set reset failed")
    try finishGame(5, winner: 1)
    controller.forceStop()
    try wait { !controller.running }
    try require(controller.failed && controller.tournament?.wins == 1, "interruption lost score")
    controller.endSet()
    try require(controller.tournament == nil && !FileManager.default.fileExists(atPath: controller.directory.appendingPathComponent("tournament.json").path), "set did not clear")
    var pids: [Int32] = []
    for output in outputs() {
        for file in ["dolphin.pid", "worker.pid"] {
            let text = try String(contentsOf: output.appendingPathComponent(file))
            if let pid = Int32(text) { pids.append(pid) }
        }
    }
    for pid in pids {
        let ps = Process(); ps.executableURL = URL(fileURLWithPath: "/bin/ps"); ps.arguments = ["-p", String(pid), "-o", "stat="]
        let pipe = Pipe(); ps.standardOutput = pipe; try ps.run(); ps.waitUntilExit()
        let status = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        try require(status.isEmpty || status.hasPrefix("Z"), "native cleanup left process \(pid)")
    }
    let unrelated = Process()
    unrelated.executableURL = URL(fileURLWithPath: "/bin/sleep"); unrelated.arguments = ["60"]
    try unrelated.run()
    defer { if unrelated.isRunning { unrelated.terminate() }; unrelated.waitUntilExit() }
    let staleFile = outputs().last!.appendingPathComponent("dolphin.pid")
    let savedPID = try String(contentsOf: staleFile)
    try String(unrelated.processIdentifier).write(to: staleFile, atomically: true, encoding: .utf8)
    controller.forceStop()
    RunLoop.current.run(until: Date().addingTimeInterval(0.1))
    try require(unrelated.isRunning, "idle cleanup used a stale process ID")
    try savedPID.write(to: staleFile, atomically: true, encoding: .utf8)
    let result: [String: Any] = ["tournament": true, "typed_percentile": true, "identity_search": true, "player_identities": true, "o59_timing": true, "settings_migration": true, "settings_persistence": true, "separate_characters": true, "next_game_same_worker": true, "live_update": true, "rematch": true, "forced_cleanup": true, "idle_cleanup": true, "pids": pids]
    try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys]).write(to: report)
}

@MainActor
final class LiveExercise {
    private let controller: MatchController
    private let report: URL
    private var timer: Timer?
    private var phase = 0
    private var changedAt = Date()
    private var requestedAt: Date?
    private var liveUpdateMilliseconds: [Double] = []
    private let deadline = Date().addingTimeInterval(100)
    init(controller: MatchController, report: URL) { self.controller = controller; self.report = report }
    private func outputs() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: controller.directory.appendingPathComponent("matches"), includingPropertiesForKeys: nil)) ?? []).sorted { $0.path < $1.path }
    }
    private func playing(_ count: Int, changes: Int = 1) -> Bool {
        let matches = outputs()
        guard matches.count == count,
              let history = try? String(contentsOf: matches[count - 1].appendingPathComponent("conditioning-history.jsonl")) else { return false }
        return history.split(separator: "\n").count >= changes
    }
    func start() {
        if controller.settings.player1_sd_stocks == 4 { phase = 10 }
        controller.start()
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            guard let owner = self else { return }; Task { @MainActor in owner.tick() }
        }
    }
    private func tick() {
        if Date() > deadline || controller.failed { phase = -1; timer?.invalidate(); NSApp.terminate(nil); return }
        do {
            if phase >= 10 {
                let directory = outputs().first?.appendingPathComponent("games/0002")
                let history = directory.flatMap { try? String(contentsOf: $0.appendingPathComponent("conditioning-history.jsonl")) }
                let changes = history?.split(separator: "\n").count ?? 0
                if phase == 10 && controller.waiting {
                    controller.settings.player1_character = "MARTH"; controller.settings.character = "FALCO"
                    controller.settings.stage = "DREAMLAND"; controller.settings.player1_sd_stocks = 1
                    controller.settings.player2_sd_stocks = 0
                    controller.settings.player1_identity = "rank:DIAMOND"; controller.settings.player2_identity = "masked"
                    controller.start(); phase = 11; exerciseNote("Next matchup requested after game finished")
                } else if phase == 11 && changes > 0 {
                    controller.settings.percentile = 0.5; controller.settings.lambda_value = 2; try controller.persist()
                    requestedAt = Date(); phase = 12
                } else if phase == 12 && changes > 1 {
                    if let requestedAt { liveUpdateMilliseconds.append(Date().timeIntervalSince(requestedAt) * 1000) }
                    phase = 13; changedAt = Date()
                } else if phase == 13 && Date().timeIntervalSince(changedAt) > 1 {
                    timer?.invalidate(); NSApp.terminate(nil)
                }
                return
            }
            if phase == 0 && playing(1) {
                controller.settings.percentile = 0.5; controller.settings.lambda_value = 2; try controller.persist()
                requestedAt = Date(); exerciseNote("First live update requested"); phase = 1
            } else if phase == 1 && playing(1, changes: 2) {
                if let requestedAt { liveUpdateMilliseconds.append(Date().timeIntervalSince(requestedAt) * 1000) }
                phase = 2; changedAt = Date(); exerciseNote("First live update applied")
            } else if phase == 2 && Date().timeIntervalSince(changedAt) > 1 {
                controller.stop(rematch: true); phase = 3
            } else if phase == 3 && playing(2) {
                controller.settings.percentile = 0.99; controller.settings.lambda_value = 0.5; try controller.persist()
                requestedAt = Date(); phase = 4; exerciseNote("Second live update requested")
            } else if phase == 4 && playing(2, changes: 2) {
                if let requestedAt { liveUpdateMilliseconds.append(Date().timeIntervalSince(requestedAt) * 1000) }
                phase = 5; changedAt = Date(); exerciseNote("Second live update applied")
            } else if phase == 5 && Date().timeIntervalSince(changedAt) > 1 {
                phase = 6; timer?.invalidate(); NSApp.terminate(nil)
            }
        } catch { controller.show(error) }
    }
    func finish() {
        let result: [String: Any] = ["complete": phase == 6 || phase == 13, "model": controller.settings.model,
                                    "live_update_observed_ms": liveUpdateMilliseconds, "running_at_exit": controller.running, "matches": outputs().map(\.path)]
        do { try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys]).write(to: report) }
        catch { fputs("Native exercise report: \(error)\n", stderr) }
    }
}
