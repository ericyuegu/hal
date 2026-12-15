import AppKit
import SwiftUI

func exerciseNote(_ message: String) {
    if CommandLine.arguments.contains("--exercise") { fputs("HAL: \(message)\n", stderr) }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    static var controller: MatchController!
    static var exercise: LiveExercise?
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let controller = Self.controller!
        exerciseNote("Quit requested, running=\(controller.running)")
        do { try controller.persist() } catch { controller.show(error); return .terminateCancel }
        guard controller.running else { return .terminateNow }
        // Keep match callbacks running while cleanup finishes, then retry quit.
        controller.onStopped = {
            exerciseNote("Worker stopped, retrying quit")
            DispatchQueue.main.async { sender.terminate(nil) }
        }
        controller.stop()
        return .terminateCancel
    }
    func applicationWillTerminate(_ notification: Notification) { exerciseNote("Application terminating"); Self.controller?.forceStop(); Self.exercise?.finish() }
}

struct HALApplication: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    var body: some Scene {
        Window("HAL", id: "main") {
            PlayWindow(controller: AppDelegate.controller)
                .onAppear {
                    if CommandLine.arguments.count == 4 && CommandLine.arguments[1] == "--exercise" {
                        let exercise = LiveExercise(controller: AppDelegate.controller, report: URL(fileURLWithPath: CommandLine.arguments[3]))
                        AppDelegate.exercise = exercise; exercise.start()
                    }
                    if CommandLine.arguments.count == 3 && CommandLine.arguments[1] == "--gui-check" {
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                            do { try "ok".write(toFile: CommandLine.arguments[2], atomically: true, encoding: .utf8) }
                            catch { AppDelegate.controller.show(error) }
                            NSApp.terminate(nil)
                        }
                    }
                }
        }.windowStyle(.hiddenTitleBar).windowResizability(.contentSize)
        .commands { CommandGroup(replacing: .newItem) {} }
    }
}

@main
enum Entry {
    @MainActor static func main() {
        do {
            let bundle = Bundle.main
            if bundle.bundleURL.pathComponents.contains("AppTranslocation") ||
                (try? bundle.bundleURL.resourceValues(forKeys: [.volumeIsReadOnlyKey]).volumeIsReadOnly) == true {
                throw CheckFailure(message: "Drag HAL into Applications in Finder. Eject the disk image, then open HAL from Applications.")
            }
            let resources = bundle.resourceURL!.appendingPathComponent("hal/play")
            let runtime = bundle.executableURL!.deletingLastPathComponent().appendingPathComponent("HAL Runtime")
            let args = CommandLine.arguments
            let checking = args.count == 3 && ["--gui-check", "--preview", "--self-check"].contains(args[1])
            if args.count == 3 && args[1] == "--self-check" {
                try nativeSelfCheck(resources: resources, report: URL(fileURLWithPath: args[2])); return
            }
            let exercising = args.count == 4 && args[1] == "--exercise"
            let directory = exercising ? URL(fileURLWithPath: args[2]) : checking ? URL(fileURLWithPath: args[2]).deletingLastPathComponent().appendingPathComponent("settings") :
                FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/HAL Play 120")
            let controller = try MatchController(resources: resources, runtime: runtime, directory: directory)
            AppDelegate.controller = controller
            if args.count == 3 && args[1] == "--preview" {
                let app = NSApplication.shared
                app.appearance = NSAppearance(named: .aqua)
                let view = NSHostingView(rootView: PlayWindow(controller: controller))
                let size = view.fittingSize
                view.frame = NSRect(origin: .zero, size: size)
                view.layoutSubtreeIfNeeded()
                guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { throw CocoaError(.fileWriteUnknown) }
                view.cacheDisplay(in: view.bounds, to: bitmap)
                guard let data = bitmap.representation(using: .png, properties: [:]) else { throw CocoaError(.fileWriteUnknown) }
                try data.write(to: URL(fileURLWithPath: args[2]))
                return
            }
            HALApplication.main()
        } catch {
            fputs("HAL: \(error.localizedDescription)\n", stderr)
            if !CommandLine.arguments.contains("--self-check") {
                let alert = NSAlert(); alert.messageText = "HAL couldn't open"; alert.informativeText = error.localizedDescription; alert.runModal()
            }
            exit(1)
        }
    }
}
