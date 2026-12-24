// Pickup — menu-bar app for the pickup call pipeline.
// Build: scripts/build_app.sh  (swiftc + Info.plist → dist/Pickup.app)
import Cocoa
import AVFoundation

let PICKUP_BIN = "/Users/ayaanngandhi/projects/pickup/.venv/bin/pickup"
let PICKUP_DIR = "/Users/ayaanngandhi/projects/pickup"
let LOG_PATH = ("~/Library/Logs/Pickup.log" as NSString).expandingTildeInPath

final class AppDelegate: NSObject, NSApplicationDelegate {
    var statusItem: NSStatusItem!
    var statusMenuItem: NSMenuItem!
    var proc: Process?
    var watcherProc: Process?
    var watchItem: NSMenuItem!

    func applicationDidFinishLaunching(_ note: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let btn = statusItem.button {
            let img = NSImage(systemSymbolName: "phone.fill", accessibilityDescription: "Pickup")
            img?.isTemplate = true
            btn.image = img
            btn.toolTip = "Pickup — AI phone calls"
        }

        let m = NSMenu()
        statusMenuItem = NSMenuItem(title: "Ready", action: nil, keyEquivalent: "")
        statusMenuItem.isEnabled = false
        m.addItem(statusMenuItem)
        m.addItem(.separator())

        let call = NSMenuItem(title: "Call a number…", action: #selector(callPrompt), keyEquivalent: "c")
        call.target = self
        m.addItem(call)

        let test = NSMenuItem(title: "Self-test (offline)", action: #selector(selfTest), keyEquivalent: "t")
        test.target = self
        m.addItem(test)

        watchItem = NSMenuItem(title: "Watch for incoming calls", action: #selector(toggleWatch), keyEquivalent: "w")
        watchItem.target = self
        m.addItem(watchItem)

        let mic = NSMenuItem(title: "Request microphone access", action: #selector(requestMic), keyEquivalent: "m")
        mic.target = self
        m.addItem(mic)

        let log = NSMenuItem(title: "Open log", action: #selector(openLog), keyEquivalent: "l")
        log.target = self
        m.addItem(log)

        m.addItem(.separator())
        let quit = NSMenuItem(title: "Quit Pickup", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        quit.target = NSApp
        m.addItem(quit)

        statusItem.menu = m

        // Ask once for microphone access (blackhole capture counts as mic input).
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async {
                self.statusMenuItem.title = granted ? "Mic: granted" : "Mic: not granted"
                self.appendLog("mic access: \(granted)")
            }
        }
    }

    // pickup://call?number=...   pickup://watch   pickup://selftest
    func application(_ application: NSApplication, open urls: [URL]) {
        for url in urls where url.scheme == "pickup" {
            let host = url.host ?? ""
            let items = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? []
            func q(_ name: String) -> String? { items.first(where: { $0.name == name })?.value }
            switch host {
            case "call":
                if let num = q("number"), !num.isEmpty {
                    var env: [String: String] = [:]
                    if let s = q("system"), !s.isEmpty { env["PICKUP_LLM_SYSTEM"] = s }
                    if let g = q("greeting"), !g.isEmpty { env["PICKUP_CALL_GREETING"] = g }
                    runPickup(["call", num], env: env)
                }
            case "watch":
                toggleWatch()
            case "mic-test":
                runPickup(["mic-test"])
            case "listen-test":
                runPickup(["listen-test"])
            case "record":
                runPickup(["record"])
            case "selftest":
                selfTest()
            default:
                break
            }
        }
    }

    @objc func requestMic() {
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async {
                self.statusMenuItem.title = granted ? "Mic: granted" : "Mic: not granted"
                self.appendLog("mic access request: \(granted)")
            }
        }
    }

    @objc func callPrompt() {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Call a number"
        alert.informativeText = "Pickup dials through your iPhone and hands the call to the AI."
        alert.addButton(withTitle: "Call")
        alert.addButton(withTitle: "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 240, height: 24))
        field.placeholderString = "+91 98765 43210"
        alert.accessoryView = field
        alert.window.initialFirstResponder = field
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        let number = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        if !number.isEmpty { runPickup(["call", number]) }
    }

    @objc func selfTest() {
        runPickup(["selftest", "--out", "/tmp/pickup_selftest.wav"])
    }

    @objc func toggleWatch() {
        if let w = watcherProc, w.isRunning {
            w.terminate()
            watcherProc = nil
            watchItem.title = "Watch for incoming calls"
            statusMenuItem.title = "Ready"
            appendLog("watcher stopped")
            return
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: PICKUP_BIN)
        p.arguments = ["watch"]
        p.currentDirectoryURL = URL(fileURLWithPath: PICKUP_DIR)
        let out = Pipe()
        p.standardOutput = out
        p.standardError = out
        out.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            if !d.isEmpty { self.appendLog(String(data: d, encoding: .utf8) ?? "") }
        }
        p.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                self?.watcherProc = nil
                self?.watchItem.title = "Watch for incoming calls"
            }
        }
        do {
            try p.run()
            watcherProc = p
            watchItem.title = "Stop watching incoming calls"
            appendLog("watcher started")
        } catch {
            appendLog("watcher start failed: \(error)")
            NSSound.beep()
        }
    }

    @objc func openLog() {
        NSWorkspace.shared.open(URL(fileURLWithPath: LOG_PATH))
    }

    private func appendLog(_ s: String) {
        let line = "\(Date()) \(s)\n"
        if let fh = FileHandle(forWritingAtPath: LOG_PATH) {
            fh.seekToEndOfFile()
            fh.write(line.data(using: .utf8)!)
            fh.closeFile()
        } else {
            FileManager.default.createFile(atPath: LOG_PATH, contents: line.data(using: .utf8))
        }
    }

    private func runPickup(_ args: [String], env extraEnv: [String: String] = [:]) {
        if let p = proc, p.isRunning { NSSound.beep(); return }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: PICKUP_BIN)
        p.arguments = args
        p.currentDirectoryURL = URL(fileURLWithPath: PICKUP_DIR)
        if !extraEnv.isEmpty {
            var env = ProcessInfo.processInfo.environment
            for (k, v) in extraEnv { env[k] = v }
            p.environment = env
        }
        let out = Pipe()
        p.standardOutput = out
        p.standardError = out
        out.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            if !d.isEmpty { self.appendLog(String(data: d, encoding: .utf8) ?? "") }
        }
        p.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                self?.statusMenuItem.title = "Ready"
                self?.proc = nil
            }
        }
        do {
            try p.run()
            proc = p
            statusMenuItem.title = "Running: \(args.joined(separator: " "))"
            appendLog("run: \(args.joined(separator: " "))")
        } catch {
            statusMenuItem.title = "Failed to start"
            appendLog("error: \(error)")
            NSSound.beep()
        }
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
