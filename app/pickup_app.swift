// Pickup — menu-bar app for the pickup call pipeline.
// Build: scripts/build_app.sh  (swiftc + Info.plist → dist/Pickup.app)
import Cocoa
import AVFoundation

let PICKUP_DIR: String = {
    if let env = ProcessInfo.processInfo.environment["PICKUP_DIR"], !env.isEmpty {
        return (env as NSString).expandingTildeInPath
    }
    if let plist = Bundle.main.infoDictionary?["PickupDir"] as? String, !plist.isEmpty {
        return (plist as NSString).expandingTildeInPath
    }
    return ("~/projects/pickup" as NSString).expandingTildeInPath
}()

let PICKUP_BIN: String = {
    if let env = ProcessInfo.processInfo.environment["PICKUP_BIN"], !env.isEmpty {
        return (env as NSString).expandingTildeInPath
    }
    if let plist = Bundle.main.infoDictionary?["PickupBin"] as? String, !plist.isEmpty {
        return (plist as NSString).expandingTildeInPath
    }
    return (PICKUP_DIR as NSString).appendingPathComponent(".venv/bin/pickup")
}()

let LOG_PATH = ("~/Library/Logs/Pickup.log" as NSString).expandingTildeInPath

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    var statusItem: NSStatusItem!
    var statusMenuItem: NSMenuItem!
    var proc: Process?
    var watcherProc: Process?
    var watchItem: NSMenuItem!
    var voiceMenu: NSMenu!
    var brainMenu: NSMenu!
    var keysMenu: NSMenu!
    private var lastRefreshAt: Date = .distantPast

    struct VoiceEntry: Decodable {
        let id: String
        let label: String
        let menu_label: String
        let kind: String
        let active: Bool
        let available: Bool
        let reason: String
    }

    struct VoicesPayload: Decodable {
        let current: String
        let voices: [VoiceEntry]
    }

    struct BrainEntry: Decodable {
        let id: String
        let label: String
        let menu_label: String
        let active: Bool
        let available: Bool
        let wired: Bool
        let reason: String
    }

    struct BrainsPayload: Decodable {
        let current: String
        let brains: [BrainEntry]
    }

    struct KeyEntry: Decodable {
        let masked: String
        let status: String
        let active: Bool
        let reopens_in: String
        let reason: String
    }

    struct ProviderKeys: Decodable {
        let id: String
        let label: String
        let total: Int
        let healthy: Int
        let exhausted: Int
        let keys: [KeyEntry]
    }

    struct KeysPayload: Decodable {
        let providers: [ProviderKeys]
    }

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

        m.addItem(.separator())

        let voiceItem = NSMenuItem(title: "TTS voice", action: nil, keyEquivalent: "")
        voiceMenu = NSMenu(title: "TTS voice")
        voiceItem.submenu = voiceMenu
        m.addItem(voiceItem)

        let brainItem = NSMenuItem(title: "Brain", action: nil, keyEquivalent: "")
        brainMenu = NSMenu(title: "Brain")
        brainItem.submenu = brainMenu
        m.addItem(brainItem)

        let keysItem = NSMenuItem(title: "Keys", action: nil, keyEquivalent: "")
        keysMenu = NSMenu(title: "Keys")
        keysMenu.autoenablesItems = false
        keysItem.submenu = keysMenu
        m.addItem(keysItem)

        m.addItem(.separator())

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

        m.delegate = self
        statusItem.menu = m
        refreshModelMenus()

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
                    if let tf = q("task_file"), !tf.isEmpty { env["PICKUP_CALL_TASK_FILE"] = tf }
                    if let t = q("task"), !t.isEmpty { env["PICKUP_CALL_TASK"] = t }
                    if let sess = q("session"), !sess.isEmpty { env["PICKUP_CALL_SESSION"] = sess }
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

    private func runPickupSync(_ args: [String]) -> (Int32, String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: PICKUP_BIN)
        p.arguments = args
        p.currentDirectoryURL = URL(fileURLWithPath: PICKUP_DIR)
        let out = Pipe()
        p.standardOutput = out
        p.standardError = out
        do {
            try p.run()
            let data = out.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            return (p.terminationStatus, String(data: data, encoding: .utf8) ?? "")
        } catch {
            return (-1, "error: \(error)")
        }
    }

    func menuWillOpen(_ menu: NSMenu) {
        if Date().timeIntervalSince(lastRefreshAt) >= 3.0 {
            refreshModelMenus()
        }
    }

    private func refreshModelMenus() {
        lastRefreshAt = Date()
        DispatchQueue.global(qos: .userInitiated).async {
            let (vrc, vout) = self.runPickupSync(["voices", "--json"])
            let (brc, bout) = self.runPickupSync(["brains", "--json"])
            let (krc, kout) = self.runPickupSync(["keys", "--json"])
            let decoder = JSONDecoder()
            let voices = (vrc == 0) ? (try? decoder.decode(VoicesPayload.self, from: Data(vout.utf8))) : nil
            let brains = (brc == 0) ? (try? decoder.decode(BrainsPayload.self, from: Data(bout.utf8))) : nil
            let keys = (krc == 0) ? (try? decoder.decode(KeysPayload.self, from: Data(kout.utf8))) : nil
            DispatchQueue.main.async {
                self.populateVoiceMenu(voices)
                self.populateBrainMenu(brains)
                self.populateKeysMenu(keys)
            }
        }
    }

    private func populateVoiceMenu(_ payload: VoicesPayload?) {
        voiceMenu.removeAllItems()
        guard let payload = payload, !payload.voices.isEmpty else {
            let fallback: [(String, String)] = [
                ("edge", "Edge TTS"),
                ("kokoro", "Kokoro-82M"),
                ("kitten", "KittenTTS 2 Mini"),
                ("chatterbox", "Chatterbox"),
                ("f5", "F5-TTS Hindi"),
                ("gemini_live_1", "Gemini Live 1 (needs key)"),
                ("gemini_live_duplex_1", "Gemini Live Duplex 1 (needs key)"),
            ]
            for (id, title) in fallback {
                let item = NSMenuItem(title: title, action: #selector(selectVoice(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = id
                voiceMenu.addItem(item)
            }
            return
        }
        var addedLiveSep = false
        for entry in payload.voices {
            if entry.kind == "live" && !addedLiveSep {
                voiceMenu.addItem(.separator())
                addedLiveSep = true
            }
            let item = NSMenuItem(title: entry.menu_label, action: #selector(selectVoice(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = entry.id
            item.state = entry.active ? .on : .off
            item.toolTip = entry.reason
            voiceMenu.addItem(item)
        }
        voiceMenu.addItem(.separator())
        let refresh = NSMenuItem(title: "Refresh availability", action: #selector(refreshMenusAction), keyEquivalent: "")
        refresh.target = self
        voiceMenu.addItem(refresh)
    }

    private func populateBrainMenu(_ payload: BrainsPayload?) {
        brainMenu.removeAllItems()
        guard let payload = payload, !payload.brains.isEmpty else {
            let fallback: [(String, String)] = [
                ("hermes", "Hermes (ayaan)"),
                ("nvidia", "Nemotron 3.5 Lightning (NVIDIA NIM)"),
                ("gemini_live_1", "Gemini Live 1 (needs key)"),
                ("gemini_live_duplex_1", "Gemini Live Duplex 1 (needs key)"),
            ]
            for (id, title) in fallback {
                let item = NSMenuItem(title: title, action: #selector(selectBrain(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = id
                brainMenu.addItem(item)
            }
            return
        }
        var addedLiveSep = false
        for entry in payload.brains {
            if !entry.wired && !addedLiveSep {
                brainMenu.addItem(.separator())
                addedLiveSep = true
            }
            let item = NSMenuItem(title: entry.menu_label, action: #selector(selectBrain(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = entry.id
            item.state = entry.active ? .on : .off
            item.toolTip = entry.reason
            brainMenu.addItem(item)
        }
        brainMenu.addItem(.separator())
        let refresh = NSMenuItem(title: "Refresh availability", action: #selector(refreshMenusAction), keyEquivalent: "")
        refresh.target = self
        brainMenu.addItem(refresh)
    }

    private func populateKeysMenu(_ payload: KeysPayload?) {
        keysMenu.removeAllItems()
        guard let payload = payload, !payload.providers.isEmpty else {
            let empty = NSMenuItem(title: "No API keys configured", action: nil, keyEquivalent: "")
            empty.isEnabled = false
            keysMenu.addItem(empty)
            keysMenu.addItem(.separator())
            let refresh = NSMenuItem(title: "Refresh availability", action: #selector(refreshMenusAction), keyEquivalent: "")
            refresh.target = self
            refresh.isEnabled = true
            keysMenu.addItem(refresh)
            return
        }

        for (idx, prov) in payload.providers.enumerated() {
            if idx > 0 {
                keysMenu.addItem(.separator())
            }
            let headerTitle = "\(prov.label) (\(prov.healthy)/\(prov.total) ok)"
            let header = NSMenuItem(title: headerTitle, action: nil, keyEquivalent: "")
            header.isEnabled = false
            keysMenu.addItem(header)

            if prov.keys.isEmpty {
                let none = NSMenuItem(title: "  No keys configured", action: nil, keyEquivalent: "")
                none.isEnabled = false
                keysMenu.addItem(none)
            } else {
                for entry in prov.keys {
                    let title: String
                    if entry.status == "exhausted" {
                        let reopen = entry.reopens_in.isEmpty ? "later" : entry.reopens_in
                        title = "  \(entry.masked) — exhausted · reopens in \(reopen)"
                    } else {
                        title = "  \(entry.masked) — ok"
                    }
                    let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
                    item.isEnabled = false
                    item.state = entry.active ? .on : .off
                    if !entry.reason.isEmpty {
                        item.toolTip = entry.reason
                    }
                    keysMenu.addItem(item)
                }
            }
        }

        keysMenu.addItem(.separator())
        let refresh = NSMenuItem(title: "Refresh availability", action: #selector(refreshMenusAction), keyEquivalent: "")
        refresh.target = self
        refresh.isEnabled = true
        keysMenu.addItem(refresh)
    }

    @objc func refreshMenusAction() {
        refreshModelMenus()
    }

    @objc func selectVoice(_ sender: NSMenuItem) {
        guard let id = sender.representedObject as? String else { return }
        DispatchQueue.global(qos: .userInitiated).async {
            let (rc, out) = self.runPickupSync(["use", id])
            let trimmed = out.trimmingCharacters(in: .whitespacesAndNewlines)
            self.appendLog("use \(id) [rc=\(rc)]: \(trimmed)")
            DispatchQueue.main.async {
                if rc == 0 {
                    self.statusMenuItem.title = "TTS: \(sender.title)"
                } else {
                    self.statusMenuItem.title = "TTS switch failed"
                    NSSound.beep()
                }
                self.refreshModelMenus()
            }
        }
    }

    @objc func selectBrain(_ sender: NSMenuItem) {
        guard let id = sender.representedObject as? String else { return }
        DispatchQueue.global(qos: .userInitiated).async {
            let (rc, out) = self.runPickupSync(["brain", id])
            let trimmed = out.trimmingCharacters(in: .whitespacesAndNewlines)
            self.appendLog("brain \(id) [rc=\(rc)]: \(trimmed)")
            DispatchQueue.main.async {
                if rc == 0 {
                    self.statusMenuItem.title = "Brain: \(sender.title)"
                } else {
                    self.statusMenuItem.title = "Brain switch failed"
                    NSSound.beep()
                }
                self.refreshModelMenus()
            }
        }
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
