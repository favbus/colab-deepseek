import AppKit
import Foundation
import SwiftUI

struct ParsedInput: Equatable {
    let family: String
    let providerID: String
    let displayName: String
    let apiBase: String
    let host: String
    let apiKey: String
    let maskedKey: String
}

struct ProviderRow: Identifiable, Equatable {
    let id: String
    let title: String
    let modelID: String
    let variantLabel: String
    let contextLabel: String
    let baseURL: String
    let apiKey: String
    var online: Bool
}

struct ShellResult: Sendable {
    let code: Int32
    let output: String
}

func runShell(_ command: String) async -> ShellResult {
    await Task.detached(priority: .userInitiated) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/zsh")
        proc.arguments = ["-c", command]
        var env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        env["HOME"] = home
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:\(home)/.local/bin"
        proc.environment = env
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            let text = String(data: data, encoding: .utf8) ?? ""
            return ShellResult(code: proc.terminationStatus, output: text.trimmingCharacters(in: .whitespacesAndNewlines))
        } catch {
            return ShellResult(code: -1, output: error.localizedDescription)
        }
    }.value
}

func shellQuote(_ s: String) -> String {
    "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
}

func normalizeSingleLine(_ raw: String) -> String {
    raw.components(separatedBy: .whitespacesAndNewlines)
        .filter { !$0.isEmpty }
        .joined(separator: " ")
}

func detectLocalProxy() -> String {
    for port in [7897, 7890, 10808, 1087] {
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(port).bigEndian
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { continue }
        var tv = timeval(tv_sec: 0, tv_usec: 150_000)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        let res = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        close(fd)
        if res == 0 {
            return "http://127.0.0.1:\(port)"
        }
    }
    return ""
}

func parseConnectInput(_ raw: String) -> ParsedInput? {
    let text = normalizeSingleLine(raw)
    guard !text.isEmpty else { return nil }

    func firstMatch(_ pattern: String) -> String? {
        guard let re = try? NSRegularExpression(pattern: pattern),
              let m = re.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
              let r = Range(m.range, in: text) else { return nil }
        return String(text[r])
    }

    guard var url = firstMatch(#"https://[a-zA-Z0-9.-]+\.trycloudflare\.com(?:/v1)?"#)
        ?? firstMatch(#"https?://[^\s"'`<>]+"#) else {
        return nil
    }
    while url.hasSuffix("/") || url.hasSuffix(")") || url.hasSuffix(",") || url.hasSuffix(".") {
        url.removeLast()
    }
    let rootURL = url.hasSuffix("/v1") ? String(url.dropLast(3)) : url
    let apiBase = rootURL + "/v1"
    let host = URL(string: rootURL)?.host ?? rootURL

    guard let apiKey = firstMatch(#"sk-(?:ds|qwen4)-[A-Za-z0-9_-]+"#)
        ?? firstMatch(#"sk-[A-Za-z0-9_-]{8,}"#) else {
        return nil
    }

    let lower = text.lowercased()
    let isQwen = apiKey.hasPrefix("sk-qwen4-") || lower.contains("qwen4")
    let family = isQwen ? "qwen4-35b" : "deepseek-1214"
    let providerID = isQwen ? "colab-qwen4" : "colab-deepseek"
    let displayName = isQwen ? "Qwen4-35B" : "DeepSeek-1214"
    let prefix = String(apiKey.prefix(10))
    let suffix = String(apiKey.suffix(4))
    let masked = apiKey.count > 14 ? "\(prefix)••\(suffix)" : apiKey

    return ParsedInput(
        family: family,
        providerID: providerID,
        displayName: displayName,
        apiBase: apiBase,
        host: host,
        apiKey: apiKey,
        maskedKey: masked
    )
}

@MainActor
final class AppState: ObservableObject {
    @Published var inputText: String = ""
    @Published var isConnecting: Bool = false
    @Published var isRefreshing: Bool = false
    @Published var isStopping: Bool = false
    @Published var copiedColabLink: Bool = false
    @Published var statusMessage: String = ""
    @Published var statusIsError: Bool = false
    @Published var needsCodexRestart: Bool = false
    @Published var sessions: [String] = []
    @Published var sessionError: String = ""
    @Published var providers: [ProviderRow] = []
    @Published var launchAtLogin: Bool = false

    let repoDir: String
    let colabURL = URL(string: "https://colab.research.google.com/drive/15_NKVUU3_ZVhiIN-m0WLjPmVPlA6HqiX")!
    private let homeDir = FileManager.default.homeDirectoryForCurrentUser.path
    private let launchAgentURL: URL
    private var lastClipboardSeen: String = ""
    private var pollTimer: Timer?
    var onSessionCountChanged: ((Int) -> Void)?

    init() {
        self.repoDir = (Bundle.main.object(forInfoDictionaryKey: "ColabLLMRepoPath") as? String)
            ?? "\(homeDir)/个人项目/colab-llm"
        self.launchAgentURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/com.favbus.colab-llm.plist")
        self.launchAtLogin = FileManager.default.fileExists(atPath: launchAgentURL.path)
        self.providers = loadProvidersFromDisk()
    }

    var parsed: ParsedInput? {
        parseConnectInput(inputText)
    }

    func onPopoverOpen() {
        checkClipboardForAutoFill()
        Task { await refreshAll() }
    }

    func pasteFromClipboard() {
        if let str = NSPasteboard.general.string(forType: .string) {
            let clean = normalizeSingleLine(str)
            inputText = clean
            lastClipboardSeen = clean
        }
    }

    private func checkClipboardForAutoFill() {
        guard !isConnecting,
              let raw = NSPasteboard.general.string(forType: .string) else { return }
        let clip = normalizeSingleLine(raw)
        guard !clip.isEmpty,
              clip != lastClipboardSeen,
              let parsed = parseConnectInput(clip),
              parsed.host.hasSuffix(".trycloudflare.com") else { return }
        let alreadyConnected = providers.contains { $0.baseURL == parsed.apiBase && $0.apiKey == parsed.apiKey }
        if inputText.isEmpty && !alreadyConnected {
            inputText = clip
            lastClipboardSeen = clip
        }
    }

    func copyColabLink() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(colabURL.absoluteString, forType: .string)
        copiedColabLink = true
        Task {
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            copiedColabLink = false
        }
    }

    func openWebUI(for row: ProviderRow) {
        let root = row.baseURL.hasSuffix("/v1") ? String(row.baseURL.dropLast(3)) : row.baseURL
        if let url = URL(string: root) {
            NSWorkspace.shared.open(url)
        }
    }

    func refreshAll() async {
        guard !isRefreshing else { return }
        isRefreshing = true
        defer { isRefreshing = false }

        var diskProviders = loadProvidersFromDisk()
        async let sessionsTask = fetchColabSessions()
        let proxy = detectLocalProxy()

        for i in diskProviders.indices {
            let p = diskProviders[i]
            diskProviders[i].online = await probeEndpoint(id: p.id, baseURL: p.baseURL, apiKey: p.apiKey, proxy: proxy)
        }
        providers = diskProviders

        let (foundSessions, err) = await sessionsTask
        sessions = foundSessions
        sessionError = err
        onSessionCountChanged?(foundSessions.count)
        updatePollTimer(active: !foundSessions.isEmpty)
    }

    private func updatePollTimer(active: Bool) {
        if active {
            guard pollTimer == nil else { return }
            pollTimer = Timer.scheduledTimer(withTimeInterval: 180, repeats: true) { [weak self] _ in
                Task { @MainActor in
                    await self?.refreshAll()
                }
            }
        } else {
            pollTimer?.invalidate()
            pollTimer = nil
        }
    }

    func connect() async {
        guard let parsed = parsed, !isConnecting else { return }
        let prevModelID = providers.first(where: { $0.id == parsed.providerID })?.modelID
        isConnecting = true
        needsCodexRestart = false
        statusMessage = "正在接入 \(parsed.displayName) 并同步配置…"
        statusIsError = false

        let scriptPath = "\(repoDir)/\(parsed.family)/connect.sh"
        let cmd = "\(shellQuote(scriptPath)) \(shellQuote(parsed.apiBase)) \(shellQuote(parsed.apiKey))"
        let res = await runShell(cmd)

        isConnecting = false
        if res.code == 0 {
            let lines = res.output.components(separatedBy: .newlines).map { $0.trimmingCharacters(in: .whitespaces) }
            if let chatLine = lines.last(where: { $0.contains("✓ chat") }) {
                statusMessage = chatLine.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            } else {
                statusMessage = "✓ 已接通 \(parsed.displayName)"
            }
            statusIsError = false
            inputText = ""
            await refreshAll()
            let newModelID = providers.first(where: { $0.id == parsed.providerID })?.modelID
            let codexRunning = !NSRunningApplication.runningApplications(withBundleIdentifier: "com.openai.codex").isEmpty
            needsCodexRestart = codexRunning && prevModelID != nil && newModelID != nil && prevModelID != newModelID
        } else {
            let tail = res.output.components(separatedBy: .newlines).suffix(3).joined(separator: " ")
            statusMessage = tail.isEmpty ? "接入失败（退出码 \(res.code)）" : tail
            statusIsError = true
        }
    }

    func restartCodex() async {
        for app in NSRunningApplication.runningApplications(withBundleIdentifier: "com.openai.codex") {
            app.terminate()
        }
        try? await Task.sleep(nanoseconds: 1_200_000_000)
        if let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.openai.codex") {
            let cfg = NSWorkspace.OpenConfiguration()
            _ = try? await NSWorkspace.shared.openApplication(at: url, configuration: cfg)
        }
        needsCodexRestart = false
    }

    func stopSession(_ sid: String) async {
        guard !isStopping else { return }
        isStopping = true
        statusMessage = "正在停止 \(sid)…"
        statusIsError = false

        let proxy = detectLocalProxy()
        let prefix = proxy.isEmpty ? "" : "HTTPS_PROXY=\(shellQuote(proxy)) "
        let res = await runShell("\(prefix)\(shellQuote("\(homeDir)/.local/bin/colab")) stop -s \(shellQuote(sid))")

        isStopping = false
        if res.code == 0 {
            statusMessage = "✓ 已停止 \(sid)，计费结束"
            statusIsError = false
        } else {
            statusMessage = res.output.isEmpty ? "停机失败" : res.output
            statusIsError = true
        }
        await refreshAll()
    }

    func setLaunchAtLogin(_ enabled: Bool) {
        launchAtLogin = enabled
        let fm = FileManager.default
        if enabled {
            let appBin = Bundle.main.executablePath ?? "/Applications/Colab LLM.app/Contents/MacOS/ColabLLM"
            let plist: [String: Any] = [
                "Label": "com.favbus.colab-llm",
                "ProgramArguments": [appBin],
                "RunAtLoad": true,
                "KeepAlive": false
            ]
            try? fm.createDirectory(at: launchAgentURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            if let data = try? PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0) {
                try? data.write(to: launchAgentURL)
            }
        } else {
            try? fm.removeItem(at: launchAgentURL)
        }
    }

    private func fetchColabSessions() async -> ([String], String) {
        let proxy = detectLocalProxy()
        let prefix = proxy.isEmpty ? "" : "HTTPS_PROXY=\(shellQuote(proxy)) "
        let res = await runShell("\(prefix)\(shellQuote("\(homeDir)/.local/bin/colab")) sessions")
        guard res.code == 0 else {
            return ([], "无法查询 Colab 会话（检查代理或网络）")
        }
        guard let re = try? NSRegularExpression(pattern: #"(?:gpu|tpu|cpu|m-s)-[a-zA-Z0-9_-]+"#) else {
            return ([], "")
        }
        let matches = re.matches(in: res.output, range: NSRange(res.output.startIndex..., in: res.output))
        var seen = Set<String>()
        var ids: [String] = []
        for m in matches {
            if let r = Range(m.range, in: res.output) {
                let s = String(res.output[r])
                if seen.insert(s).inserted {
                    ids.append(s)
                }
            }
        }
        return (ids, "")
    }

    private func probeEndpoint(id: String, baseURL: String, apiKey: String, proxy: String) async -> Bool {
        guard !baseURL.isEmpty, !apiKey.isEmpty else { return false }
        let root = baseURL.hasSuffix("/v1") ? String(baseURL.dropLast(3)) : baseURL
        let url = id == "colab-qwen4" ? "\(root)/health" : "\(root)/v1/models"
        let prefix = proxy.isEmpty ? "" : "HTTPS_PROXY=\(shellQuote(proxy)) "
        let res = await runShell("\(prefix)curl -fsS --max-time 3 -H \(shellQuote("Authorization: Bearer \(apiKey)")) \(shellQuote(url)) >/dev/null")
        return res.code == 0
    }

    private func loadProvidersFromDisk() -> [ProviderRow] {
        let path = "\(homeDir)/.config/magpie/providers.json"
        guard let data = FileManager.default.contents(atPath: path),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let list = json["providers"] as? [[String: Any]] else { return [] }

        let targets = [
            ("colab-deepseek", "DeepSeek-1214"),
            ("colab-qwen4", "Qwen4-35B"),
        ]
        var rows: [ProviderRow] = []
        for (pid, title) in targets {
            guard let item = list.first(where: { ($0["id"] as? String) == pid }) else { continue }
            let models = (item["models"] as? [String]) ?? []
            let modelID = models.first ?? "—"
            let variant = modelID.contains("uncensored") ? "无审查" : "官方"
            let contexts = (item["contexts"] as? [String: Any]) ?? [:]
            let ctxInt = (contexts[modelID] as? Int) ?? (contexts["*"] as? Int) ?? 0
            let ctxLabel = ctxInt >= 1024 ? "\(ctxInt / 1024)K" : "—"
            let chatURL = (item["chat"] as? String) ?? ""
            let key = (item["key"] as? String) ?? ""
            let prevOnline = providers.first(where: { $0.id == pid })?.online ?? false
            rows.append(ProviderRow(
                id: pid,
                title: title,
                modelID: modelID,
                variantLabel: variant,
                contextLabel: ctxLabel,
                baseURL: chatURL,
                apiKey: key,
                online: prevOnline
            ))
        }
        return rows
    }
}

struct PopoverView: View {
    @ObservedObject var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            connectCard
            providersCard
            sessionsCard
            footer
        }
        .padding(14)
        .frame(width: 364)
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: "cpu")
                .font(.system(size: 14, weight: .semibold))
            Text("Colab LLM")
                .font(.system(size: 14, weight: .semibold))

            HStack(spacing: 4) {
                Circle()
                    .fill(state.sessions.isEmpty ? Color.secondary.opacity(0.45) : Color.green)
                    .frame(width: 6, height: 6)
                Text(state.sessions.isEmpty ? "空闲" : "运行中 · \(state.sessions.count)")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(state.sessions.isEmpty ? .secondary : .primary)
            }
            .padding(.horizontal, 7)
            .padding(.vertical, 2.5)
            .background(Capsule().fill(Color.primary.opacity(0.06)))

            Spacer()

            Button {
                state.copyColabLink()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: state.copiedColabLink ? "checkmark" : "link")
                        .font(.system(size: 10, weight: .semibold))
                    Text(state.copiedColabLink ? "已复制" : "Colab 链接")
                        .font(.system(size: 11, weight: .medium))
                }
                .foregroundStyle(state.copiedColabLink ? Color.green : Color.primary)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .help("复制云端 Colab 启动器链接")

            Button {
                Task { await state.refreshAll() }
            } label: {
                if state.isRefreshing {
                    ProgressView()
                        .controlSize(.mini)
                        .frame(width: 14, height: 14)
                } else {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 12.5))
                        .frame(width: 14, height: 14)
                }
            }
            .buttonStyle(.borderless)
            .disabled(state.isRefreshing)
            .help("刷新状态")
        }
    }

    private var connectCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                TextField("粘贴 Colab 卡片命令、URL 与 Key", text: $state.inputText)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12))
                    .disabled(state.isConnecting)
                    .onSubmit {
                        if state.parsed != nil {
                            Task { await state.connect() }
                        }
                    }

                if !state.inputText.isEmpty {
                    Button {
                        state.inputText = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.borderless)
                }

                Button {
                    state.pasteFromClipboard()
                } label: {
                    Image(systemName: "doc.on.clipboard")
                        .font(.system(size: 12))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("从剪贴板粘贴")
            }

            if let p = state.parsed {
                HStack(spacing: 6) {
                    Text(p.displayName)
                        .font(.system(size: 10.5, weight: .semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color.accentColor.opacity(0.15)))
                        .foregroundStyle(Color.accentColor)
                    Text(p.host)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    Text(p.maskedKey)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(.tertiary)
                }
            } else if !state.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Text("未识别到完整的公网 URL 和 sk-… 密钥")
                    .font(.system(size: 11))
                    .foregroundStyle(.orange)
            }

            Button {
                Task { await state.connect() }
            } label: {
                HStack(spacing: 6) {
                    if state.isConnecting {
                        ProgressView()
                            .controlSize(.small)
                            .scaleEffect(0.75)
                    }
                    Text(connectButtonTitle)
                        .font(.system(size: 12, weight: .medium))
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.regular)
            .disabled(state.parsed == nil || state.isConnecting)

            if !state.statusMessage.isEmpty {
                HStack(alignment: .center, spacing: 8) {
                    Text(state.statusMessage)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(state.statusIsError ? Color.red : Color.green)
                        .lineLimit(3)
                        .textSelection(.enabled)
                    if state.needsCodexRestart {
                        Spacer(minLength: 4)
                        Button("重启 Codex") {
                            Task { await state.restartCodex() }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(11)
        .background(cardBackground)
    }

    private var connectButtonTitle: String {
        if state.isConnecting { return "接入并同步中…" }
        if let p = state.parsed { return "一键接入 \(p.displayName)" }
        return "一键接入"
    }

    private var providersCard: some View {
        VStack(alignment: .leading, spacing: 7) {
            Text("当前模型")
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)

            ForEach(state.providers) { row in
                HStack(spacing: 8) {
                    Circle()
                        .fill(row.online ? Color.green : Color.secondary.opacity(0.35))
                        .frame(width: 7, height: 7)
                    Text(row.title)
                        .font(.system(size: 12, weight: .medium))
                    Text(row.variantLabel)
                        .font(.system(size: 10.5))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1.5)
                        .background(Capsule().fill(Color.primary.opacity(0.07)))
                        .foregroundStyle(.secondary)
                    Text(row.contextLabel)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        state.openWebUI(for: row)
                    } label: {
                        HStack(spacing: 3) {
                            Text("WebUI")
                                .font(.system(size: 10.5))
                            Image(systemName: "arrow.up.right")
                                .font(.system(size: 8.5))
                        }
                        .foregroundStyle(row.online ? .primary : .tertiary)
                    }
                    .buttonStyle(.borderless)
                    .disabled(!row.online)
                    .help(row.online ? "打开模型 WebUI" : "当前未在线")
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(11)
        .background(cardBackground)
    }

    private var sessionsCard: some View {
        VStack(alignment: .leading, spacing: 7) {
            Text("Colab 云端")
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)

            if !state.sessionError.isEmpty {
                Text(state.sessionError)
                    .font(.system(size: 11))
                    .foregroundStyle(.orange)
            } else if state.sessions.isEmpty {
                HStack(spacing: 7) {
                    Circle()
                        .fill(Color.secondary.opacity(0.35))
                        .frame(width: 7, height: 7)
                    Text("0 活跃会话（未计费）")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                    Spacer()
                }
            } else {
                ForEach(state.sessions, id: \.self) { sid in
                    HStack(spacing: 8) {
                        Circle()
                            .fill(Color.green)
                            .frame(width: 7, height: 7)
                        Text(sid)
                            .font(.system(size: 11.5, design: .monospaced))
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        Button(role: .destructive) {
                            Task { await state.stopSession(sid) }
                        } label: {
                            Text(state.isStopping ? "停止中…" : "停止计费")
                                .font(.system(size: 11, weight: .medium))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .tint(.red)
                        .disabled(state.isStopping)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(11)
        .background(cardBackground)
    }

    private var footer: some View {
        HStack {
            Toggle("开机自启", isOn: Binding(
                get: { state.launchAtLogin },
                set: { state.setLaunchAtLogin($0) }
            ))
            .toggleStyle(.checkbox)
            .font(.system(size: 11.5))
            .foregroundStyle(.secondary)

            Spacer()

            Button("退出") {
                NSApp.terminate(nil)
            }
            .buttonStyle(.borderless)
            .font(.system(size: 11.5))
            .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 2)
        .padding(.top, 2)
    }

    private var cardBackground: some View {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
            .fill(Color.primary.opacity(0.045))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.5)
            )
    }
}

final class CodexCatalogGuard: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.favbus.colab-llm.catalog-guard", qos: .utility)
    private let dirPath: String
    private let filePath: String
    private let rules: [(prefix: String, allowed: Set<String>)] = [
        ("colab-deepseek/", ["none", "low", "high", "max"]),
        ("colab-qwen4/", ["low", "high", "xhigh"]),
    ]
    private var dirSource: DispatchSourceFileSystemObject?
    private var fileSource: DispatchSourceFileSystemObject?
    private var pendingWork: DispatchWorkItem?
    private var lastStamp: (ino: UInt64, size: Int64, sec: Int, nsec: Int)?

    init() {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        self.dirPath = "\(home)/.codex"
        self.filePath = "\(home)/.codex/magpie-desktop-models.json"
    }

    func start() {
        queue.async { [weak self] in
            self?.watchDirectory()
            self?.watchFile()
            self?.cleanIfNeeded()
        }
    }

    private func fileStamp() -> (ino: UInt64, size: Int64, sec: Int, nsec: Int)? {
        var st = stat()
        guard stat(filePath, &st) == 0 else { return nil }
        return (st.st_ino, st.st_size, st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec)
    }

    private func scheduleClean() {
        pendingWork?.cancel()
        let item = DispatchWorkItem { [weak self] in
            self?.cleanIfNeeded()
            self?.watchFile()
        }
        pendingWork = item
        queue.asyncAfter(deadline: .now() + 0.15, execute: item)
    }

    private func watchDirectory() {
        dirSource?.cancel()
        dirSource = nil
        let fd = open(dirPath, O_EVTONLY)
        guard fd >= 0 else { return }
        let src = DispatchSource.makeFileSystemObjectSource(fileDescriptor: fd, eventMask: [.write, .rename], queue: queue)
        src.setEventHandler { [weak self] in
            self?.scheduleClean()
        }
        src.setCancelHandler { close(fd) }
        src.resume()
        dirSource = src
    }

    private func watchFile() {
        fileSource?.cancel()
        fileSource = nil
        let fd = open(filePath, O_EVTONLY)
        guard fd >= 0 else { return }
        let src = DispatchSource.makeFileSystemObjectSource(fileDescriptor: fd, eventMask: [.write, .extend, .rename, .delete], queue: queue)
        src.setEventHandler { [weak self] in
            self?.scheduleClean()
        }
        src.setCancelHandler { close(fd) }
        src.resume()
        fileSource = src
    }

    private func cleanIfNeeded() {
        guard let stamp = fileStamp() else { return }
        if let last = lastStamp, last == stamp { return }
        lastStamp = stamp

        guard let data = FileManager.default.contents(atPath: filePath),
              var root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              var models = root["models"] as? [[String: Any]] else { return }

        var changed = false
        for i in models.indices {
            guard let slug = models[i]["slug"] as? String else { continue }
            for rule in rules where slug.hasPrefix(rule.prefix) {
                if (models[i]["default_reasoning_level"] as? String) != "high" {
                    models[i]["default_reasoning_level"] = "high"
                    changed = true
                }
                if let levels = models[i]["supported_reasoning_levels"] as? [[String: Any]] {
                    let filtered = levels.filter {
                        guard let eff = $0["effort"] as? String else { return false }
                        return rule.allowed.contains(eff)
                    }
                    if filtered.count != levels.count {
                        models[i]["supported_reasoning_levels"] = filtered
                        changed = true
                    }
                }
            }
        }
        guard changed else { return }

        root["models"] = models
        guard var out = try? JSONSerialization.data(withJSONObject: root, options: [.prettyPrinted, .withoutEscapingSlashes]) else { return }
        out.append(0x0A)
        let tmpPath = filePath + ".guard.tmp"
        do {
            try out.write(to: URL(fileURLWithPath: tmpPath))
            if Darwin.rename(tmpPath, filePath) == 0 {
                lastStamp = fileStamp()
            } else {
                try? FileManager.default.removeItem(atPath: tmpPath)
            }
        } catch {
            try? FileManager.default.removeItem(atPath: tmpPath)
        }
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSPopoverDelegate {
    private var statusItem: NSStatusItem!
    private var popover: NSPopover!
    private let state = AppState()
    private let catalogGuard = CodexCatalogGuard()

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        setupEditMenu()
        catalogGuard.start()

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        updateStatusIcon(activeCount: 0)
        if let btn = statusItem.button {
            btn.action = #selector(togglePopover(_:))
            btn.target = self
        }

        popover = NSPopover()
        popover.behavior = .transient
        popover.animates = true
        popover.delegate = self
        let hosting = NSHostingController(rootView: PopoverView(state: state))
        hosting.sizingOptions = .preferredContentSize
        popover.contentViewController = hosting

        state.onSessionCountChanged = { [weak self] count in
            self?.updateStatusIcon(activeCount: count)
        }
        Task { await state.refreshAll() }
    }

    private func setupEditMenu() {
        let mainMenu = NSMenu()
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)
        NSApp.mainMenu = mainMenu
    }

    private func updateStatusIcon(activeCount: Int) {
        guard let btn = statusItem.button else { return }
        let symbol = activeCount > 0 ? "cpu.fill" : "cpu"
        let img = NSImage(systemSymbolName: symbol, accessibilityDescription: "Colab LLM")
        img?.isTemplate = true
        btn.image = img
        btn.imagePosition = activeCount > 0 ? .imageLeading : .imageOnly
        btn.title = activeCount > 0 ? " \(activeCount)" : ""
        btn.toolTip = activeCount > 0 ? "Colab LLM · \(activeCount) 个活跃会话" : "Colab LLM · 空闲"
    }

    @objc private func togglePopover(_ sender: AnyObject?) {
        guard let btn = statusItem.button else { return }
        if popover.isShown {
            popover.performClose(sender)
        } else {
            NSApp.activate(ignoringOtherApps: true)
            popover.show(relativeTo: btn.bounds, of: btn, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
            state.onPopoverOpen()
        }
    }
}

@main
struct ColabLLMMain {
    @MainActor static let delegate = AppDelegate()

    @MainActor
    static func main() {
        let app = NSApplication.shared
        app.delegate = delegate
        app.run()
    }
}
