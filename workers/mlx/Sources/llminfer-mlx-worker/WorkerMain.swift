import CoreImage
import Foundation
import MLX
import MLXGuidedGeneration
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers

private struct LocalTokenizerBridge: MLXLMCommon.Tokenizer, @unchecked Sendable {
    let upstream: any Tokenizers.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        overrideTemplate: String,
        addGenerationPrompt: Bool
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages,
                chatTemplate: overrideTemplate.isEmpty ? nil : .literal(overrideTemplate),
                addGenerationPrompt: addGenerationPrompt,
                truncation: false,
                maxLength: nil,
                tools: nil,
                additionalContext: nil
            )
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

private struct LocalTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await Tokenizers.AutoTokenizer.from(modelFolder: directory)
        return LocalTokenizerBridge(upstream: upstream)
    }
}

// Private binary length-prefixed JSON IPC protocol v1 over stdin/stdout.
// All diagnostics go strictly to stderr so stdout carries only IPC frames.

private let kProtocolVersion = 1
private let kWorkerVersion = "0.3.0-mlx-swift-lm-3.33.0"
private let kMaxFrameBytes = 32 * 1024 * 1024 // 32 MiB hard cap aligned with C++ MediaLimits (20 MiB raw -> ~26.7 MiB base64)

private func logStderr(_ msg: String) {
    let line = "[llminfer-mlx-worker] \(msg)\n"
    if let data = line.data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private final class UncheckedSendableBox<T>: @unchecked Sendable {
    var value: T
    init(_ value: T) {
        self.value = value
    }
}

private struct CachedPrefixState {
    var cacheKey: String
    var boundaryId: String
    var kvCache: [any KVCache]
    var lmState: LMOutput.State?
    var committedTokens: [Int]
}

private struct GuidedGenerationCache {
    let grammarTokenizer: GrammarTokenizer
    let closingBias: MLXArray
    let whitespaceBias: MLXArray
    let whitespaceTokenIDs: Set<Int>
}

private struct PrefillAwarePenaltyProcessor: LogitProcessor {
    let fullPromptTokens: MLXArray
    var inner: any LogitProcessor

    mutating func prompt(_ prompt: MLXArray) {
        inner.prompt(fullPromptTokens)
    }

    func process(logits: MLXArray) -> MLXArray {
        inner.process(logits: logits)
    }

    mutating func didSample(token: MLXArray) {
        inner.didSample(token: token)
    }

    mutating func didEmit(token: Int) {
        inner.didEmit(token: token)
    }

    mutating func finalizeGeneration() {
        inner.finalizeGeneration()
    }
}

private enum WorkerGenerationError: Error {
    case invalidArgument(String)
    case invalidSchema(String)
    case contextOverflow(String)
}

private final class FrameChannel: @unchecked Sendable {
    private let writeLock = NSLock()
    private let inFd: Int32 = STDIN_FILENO
    private let outFd: Int32 = STDOUT_FILENO

    func readExact(_ count: Int) -> Data? {
        var buffer = Data(count: count)
        var got = 0
        while got < count {
            let n = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(inFd, base.advanced(by: got), count - got)
            }
            if n < 0 {
                if errno == EINTR { continue }
                return nil
            }
            if n == 0 {
                return nil
            }
            got += n
        }
        return buffer
    }

    func readFrame() -> [String: Any]? {
        guard let lenData = readExact(4) else { return nil }
        let lenBE = lenData.withUnsafeBytes { $0.load(as: UInt32.self) }
        let len = Int(UInt32(bigEndian: lenBE))
        guard len > 0 && len <= kMaxFrameBytes else {
            logStderr("Invalid frame length: \(len)")
            return nil
        }
        guard let payload = readExact(len) else { return nil }
        guard let obj = try? JSONSerialization.jsonObject(with: payload, options: []),
              let dict = obj as? [String: Any] else {
            logStderr("Failed to parse JSON IPC frame")
            return nil
        }
        return dict
    }

    func sendFrame(_ dict: [String: Any]) {
        guard let payload = try? JSONSerialization.data(withJSONObject: dict, options: []) else {
            return
        }
        var lenBE = UInt32(payload.count).bigEndian
        let header = Data(bytes: &lenBE, count: 4)

        writeLock.lock()
        defer { writeLock.unlock() }
        writeAll(header)
        writeAll(payload)
    }

    private func writeAll(_ data: Data) {
        var sent = 0
        while sent < data.count {
            let n = data.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.write(outFd, base.advanced(by: sent), data.count - sent)
            }
            if n < 0 {
                if errno == EINTR { continue }
                return
            }
            if n == 0 { return }
            sent += n
        }
    }
}

private final class WorkerState: @unchecked Sendable {
    var container: ModelContainer?
    var loadedPath: String?
    var cachedPrefix: CachedPrefixState?
    var guidedCache: GuidedGenerationCache?

    private let cancelLock = NSLock()
    private var cancelledRequestIds: Set<UInt64> = []
    private var activeTasks: [UInt64: Task<(frame: [String: Any], nextPrefix: UncheckedSendableBox<CachedPrefixState?>, guidedCache: UncheckedSendableBox<GuidedGenerationCache?>), Never>] = [:]

    func markCancelled(_ reqId: UInt64) {
        cancelLock.lock()
        cancelledRequestIds.insert(reqId)
        let task = activeTasks[reqId]
        cancelLock.unlock()
        task?.cancel()
    }

    func registerTask(
        _ task: Task<(frame: [String: Any], nextPrefix: UncheckedSendableBox<CachedPrefixState?>, guidedCache: UncheckedSendableBox<GuidedGenerationCache?>), Never>,
        for reqId: UInt64
    ) {
        cancelLock.lock()
        activeTasks[reqId] = task
        let alreadyCancelled = cancelledRequestIds.contains(reqId)
        cancelLock.unlock()
        if alreadyCancelled {
            task.cancel()
        }
    }

    func unregisterTask(_ reqId: UInt64) {
        cancelLock.lock()
        activeTasks.removeValue(forKey: reqId)
        cancelledRequestIds.remove(reqId)
        cancelLock.unlock()
    }

    func isCancelled(_ reqId: UInt64) -> Bool {
        cancelLock.lock()
        let val = cancelledRequestIds.contains(reqId)
        cancelLock.unlock()
        return val
    }

    func clearCancelled(_ reqId: UInt64) {
        cancelLock.lock()
        cancelledRequestIds.remove(reqId)
        cancelLock.unlock()
    }
}

private func sendError(
    _ ch: FrameChannel,
    reqId: UInt64,
    message: String,
    detail: String = "",
    errorCode: String? = nil
) {
    var payload: [String: Any] = [
        "op": "error",
        "request_id": reqId,
        "message": message,
        "detail": detail
    ]
    if let errorCode, !errorCode.isEmpty {
        payload["error_code"] = errorCode
    }
    ch.sendFrame(payload)
}

private func makeErrorFrame(
    reqId: UInt64,
    message: String,
    detail: String = "",
    errorCode: String? = nil
) -> [String: Any] {
    var payload: [String: Any] = [
        "op": "error",
        "request_id": reqId,
        "message": message,
        "detail": detail
    ]
    if let errorCode, !errorCode.isEmpty {
        payload["error_code"] = errorCode
    }
    return payload
}

private func toSendableValue(_ value: Any) -> (any Sendable)? {
    if let s = value as? String {
        return s
    }
    if let n = value as? NSNumber {
        if CFGetTypeID(n) == CFBooleanGetTypeID() {
            return n.boolValue
        }
        if CFNumberIsFloatType(n) {
            return n.doubleValue
        }
        return n.intValue
    }
    if let arr = value as? [Any] {
        return arr.compactMap { toSendableValue($0) }
    }
    if let dict = value as? [String: Any] {
        var out: [String: any Sendable] = [:]
        out.reserveCapacity(dict.count)
        for (k, v) in dict {
            if let sv = toSendableValue(v) {
                out[k] = sv
            }
        }
        return out
    }
    return nil
}

private func longestCommonPrefix(_ a: [Int], _ b: [Int]) -> Int {
    let n = min(a.count, b.count)
    var i = 0
    while i < n && a[i] == b[i] {
        i += 1
    }
    return i
}

private func computeKVCacheBytes(_ cache: [any KVCache]) -> UInt64 {
    cache.reduce(0) { total, layer in
        let arrays = (layer as? BaseKVCache)?.innerState() ?? layer.state
        let layerBytes = arrays.reduce(UInt64(0)) { $0 + UInt64($1.nbytes) }
        return total + layerBytes
    }
}

private func buildStopTokenIds(
    modelConfiguration: ModelConfiguration,
    tokenizer: any MLXLMCommon.Tokenizer
) -> Set<Int> {
    var stopTokenIds = modelConfiguration.eosTokenIds
    if let tokenizerEOS = tokenizer.eosTokenId {
        stopTokenIds.insert(tokenizerEOS)
    }
    for token in modelConfiguration.extraEOSTokens {
        if let id = tokenizer.convertTokenToId(token) {
            stopTokenIds.insert(id)
        }
    }
    return stopTokenIds
}

@main
struct LLminferMlxWorker {
    static func main() async {
        // Ignore SIGPIPE so broken parent pipe exits cleanly via EOF
        signal(SIGPIPE, SIG_IGN)

        let channel = FrameChannel()
        let state = WorkerState()

        // Frame reader loop feeds an AsyncStream so cancel frames can arrive concurrently during generation
        let frameStream = AsyncStream<[String: Any]> { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                while let frame = channel.readFrame() {
                    if let op = frame["op"] as? String, op == "cancel" {
                        let reqId = (frame["request_id"] as? NSNumber)?.uint64Value ?? 0
                        state.markCancelled(reqId)
                        continue
                    }
                    continuation.yield(frame)
                }
                continuation.finish()
            }
        }

        for await req in frameStream {
            let op = (req["op"] as? String) ?? ""
            let reqId = (req["request_id"] as? NSNumber)?.uint64Value ?? 0

            switch op {
            case "hello":
                let clientProto = (req["protocol_version"] as? NSNumber)?.intValue ?? 0
                if clientProto != kProtocolVersion {
                    sendError(channel, reqId: reqId,
                              message: "Unsupported IPC protocol version \(clientProto)")
                    continue
                }
                channel.sendFrame([
                    "op": "hello_ack",
                    "request_id": reqId,
                    "protocol_version": kProtocolVersion,
                    "worker_version": kWorkerVersion,
                    "capabilities": [
                        "streaming": true,
                        "cancellation": true,
                        "local_only": true,
                        "prefix_cache": true,
                        "guided_generation": true
                    ]
                ])

            case "shutdown":
                let hadContainer = (state.container != nil)
                state.cachedPrefix = nil
                state.guidedCache = nil
                state.container = nil
                state.loadedPath = nil
                if hadContainer {
                    MLX.Memory.clearCache()
                }
                channel.sendFrame(["op": "shutdown_ack", "request_id": reqId])
                return

            case "unload_model":
                let hadContainer = (state.container != nil)
                state.cachedPrefix = nil
                state.guidedCache = nil
                state.container = nil
                state.loadedPath = nil
                if hadContainer {
                    MLX.Memory.clearCache()
                }
                channel.sendFrame(["op": "unload_ack", "request_id": reqId])

            case "reset_context":
                state.cachedPrefix = nil
                if state.container != nil {
                    MLX.Memory.clearCache()
                }
                channel.sendFrame([
                    "op": "reset_context_ack",
                    "request_id": reqId
                ])

            case "load_model":
                guard let path = req["path"] as? String, !path.isEmpty else {
                    sendError(channel, reqId: reqId, message: "Missing model path")
                    continue
                }
                do {
                    let hadContainer = (state.container != nil)
                    state.cachedPrefix = nil
                    state.guidedCache = nil
                    state.container = nil
                    if hadContainer {
                        MLX.Memory.clearCache()
                    }
                    let dirUrl = URL(fileURLWithPath: path, isDirectory: true)
                    let cfgUrl = dirUrl.appendingPathComponent("config.json")
                    var isVisionModel = false
                    if let cfgData = try? Data(contentsOf: cfgUrl),
                       let cfgObj = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any],
                       cfgObj["vision_config"] != nil {
                        isVisionModel = true
                    }
                    let container: ModelContainer
                    if isVisionModel {
                        container = try await VLMModelFactory.shared.loadContainer(
                            from: dirUrl,
                            using: LocalTokenizerLoader()
                        )
                    } else {
                        container = try await LLMModelFactory.shared.loadContainer(
                            from: dirUrl,
                            using: LocalTokenizerLoader()
                        )
                    }
                    state.container = container
                    state.loadedPath = path
                    channel.sendFrame([
                        "op": "load_ack",
                        "request_id": reqId,
                        "path": path,
                        "active_memory_bytes": UInt64(MLX.Memory.activeMemory)
                    ])
                } catch {
                    sendError(channel, reqId: reqId,
                              message: "Failed to load MLX model",
                              detail: String(describing: error))
                }

            case "tokenize":
                guard let container = state.container else {
                    sendError(channel, reqId: reqId, message: "No MLX model loaded")
                    continue
                }
                let text = (req["text"] as? String) ?? ""
                let addSpecial = (req["add_special"] as? Bool) ?? true
                let tokens = await container.perform { context in
                    context.tokenizer.encode(text: text, addSpecialTokens: addSpecial)
                }
                channel.sendFrame([
                    "op": "tokenize_ack",
                    "request_id": reqId,
                    "tokens": tokens
                ])

            case "detokenize":
                guard let container = state.container else {
                    sendError(channel, reqId: reqId, message: "No MLX model loaded")
                    continue
                }
                let tokens = (req["tokens"] as? [Int]) ?? []
                let removeSpecial = (req["remove_special"] as? Bool) ?? false
                let decoded = await container.perform { context in
                    context.tokenizer.decode(tokenIds: tokens, skipSpecialTokens: removeSpecial)
                }
                channel.sendFrame([
                    "op": "detokenize_ack",
                    "request_id": reqId,
                    "text": decoded
                ])

            case "apply_chat_template":
                guard let container = state.container else {
                    sendError(channel, reqId: reqId, message: "No MLX model loaded")
                    continue
                }
                let rawMsgs = (req["messages"] as? [[String: Any]]) ?? []
                let addGenPrompt = (req["add_generation_prompt"] as? Bool) ?? true
                let overrideTemplate = (req["override_template"] as? String) ?? ""
                var msgs: [[String: any Sendable]] = []
                msgs.reserveCapacity(rawMsgs.count)
                for m in rawMsgs {
                    var clean: [String: any Sendable] = [:]
                    if let r = m["role"] as? String { clean["role"] = r }
                    if let c = m["content"] as? String { clean["content"] = c }
                    if let n = m["name"] as? String, !n.isEmpty { clean["name"] = n }
                    if let tcid = m["tool_call_id"] as? String, !tcid.isEmpty {
                        clean["tool_call_id"] = tcid
                    }
                    if let tcs = m["tool_calls"], let sendableTcs = toSendableValue(tcs) {
                        clean["tool_calls"] = sendableTcs
                    }
                    msgs.append(clean)
                }
                let finalMsgs = msgs
                do {
                    let prompt = try await container.perform { context in
                        let ids: [Int]
                        if let bridge = context.tokenizer as? LocalTokenizerBridge {
                            ids = try bridge.applyChatTemplate(
                                messages: finalMsgs,
                                overrideTemplate: overrideTemplate,
                                addGenerationPrompt: addGenPrompt
                            )
                        } else {
                            let extra: [String: any Sendable] = [
                                "add_generation_prompt": addGenPrompt
                            ]
                            ids = try context.tokenizer.applyChatTemplate(
                                messages: finalMsgs, tools: nil, additionalContext: extra)
                        }
                        return context.tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
                    }
                    channel.sendFrame([
                        "op": "apply_chat_template_ack",
                        "request_id": reqId,
                        "prompt": prompt
                    ])
                } catch {
                    sendError(channel, reqId: reqId,
                              message: "Failed to apply MLX tokenizer chat template",
                              detail: String(describing: error),
                              errorCode: overrideTemplate.isEmpty ? nil : "invalid_argument")
                }

            case "generate":
                guard let container = state.container else {
                    sendError(channel, reqId: reqId, message: "No MLX model loaded")
                    continue
                }
                let prompt = (req["prompt"] as? String) ?? ""
                let maxTokens = (req["max_tokens"] as? NSNumber)?.intValue ?? 512
                let temperature = (req["temperature"] as? NSNumber)?.floatValue ?? 0.7
                let topP = (req["top_p"] as? NSNumber)?.floatValue ?? 0.95
                let topK = (req["top_k"] as? NSNumber)?.intValue ?? 0
                let minP = (req["min_p"] as? NSNumber)?.floatValue ?? 0.0
                let repPenalty = (req["repeat_penalty"] as? NSNumber)?.floatValue
                let repeatLastN = (req["repeat_last_n"] as? NSNumber)?.intValue ?? 64
                let freqPenalty = (req["frequency_penalty"] as? NSNumber)?.floatValue
                let presPenalty = (req["presence_penalty"] as? NSNumber)?.floatValue
                let stopSeqs = (req["stop_sequences"] as? [String]) ?? []
                let contextLimit = (req["context_limit"] as? NSNumber)?.intValue ?? 0
                let seedVal = (req["seed"] as? NSNumber)?.uint64Value
                let addBos = (req["add_bos"] as? Bool) ?? false
                let prefixCachePolicy = (req["prefix_cache_policy"] as? String) ?? "off"
                let cacheKey = (req["cache_key"] as? String) ?? ""
                let boundaryId = (req["boundary_id"] as? String) ?? ""
                let jsonSchema = (req["json_schema"] as? String) ?? ""
                let responseFormatJson = (req["response_format_json"] as? Bool) ?? false
                let gbnfGrammar = (req["gbnf_grammar"] as? String) ?? ""
                let imageB64s = (req["images"] as? [String]) ?? []

                state.clearCancelled(reqId)

                // Detach cachedPrefix before generation so any error, cancel, or abort leaves no stale cache.
                let detachedPrefixBox = UncheckedSendableBox<CachedPrefixState?>(state.cachedPrefix)
                state.cachedPrefix = nil
                let guidedCacheBox = UncheckedSendableBox<GuidedGenerationCache?>(state.guidedCache)

                let task = Task<(frame: [String: Any], nextPrefix: UncheckedSendableBox<CachedPrefixState?>, guidedCache: UncheckedSendableBox<GuidedGenerationCache?>), Never> {
                    let resultNextPrefix = UncheckedSendableBox<CachedPrefixState?>(nil)
                    do {
                        let frame = try await container.perform { context -> [String: Any] in
                            let prevPrefix = detachedPrefixBox.value
                            detachedPrefixBox.value = nil

                            if !gbnfGrammar.isEmpty {
                                throw WorkerGenerationError.invalidSchema(
                                    "Raw GBNF grammar is not supported on MLX; use json_schema or response_format_json"
                                )
                            }

                            // Multimodal VLM path via MLXVLM / UserInput when images are attached
                            if !imageB64s.isEmpty {
                                // Explicitly reject unsupported guided JSON on VLM rather than silently ignoring it
                                if !jsonSchema.isEmpty || responseFormatJson {
                                    throw WorkerGenerationError.invalidSchema(
                                        "Structured JSON Schema / response_format_json is not yet supported on MLX VLM multimodal requests"
                                    )
                                }
                                var ciImages: [UserInput.Image] = []
                                ciImages.reserveCapacity(imageB64s.count)
                                for b64 in imageB64s {
                                    guard let rawData = Data(base64Encoded: b64),
                                          let ci = CIImage(data: rawData) else {
                                        throw WorkerGenerationError.invalidArgument(
                                            "Failed to decode base64 image payload in MLX VLM worker"
                                        )
                                    }
                                    ciImages.append(.ciImage(ci))
                                }
                                let tPreStart = DispatchTime.now().uptimeNanoseconds
                                let cleanPrompt = prompt.replacingOccurrences(of: "<__media__>", with: "")
                                let userInput = UserInput(prompt: .text(cleanPrompt), images: ciImages)
                                let lmInput = try await context.processor.prepare(input: userInput)
                                let promptTokenCount = lmInput.text.tokens.size
                                if contextLimit > 0 && promptTokenCount >= contextLimit {
                                    throw WorkerGenerationError.contextOverflow(
                                        "Multimodal prompt (\(promptTokenCount) tokens including images) exceeds configured context limit (\(contextLimit))"
                                    )
                                }
                                let effectiveMaxTokens = contextLimit > 0
                                    ? min(maxTokens, max(1, contextLimit - promptTokenCount))
                                    : maxTokens
                                let vlmParams = GenerateParameters(
                                    maxTokens: effectiveMaxTokens,
                                    temperature: temperature,
                                    topP: topP,
                                    repetitionPenalty: (repPenalty ?? 1.0) > 1.0 ? repPenalty : nil,
                                    repetitionContextSize: repeatLastN > 0 ? repeatLastN : 20
                                )
                                let tGenStart = DispatchTime.now().uptimeNanoseconds
                                let promptEvalMs = Double(tGenStart - tPreStart) / 1_000_000.0
                                var emittedText = ""
                                var pendingEmit = ""
                                let maxStopLen = stopSeqs.map { $0.count }.max() ?? 0
                                var matchedStop = ""
                                var compTokens = 0
                                var wasCancelled = false
                                var gotFirstToken = false
                                var ttftMs = 0.0
                                let stream = try MLXLMCommon.generate(
                                    input: lmInput,
                                    parameters: vlmParams,
                                    context: context
                                )
                                for await item in stream {
                                    if state.isCancelled(reqId) || Task.isCancelled {
                                        wasCancelled = true
                                        break
                                    }
                                    switch item {
                                    case .chunk(let chunkText):
                                        if !chunkText.isEmpty {
                                            if !gotFirstToken {
                                                ttftMs = Double(DispatchTime.now().uptimeNanoseconds - tPreStart) / 1_000_000.0
                                                gotFirstToken = true
                                            }
                                            compTokens += 1
                                            pendingEmit += chunkText
                                            var hitStop = false
                                            for st in stopSeqs where !st.isEmpty {
                                                if let r = pendingEmit.range(of: st) {
                                                    let safe = String(pendingEmit[..<r.lowerBound])
                                                    if !safe.isEmpty {
                                                        emittedText += safe
                                                        channel.sendFrame(["op": "token", "request_id": reqId, "text": safe])
                                                    }
                                                    pendingEmit = ""
                                                    matchedStop = st
                                                    hitStop = true
                                                    break
                                                }
                                            }
                                            if hitStop { break }
                                            let holdback = maxStopLen > 1 ? (maxStopLen - 1) : 0
                                            if pendingEmit.count > holdback {
                                                let emitCount = pendingEmit.count - holdback
                                                let idx = pendingEmit.index(pendingEmit.startIndex, offsetBy: emitCount)
                                                let safe = String(pendingEmit[..<idx])
                                                pendingEmit = String(pendingEmit[idx...])
                                                emittedText += safe
                                                channel.sendFrame(["op": "token", "request_id": reqId, "text": safe])
                                            }
                                        }
                                    case .info(let info):
                                        compTokens = info.generationTokenCount
                                    case .toolCall(let tc):
                                        // Preserve native MLX VLM tool call as structured XML block for ToolCallParser
                                        if let argsData = try? JSONSerialization.data(
                                            withJSONObject: ["name": tc.function.name, "arguments": tc.function.arguments.mapValues { $0.anyValue }]
                                        ), let argsStr = String(data: argsData, encoding: .utf8) {
                                            let block = "<tool_call>\n\(argsStr)\n</tool_call>"
                                            emittedText += block
                                            channel.sendFrame(["op": "token", "request_id": reqId, "text": block])
                                        }
                                    default:
                                        break
                                    }
                                    if !matchedStop.isEmpty { break }
                                }
                                if !wasCancelled && !pendingEmit.isEmpty {
                                    emittedText += pendingEmit
                                    channel.sendFrame(["op": "token", "request_id": reqId, "text": pendingEmit])
                                }
                                let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - tGenStart) / 1_000_000.0
                                if wasCancelled {
                                    return [
                                        "op": "cancelled",
                                        "request_id": reqId,
                                        "text": emittedText,
                                        "prompt_tokens": promptTokenCount,
                                        "completion_tokens": compTokens
                                    ]
                                }
                                return [
                                    "op": "done",
                                    "request_id": reqId,
                                    "text": emittedText,
                                    "finish_reason": (!matchedStop.isEmpty || compTokens < effectiveMaxTokens) ? "stop" : "length",
                                    "stop_sequence_matched": matchedStop,
                                    "prompt_tokens": promptTokenCount,
                                    "completion_tokens": compTokens,
                                    "cached_tokens": 0,
                                    "prefix_cache_reused": false,
                                    "full_prefill_reason": "multimodal_input",
                                    "ttft_ms": gotFirstToken ? ttftMs : (promptEvalMs + elapsedMs),
                                    "prompt_eval_ms": promptEvalMs,
                                    "generation_ms": elapsedMs
                                ]
                            }

                            var effectiveAddBos = addBos
                            if effectiveAddBos, let bos = context.tokenizer.bosToken,
                               !bos.isEmpty, prompt.hasPrefix(bos) {
                                effectiveAddBos = false
                            }
                            let promptIds = context.tokenizer.encode(
                                text: prompt, addSpecialTokens: effectiveAddBos)
                            if promptIds.isEmpty {
                                throw WorkerGenerationError.invalidArgument(
                                    "Prompt tokenized to zero tokens")
                            }
                            if contextLimit > 0 && promptIds.count >= contextLimit {
                                throw WorkerGenerationError.contextOverflow(
                                    "Prompt (\(promptIds.count) tokens) exceeds configured context limit (\(contextLimit))"
                                )
                            }

                            let isGuided = !jsonSchema.isEmpty || responseFormatJson

                            // Prepare parameters (shared across unconstrained and guided paths)
                            let effectiveRepeatLastN = max(1, repeatLastN)
                            var params = GenerateParameters(
                                maxTokens: maxTokens,
                                temperature: temperature,
                                topP: topP,
                                repetitionPenalty: (repPenalty != nil && repPenalty! != 1.0)
                                    ? repPenalty : nil,
                                repetitionContextSize: effectiveRepeatLastN,
                                presencePenalty: (presPenalty != nil && presPenalty! != 0.0)
                                    ? presPenalty : nil,
                                presenceContextSize: effectiveRepeatLastN,
                                frequencyPenalty: (freqPenalty != nil && freqPenalty! != 0.0)
                                    ? freqPenalty : nil,
                                frequencyContextSize: effectiveRepeatLastN,
                                seed: seedVal
                            )
                            params.topK = topK
                            params.minP = minP

                            // Pre-validate and compile structured-output constraint BEFORE prefill
                            if isGuided {
                                let gCache: GuidedGenerationCache
                                if let existing = guidedCacheBox.value {
                                    gCache = existing
                                } else {
                                    let grammarVocab = TokenizerVocabExtractor.extractForGrammar(
                                        from: context.tokenizer)
                                    let eosId = Int32(
                                        context.tokenizer.eosTokenId
                                            ?? context.configuration.eosTokenIds.first ?? 0)
                                    let grammarTok: GrammarTokenizer
                                    do {
                                        grammarTok = try GrammarTokenizer(
                                            vocab: grammarVocab.vocab,
                                            vocabType: grammarVocab.vocabType,
                                            eosTokenId: eosId
                                        )
                                    } catch {
                                        throw WorkerGenerationError.invalidSchema(
                                            "Failed to initialize grammar tokenizer: \(error)")
                                    }
                                    let closingBias = ClosingTokenBias.compute(
                                        tokenizer: context.tokenizer,
                                        eosTokenId: context.tokenizer.eosTokenId
                                    )
                                    let (whitespaceBias, whitespaceTokenIDs) =
                                        WhitespaceTokenBias.compute(tokenizer: context.tokenizer)
                                    gCache = GuidedGenerationCache(
                                        grammarTokenizer: grammarTok,
                                        closingBias: closingBias,
                                        whitespaceBias: whitespaceBias,
                                        whitespaceTokenIDs: whitespaceTokenIDs
                                    )
                                    guidedCacheBox.value = gCache
                                }

                                let effectiveSchema = !jsonSchema.isEmpty
                                    ? jsonSchema : "{\"type\":\"object\"}"
                                let constraint: GrammarConstraint
                                do {
                                    constraint = try GrammarConstraint(
                                        tokenizer: gCache.grammarTokenizer,
                                        jsonSchema: effectiveSchema,
                                        fastForward: true,
                                        hostTokenizer: context.tokenizer
                                    )
                                } catch {
                                    throw WorkerGenerationError.invalidSchema(
                                        "Invalid JSON schema for guided generation: \(error)")
                                }

                                // Drop any retained unconstrained KV cache on guided mode
                                if prevPrefix != nil {
                                    MLX.Memory.clearCache()
                                }

                                let executionStream = StreamOrDevice.default.stream
                                let maxStopLen = stopSeqs.map { $0.count }.max() ?? 0
                                var pending = ""
                                var matchedStop = ""
                                var accumulatedEmittedText = ""
                                var cancelled = false
                                var firstEmitTime: TimeInterval? = nil
                                let prefillEndBox = UncheckedSendableBox<TimeInterval?>(nil)
                                let loopStart = Date.timeIntervalSinceReferenceDate

                                let prefillParams = PrefillParameters(
                                    stepSize: PrefillParameters.defaultStepSize,
                                    progress: { processed, total in
                                        if processed >= total && prefillEndBox.value == nil {
                                            prefillEndBox.value = Date.timeIntervalSinceReferenceDate
                                        }
                                    }
                                )

                                func sendTextChunk(_ s: String) {
                                    guard !s.isEmpty else { return }
                                    accumulatedEmittedText += s
                                    channel.sendFrame([
                                        "op": "token",
                                        "request_id": reqId,
                                        "text": s
                                    ])
                                }

                                func handlePiece(_ piece: String) -> Bool {
                                    if Task.isCancelled || state.isCancelled(reqId) {
                                        cancelled = true
                                        return false
                                    }
                                    if firstEmitTime == nil {
                                        firstEmitTime = Date.timeIntervalSinceReferenceDate
                                    }
                                    pending += piece
                                    var earliestIdx: String.Index? = nil
                                    for stop in stopSeqs where !stop.isEmpty {
                                        if let range = pending.range(of: stop) {
                                            if earliestIdx == nil || range.lowerBound < earliestIdx! {
                                                earliestIdx = range.lowerBound
                                                matchedStop = stop
                                            }
                                        }
                                    }
                                    if let idx = earliestIdx {
                                        let safe = String(pending[..<idx])
                                        sendTextChunk(safe)
                                        pending = ""
                                        return false
                                    }
                                    let holdback = max(0, maxStopLen - 1)
                                    if pending.count > holdback {
                                        let cutIdx = pending.index(
                                            pending.endIndex, offsetBy: -holdback)
                                        let safe = String(pending[..<cutIdx])
                                        pending = String(pending[cutIdx...])
                                        sendTextChunk(safe)
                                    }
                                    return true
                                }

                                var guidedFinishReason = "stop"
                                var generatedCount = 0
                                var hitGuidedLimit = false

                                let completionReserve = maxTokens > 16 ? min(32, maxTokens / 4) : 0
                                let effectiveClosingBias: MLXArray? = maxTokens > 16 ? gCache.closingBias : nil

                                do {
                                    generatedCount = try GuidedGenerationLoop.run(
                                        input: LMInput(tokens: MLXArray(promptIds)),
                                        context: context,
                                        constraint: constraint,
                                        maxTokens: maxTokens,
                                        vocabSize: gCache.grammarTokenizer.vocabSize,
                                        completionReserve: completionReserve,
                                        hardReserve: 0,
                                        closingBias: effectiveClosingBias,
                                        whitespaceBias: gCache.whitespaceBias,
                                        whitespaceTokenIDs: gCache.whitespaceTokenIDs,
                                        logitProcessor: params.processor(),
                                        logitSampler: params.sampler(),
                                        prefill: prefillParams,
                                        emit: handlePiece
                                    )
                                } catch GuidedGenerationError.incompleteOutput {
                                    hitGuidedLimit = true
                                    guidedFinishReason = "length"
                                } catch GuidedGenerationError.prematureEOS {
                                    if !accumulatedEmittedText.isEmpty || !pending.isEmpty {
                                        hitGuidedLimit = true
                                        guidedFinishReason = "length"
                                    } else {
                                        throw GuidedGenerationError.prematureEOS
                                    }
                                } catch is CancellationError {
                                    cancelled = true
                                }

                                executionStream.synchronize()

                                if cancelled || Task.isCancelled || state.isCancelled(reqId) {
                                    MLX.Memory.clearCache()
                                    return [
                                        "op": "cancelled",
                                        "request_id": reqId
                                    ]
                                }

                                if !pending.isEmpty && matchedStop.isEmpty {
                                    sendTextChunk(pending)
                                    pending = ""
                                }

                                if !matchedStop.isEmpty {
                                    guidedFinishReason = "stop"
                                } else if !hitGuidedLimit && generatedCount >= maxTokens {
                                    guidedFinishReason = "length"
                                }

                                let endTime = Date.timeIntervalSinceReferenceDate
                                let prefillDoneTime = firstEmitTime ?? prefillEndBox.value ?? endTime
                                let promptSec = max(0.0, prefillDoneTime - loopStart)
                                let genSec = max(0.0, endTime - prefillDoneTime)

                                let completionTokenIds = accumulatedEmittedText.isEmpty
                                    ? []
                                    : context.tokenizer.encode(
                                        text: accumulatedEmittedText, addSpecialTokens: false)
                                let genToks = max(generatedCount, completionTokenIds.count)
                                let promptToks = promptIds.count
                                let ppTps = (promptSec > 0 && promptToks > 0)
                                    ? (Double(promptToks) / promptSec) : 0.0
                                let tgTps = (genSec > 0 && genToks > 0)
                                    ? (Double(genToks) / genSec) : 0.0

                                MLX.Memory.clearCache()

                                return [
                                    "op": "done",
                                    "request_id": reqId,
                                    "finish_reason": guidedFinishReason,
                                    "stop_sequence": matchedStop,
                                    "prompt_tokens": promptToks,
                                    "completion_tokens": genToks,
                                    "cached_tokens": 0,
                                    "prefix_cache_reused": false,
                                    "full_prefill_reason": "guided_generation_cold_prefill",
                                    "prompt_token_ids": promptIds,
                                    "completion_token_ids": completionTokenIds,
                                    "kv_cache_bytes": UInt64(0),
                                    "prompt_eval_ms": promptSec * 1000.0,
                                    "generation_ms": genSec * 1000.0,
                                    "prompt_tok_per_sec": ppTps,
                                    "gen_tok_per_sec": tgTps,
                                    "active_memory_bytes": UInt64(MLX.Memory.activeMemory)
                                ]
                            }

                            // --- Unconstrained Generation with Persistent KV Prefix Cache ---
                            var commonPrefix = 0
                            var fullPrefillReason = ""
                            var reusedCache: [any KVCache]? = nil
                            var reusedLmState: LMOutput.State? = nil

                            if prefixCachePolicy != "session" {
                                fullPrefillReason = "prefix_cache_disabled"
                            } else if cacheKey.isEmpty {
                                fullPrefillReason = "no_session_boundary"
                            } else if let prev = prevPrefix {
                                if !boundaryId.isEmpty && !prev.boundaryId.isEmpty
                                    && prev.boundaryId != boundaryId {
                                    fullPrefillReason = "security_boundary_changed"
                                } else if prev.cacheKey != cacheKey {
                                    fullPrefillReason = "cache_key_mismatch"
                                } else {
                                    var lcp = longestCommonPrefix(prev.committedTokens, promptIds)
                                    if lcp >= promptIds.count {
                                        lcp = promptIds.count - 1
                                    }
                                    if lcp <= 0 {
                                        fullPrefillReason = "no_common_token_prefix"
                                    } else {
                                        let trimCount = prev.committedTokens.count - lcp
                                        let layersAligned = !prev.kvCache.isEmpty && prev.kvCache.allSatisfy {
                                            $0.evictedTokenCount == 0
                                                && $0.offset == prev.committedTokens.count
                                        }
                                        let canReuseState = (prev.lmState == nil)
                                        let canTrim = (trimCount == 0) || prev.kvCache.allSatisfy {
                                            $0.isTrimmable && $0.maxTrimCount >= trimCount
                                        }
                                        if canReuseState && layersAligned && trimCount >= 0 && canTrim {
                                            var trimOk = true
                                            if trimCount > 0 {
                                                for layer in prev.kvCache {
                                                    let trimmed = layer.trim(trimCount)
                                                    if trimmed != trimCount || layer.offset != lcp {
                                                        trimOk = false
                                                        break
                                                    }
                                                }
                                            }
                                            if trimOk {
                                                commonPrefix = lcp
                                                reusedCache = prev.kvCache
                                                reusedLmState = prev.lmState
                                            } else {
                                                fullPrefillReason = "kv_partial_eviction_unsupported"
                                            }
                                        } else {
                                            fullPrefillReason = "kv_partial_eviction_unsupported"
                                        }
                                    }
                                }
                            } else {
                                fullPrefillReason = "cold_kv_cache"
                            }

                            if commonPrefix == 0 && prevPrefix != nil {
                                MLX.Memory.clearCache()
                            }

                            // Build prefill-aware penalty processor so suffix-only prefill sees full prompt history
                            var paramsWithoutPenalties = params
                            paramsWithoutPenalties.repetitionPenalty = nil
                            paramsWithoutPenalties.presencePenalty = nil
                            paramsWithoutPenalties.frequencyPenalty = nil

                            var components = GenerationComponents()
                            if params.processor() != nil {
                                let fullPromptCopy = promptIds
                                let paramsCopy = params
                                components = components.appendingLogitProcessor {
                                    PrefillAwarePenaltyProcessor(
                                        fullPromptTokens: MLXArray(fullPromptCopy),
                                        inner: paramsCopy.processor()!
                                    )
                                }
                            }

                            let kvCache = try reusedCache
                                ?? context.model.newCache(parameters: paramsWithoutPenalties)
                            let suffixTokens = commonPrefix > 0
                                ? Array(promptIds[commonPrefix...]) : promptIds
                            let suffixInput = LMInput(tokens: MLXArray(suffixTokens))

                            var iterator = try TokenIterator(
                                input: suffixInput,
                                model: context.model,
                                cache: kvCache,
                                state: reusedLmState,
                                parameters: paramsWithoutPenalties,
                                components: components
                            )

                            let reasoningPrimedInside = context.configuration.reasoningConfig.map {
                                ReasoningEventEmitter.promptEndsInsideReasoning(
                                    promptTokens: promptIds,
                                    config: $0,
                                    tokenizer: context.tokenizer)
                            } ?? false

                            var handler = TextToolTokenLoopHandler(
                                tokenizer: context.tokenizer,
                                stopStrings: context.configuration.effectiveStopStrings,
                                format: context.configuration.toolCallFormat ?? .json,
                                tools: nil,
                                toolCallPolicy: paramsWithoutPenalties.toolCallPolicy,
                                reasoning: context.configuration.reasoningConfig.map {
                                    (config: $0, primedInside: reasoningPrimedInside)
                                }
                            )

                            var stopTokenIds = buildStopTokenIds(
                                modelConfiguration: context.configuration,
                                tokenizer: context.tokenizer
                            )
                            stopTokenIds.formUnion(handler.additionalStopTokenIDs)

                            let executionStream = StreamOrDevice.default.stream
                            let maxStopLen = stopSeqs.map { $0.count }.max() ?? 0
                            var pending = ""
                            var matchedStop = ""
                            var finishReason = "stop"
                            var cancelled = false
                            var stoppedByHandler = false
                            var inReasoningBlock = false

                            var totalProducedTextCount = 0
                            var totalEmittedTextCount = 0
                            var currentTokenProducedNonChunk = false

                            struct CandidateToken {
                                let token: Int
                                let startOffset: Int
                                let nonChunk: Bool
                            }
                            var candidateTokens: [CandidateToken] = []
                            var emittedTokenIds: [Int] = []
                            let trackStopOffsets = !stopSeqs.isEmpty

                            func sendDeltaText(_ text: String) {
                                guard !text.isEmpty else { return }
                                channel.sendFrame([
                                    "op": "token",
                                    "request_id": reqId,
                                    "text": text
                                ])
                            }

                            func closeReasoningIfNeeded() {
                                if inReasoningBlock {
                                    sendDeltaText("</think>")
                                    inReasoningBlock = false
                                }
                            }

                            let emitGeneration: (sending Generation) -> Bool = { event in
                                switch event {
                                case .chunk(let piece):
                                    closeReasoningIfNeeded()
                                    if piece.isEmpty { return true }
                                    totalProducedTextCount += piece.count
                                    if !trackStopOffsets {
                                        sendDeltaText(piece)
                                        totalEmittedTextCount += piece.count
                                        return true
                                    }
                                    pending += piece
                                    var earliestIdx: String.Index? = nil
                                    for stop in stopSeqs where !stop.isEmpty {
                                        if let range = pending.range(of: stop) {
                                            if earliestIdx == nil || range.lowerBound < earliestIdx! {
                                                earliestIdx = range.lowerBound
                                                matchedStop = stop
                                            }
                                        }
                                    }
                                    if let idx = earliestIdx {
                                        let safe = String(pending[..<idx])
                                        sendDeltaText(safe)
                                        totalEmittedTextCount += safe.count
                                        pending = ""
                                        return false
                                    }
                                    let holdback = max(0, maxStopLen - 1)
                                    if pending.count > holdback {
                                        let cutIdx = pending.index(
                                            pending.endIndex, offsetBy: -holdback)
                                        let safe = String(pending[..<cutIdx])
                                        pending = String(pending[cutIdx...])
                                        sendDeltaText(safe)
                                        totalEmittedTextCount += safe.count
                                    }
                                    return true

                                case .reasoning(let thought):
                                    if !thought.isEmpty {
                                        currentTokenProducedNonChunk = true
                                        if !inReasoningBlock {
                                            sendDeltaText("<think>")
                                            inReasoningBlock = true
                                        }
                                        sendDeltaText(thought)
                                    }
                                    return true

                                case .toolCall(let call):
                                    closeReasoningIfNeeded()
                                    if let data = try? JSONEncoder().encode(call.function),
                                       let jsonStr = String(data: data, encoding: .utf8) {
                                        currentTokenProducedNonChunk = true
                                        sendDeltaText("<tool_call>\n" + jsonStr + "\n</tool_call>")
                                    }
                                    return true

                                case .rejectedToolCall, .info, .steering:
                                    return true
                                }
                            }

                            var loopStart = Date.timeIntervalSinceReferenceDate
                            var promptTime: TimeInterval = 0
                            var gotFirstToken = false
                            var generatedNonStopCount = 0

                            tokenLoop: while !Task.isCancelled && !state.isCancelled(reqId) {
                                guard let token = autoreleasepool(invoking: { iterator.next() }) else {
                                    break
                                }

                                if !gotFirstToken {
                                    let now = Date.timeIntervalSinceReferenceDate
                                    promptTime = now - loopStart
                                    loopStart = now
                                    gotFirstToken = true
                                }

                                if token == context.tokenizer.unknownTokenId
                                    || stopTokenIds.contains(token)
                                {
                                    iterator.discardGeneratedToken()
                                    if handler.receivesStopTokens && stopTokenIds.contains(token) {
                                        _ = handler.onStopToken(
                                            token, logProbabilities: nil, emit: emitGeneration)
                                    }
                                    finishReason = "stop"
                                    break tokenLoop
                                }

                                generatedNonStopCount += 1
                                let prevTextLen = totalProducedTextCount
                                currentTokenProducedNonChunk = false

                                let disposition = handler.onToken(
                                    token, logProbabilities: nil, emit: emitGeneration)

                                if !matchedStop.isEmpty {
                                    if trackStopOffsets {
                                        candidateTokens.append(
                                            CandidateToken(
                                                token: token,
                                                startOffset: prevTextLen,
                                                nonChunk: currentTokenProducedNonChunk))
                                    }
                                    finishReason = "stop"
                                    break tokenLoop
                                }

                                switch disposition {
                                case .more:
                                    if trackStopOffsets {
                                        candidateTokens.append(
                                            CandidateToken(
                                                token: token,
                                                startOffset: prevTextLen,
                                                nonChunk: currentTokenProducedNonChunk))
                                    } else {
                                        emittedTokenIds.append(token)
                                    }
                                case .stop:
                                    stoppedByHandler = true
                                    finishReason = "stop"
                                    break tokenLoop
                                case .cancelled:
                                    cancelled = true
                                    finishReason = "cancelled"
                                    break tokenLoop
                                }
                            }

                            if Task.isCancelled || state.isCancelled(reqId) {
                                cancelled = true
                                finishReason = "cancelled"
                            } else if matchedStop.isEmpty && !stoppedByHandler {
                                if let limit = iterator.maxTokens, iterator.tokenCount >= limit {
                                    finishReason = "length"
                                } else if generatedNonStopCount >= maxTokens {
                                    finishReason = "length"
                                }
                            }

                            if !cancelled && matchedStop.isEmpty && !stoppedByHandler {
                                _ = handler.onGenerationEnd(emit: emitGeneration)
                            }
                            if !cancelled && matchedStop.isEmpty && !pending.isEmpty {
                                sendDeltaText(pending)
                                totalEmittedTextCount += pending.count
                                pending = ""
                            }
                            if !cancelled {
                                closeReasoningIfNeeded()
                            }

                            if trackStopOffsets {
                                emittedTokenIds = candidateTokens.compactMap { entry in
                                    (entry.nonChunk || entry.startOffset < totalEmittedTextCount)
                                        ? entry.token : nil
                                }
                            }

                            let now = Date.timeIntervalSinceReferenceDate
                            let generateTime = gotFirstToken ? max(0.0, now - loopStart) : 0.0
                            let totalPromptEvalTime = iterator.promptPrefillTime + promptTime

                            // Settle MLX execution stream before inspecting/trimming/persisting KV cache
                            executionStream.synchronize()

                            if cancelled {
                                MLX.Memory.clearCache()
                                return [
                                    "op": "cancelled",
                                    "request_id": reqId
                                ]
                            }

                            // Reconcile KV cache offsets with promptIds + emittedTokenIds (trimming evaluated EOS/stop tokens)
                            var retainedCacheForStats = false
                            let targetCommittedCount = promptIds.count + emittedTokenIds.count
                            if prefixCachePolicy == "session", !cacheKey.isEmpty, !kvCache.isEmpty {
                                let actualOffset = kvCache[0].offset
                                let allAligned = kvCache.allSatisfy {
                                    $0.offset == actualOffset && $0.evictedTokenCount == 0
                                }
                                if allAligned {
                                    if actualOffset == targetCommittedCount {
                                        resultNextPrefix.value = CachedPrefixState(
                                            cacheKey: cacheKey,
                                            boundaryId: boundaryId,
                                            kvCache: kvCache,
                                            lmState: iterator.state,
                                            committedTokens: promptIds + emittedTokenIds
                                        )
                                        retainedCacheForStats = true
                                    } else if actualOffset > targetCommittedCount {
                                        let extra = actualOffset - targetCommittedCount
                                        let canTrimExtra = kvCache.allSatisfy {
                                            $0.isTrimmable && $0.maxTrimCount >= extra
                                        }
                                        if canTrimExtra {
                                            var trimOk = true
                                            for layer in kvCache {
                                                let trimmed = layer.trim(extra)
                                                if trimmed != extra || layer.offset != targetCommittedCount {
                                                    trimOk = false
                                                    break
                                                }
                                            }
                                            if trimOk {
                                                resultNextPrefix.value = CachedPrefixState(
                                                    cacheKey: cacheKey,
                                                    boundaryId: boundaryId,
                                                    kvCache: kvCache,
                                                    lmState: iterator.state,
                                                    committedTokens: promptIds + emittedTokenIds
                                                )
                                                retainedCacheForStats = true
                                            }
                                        }
                                    }
                                }
                            }

                            let kvCacheBytes: UInt64 = retainedCacheForStats
                                ? computeKVCacheBytes(kvCache) : 0
                            if !retainedCacheForStats {
                                MLX.Memory.clearCache()
                            }

                            let promptToks = promptIds.count
                            let suffixPrefillToks = suffixTokens.count
                            let genToks = emittedTokenIds.count
                            let ppTps = (totalPromptEvalTime > 0 && suffixPrefillToks > 0)
                                ? (Double(suffixPrefillToks) / totalPromptEvalTime) : 0.0
                            let tgTps = (generateTime > 0 && genToks > 0)
                                ? (Double(genToks) / generateTime) : 0.0

                            return [
                                "op": "done",
                                "request_id": reqId,
                                "finish_reason": finishReason,
                                "stop_sequence": matchedStop,
                                "prompt_tokens": promptToks,
                                "completion_tokens": genToks,
                                "cached_tokens": commonPrefix,
                                "prefix_cache_reused": commonPrefix > 0,
                                "full_prefill_reason": commonPrefix > 0 ? "" : fullPrefillReason,
                                "prompt_token_ids": promptIds,
                                "completion_token_ids": emittedTokenIds,
                                "kv_cache_bytes": kvCacheBytes,
                                "prompt_eval_ms": totalPromptEvalTime * 1000.0,
                                "generation_ms": generateTime * 1000.0,
                                "prompt_tok_per_sec": ppTps,
                                "gen_tok_per_sec": tgTps,
                                "active_memory_bytes": UInt64(MLX.Memory.activeMemory)
                            ]
                        }
                        return (frame, resultNextPrefix, guidedCacheBox)
                    } catch let err as WorkerGenerationError {
                        resultNextPrefix.value = nil
                        MLX.Memory.clearCache()
                        switch err {
                        case .invalidSchema(let msg):
                            return (
                                makeErrorFrame(
                                    reqId: reqId,
                                    message: msg,
                                    errorCode: "invalid_schema"),
                                resultNextPrefix,
                                guidedCacheBox
                            )
                        case .invalidArgument(let msg):
                            return (
                                makeErrorFrame(
                                    reqId: reqId,
                                    message: msg,
                                    errorCode: "invalid_argument"),
                                resultNextPrefix,
                                guidedCacheBox
                            )
                        case .contextOverflow(let msg):
                            return (
                                makeErrorFrame(
                                    reqId: reqId,
                                    message: msg,
                                    errorCode: "context_overflow"),
                                resultNextPrefix,
                                guidedCacheBox
                            )
                        }
                    } catch {
                        resultNextPrefix.value = nil
                        MLX.Memory.clearCache()
                        return (
                            makeErrorFrame(
                                reqId: reqId,
                                message: "MLX generation failed",
                                detail: String(describing: error)),
                            resultNextPrefix,
                            guidedCacheBox
                        )
                    }
                }

                state.registerTask(task, for: reqId)
                let outcome = await task.value
                state.unregisterTask(reqId)
                state.cachedPrefix = outcome.nextPrefix.value
                if let gCache = outcome.guidedCache.value {
                    state.guidedCache = gCache
                }
                channel.sendFrame(outcome.frame)

            default:
                sendError(channel, reqId: reqId, message: "Unknown IPC op '\(op)'")
            }
        }
    }
}
