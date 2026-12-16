import Foundation
import MLX
import MLXLLM
import MLXLMCommon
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
private let kWorkerVersion = "0.2.0-mlx-swift-lm-3.33.0"
private let kMaxFrameBytes = 16 * 1024 * 1024

private func logStderr(_ msg: String) {
    let line = "[llminfer-mlx-worker] \(msg)\n"
    if let data = line.data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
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
    private let cancelLock = NSLock()
    private var cancelledRequestIds: Set<UInt64> = []

    func markCancelled(_ reqId: UInt64) {
        cancelLock.lock()
        cancelledRequestIds.insert(reqId)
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

private func sendError(_ ch: FrameChannel, reqId: UInt64, message: String, detail: String = "") {
    ch.sendFrame([
        "op": "error",
        "request_id": reqId,
        "message": message,
        "detail": detail
    ])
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
                        "local_only": true
                    ]
                ])

            case "shutdown":
                state.container = nil
                state.loadedPath = nil
                MLX.Memory.clearCache()
                channel.sendFrame(["op": "shutdown_ack", "request_id": reqId])
                return

            case "unload_model":
                state.container = nil
                state.loadedPath = nil
                MLX.Memory.clearCache()
                channel.sendFrame(["op": "unload_ack", "request_id": reqId])

            case "load_model":
                guard let path = req["path"] as? String, !path.isEmpty else {
                    sendError(channel, reqId: reqId, message: "Missing model path")
                    continue
                }
                do {
                    state.container = nil
                    MLX.Memory.clearCache()
                    let dirUrl = URL(fileURLWithPath: path, isDirectory: true)
                    let container = try await LLMModelFactory.shared.loadContainer(
                        from: dirUrl,
                        using: LocalTokenizerLoader()
                    )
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
                var msgs: [[String: any Sendable]] = []
                for m in rawMsgs {
                    var clean: [String: any Sendable] = [:]
                    if let r = m["role"] as? String { clean["role"] = r }
                    if let c = m["content"] as? String { clean["content"] = c }
                    msgs.append(clean)
                }
                do {
                    let prompt = try await container.perform { context in
                        let extra: [String: any Sendable] = ["add_generation_prompt": addGenPrompt]
                        let ids = try context.tokenizer.applyChatTemplate(
                            messages: msgs, tools: nil, additionalContext: extra)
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
                              detail: String(describing: error))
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
                let stopSeqs = (req["stop_sequences"] as? [String]) ?? []
                let contextLimit = (req["context_limit"] as? NSNumber)?.intValue ?? 0
                let seedVal = (req["seed"] as? NSNumber)?.uint64Value

                state.clearCancelled(reqId)

                do {
                    let resultDict: [String: Any] = try await container.perform { context in
                        let promptIds = context.tokenizer.encode(text: prompt, addSpecialTokens: false)
                        if promptIds.isEmpty {
                            throw NSError(domain: "llminfer.mlx", code: 1,
                                          userInfo: [NSLocalizedDescriptionKey: "Prompt tokenized to zero tokens"])
                        }
                        if contextLimit > 0 && promptIds.count >= contextLimit {
                            throw NSError(domain: "llminfer.mlx", code: 2,
                                          userInfo: [NSLocalizedDescriptionKey:
                                                     "Prompt (\(promptIds.count) tokens) exceeds configured context limit (\(contextLimit))"])
                        }

                        var params = GenerateParameters(
                            maxTokens: maxTokens,
                            temperature: temperature,
                            topP: topP,
                            repetitionPenalty: (repPenalty != nil && repPenalty! != 1.0) ? repPenalty : nil
                        )
                        params.topK = topK
                        params.minP = minP
                        params.seed = seedVal

                        let lmInput = LMInput(tokens: MLXArray(promptIds))
                        let stream = try generate(input: lmInput, parameters: params, context: context)

                        let maxStopLen = stopSeqs.map { $0.count }.max() ?? 0
                        var pending = ""
                        var matchedStop = ""
                        var finishReason = "stop"
                        var cancelled = false
                        var completionInfo: GenerateCompletionInfo?
                        var emittedTokens = 0

                        for await event in stream {
                            if state.isCancelled(reqId) {
                                cancelled = true
                                finishReason = "cancelled"
                                break
                            }
                            switch event {
                            case .chunk(let piece):
                                pending += piece
                                // Check stop sequences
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
                                    if !safe.isEmpty {
                                        channel.sendFrame([
                                            "op": "token",
                                            "request_id": reqId,
                                            "text": safe
                                        ])
                                    }
                                    pending = ""
                                    finishReason = "stop"
                                    break
                                }
                                let holdback = max(0, maxStopLen - 1)
                                if pending.count > holdback {
                                    let cutIdx = pending.index(pending.endIndex, offsetBy: -holdback)
                                    let safe = String(pending[..<cutIdx])
                                    pending = String(pending[cutIdx...])
                                    if !safe.isEmpty {
                                        channel.sendFrame([
                                            "op": "token",
                                            "request_id": reqId,
                                            "text": safe
                                        ])
                                    }
                                }
                                emittedTokens += 1

                            case .reasoning(let thought):
                                if !thought.isEmpty {
                                    channel.sendFrame([
                                        "op": "token",
                                        "request_id": reqId,
                                        "text": "<think>" + thought + "</think>"
                                    ])
                                }

                            case .info(let info):
                                completionInfo = info

                            case .toolCall(let call):
                                if let data = try? JSONEncoder().encode(call.function),
                                   let jsonStr = String(data: data, encoding: .utf8) {
                                    channel.sendFrame([
                                        "op": "token",
                                        "request_id": reqId,
                                        "text": "<tool_call>\n" + jsonStr + "\n</tool_call>"
                                    ])
                                }

                            case .rejectedToolCall, .steering:
                                break
                            }

                            if !matchedStop.isEmpty {
                                break
                            }
                        }

                        if !pending.isEmpty && !cancelled {
                            channel.sendFrame([
                                "op": "token",
                                "request_id": reqId,
                                "text": pending
                            ])
                        }

                        if cancelled {
                            return [
                                "op": "cancelled",
                                "request_id": reqId
                            ]
                        }

                        let promptToks = completionInfo?.totalPromptTokenCount ?? promptIds.count
                        let genToks = completionInfo?.generationTokenCount ?? emittedTokens
                        let promptSec = completionInfo?.promptTime ?? 0.0
                        let genSec = completionInfo?.generateTime ?? 0.0
                        if matchedStop.isEmpty, let info = completionInfo {
                            if info.stopReason == .length {
                                finishReason = "length"
                            }
                        }
                        let ppTps = (promptSec > 0 && promptToks > 0) ? (Double(promptToks) / promptSec) : 0.0
                        let tgTps = (genSec > 0 && genToks > 0) ? (Double(genToks) / genSec) : 0.0

                        return [
                            "op": "done",
                            "request_id": reqId,
                            "finish_reason": finishReason,
                            "stop_sequence": matchedStop,
                            "prompt_tokens": promptToks,
                            "completion_tokens": genToks,
                            "prompt_eval_ms": promptSec * 1000.0,
                            "generation_ms": genSec * 1000.0,
                            "prompt_tok_per_sec": ppTps,
                            "gen_tok_per_sec": tgTps,
                            "active_memory_bytes": UInt64(MLX.Memory.activeMemory)
                        ]
                    }
                    channel.sendFrame(resultDict)
                } catch {
                    sendError(channel, reqId: reqId,
                              message: "MLX generation failed",
                              detail: String(describing: error))
                }
                state.clearCancelled(reqId)

            default:
                sendError(channel, reqId: reqId, message: "Unknown IPC op '\(op)'")
            }
        }
    }
}
