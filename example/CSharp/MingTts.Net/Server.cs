using System;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace MingTts;

/// <summary>
/// OpenAI-compatible TTS server over <see cref="MingTtsEngine"/>:
///
///   POST /v1/audio/speech
///     {"model":"ming-3.0-tts-tiny","input":"...","voice":"default","response_format":"wav|pcm",
///      "task":"seed|voice_design|ip|dialect|emotion|freeform","style":"...","ip":"...",
///      "dialect":"...","emotion":"...","instruction":"...","seed":1234,"cfg_scale":2.0,"flow_steps":10}
///
/// Runs up to <c>--workers</c> concurrent requests on independent Vulkan compute streams
/// sharing a single copy of the GPU weights. Pre-encodes registered reference voices at startup.
/// </summary>
internal static class Server
{
    private sealed class VoiceEntry
    {
        public required string Wav;
        public string? RefText;
        public MingReferenceVoice? Encoded;
    }

    public static int Run(string gguf, string? modelDir, string? defaultWav, string? defaultRefText,
                          IEnumerable<string> voiceSpecs, int port, int workers = 0, int maxCtx = 1024,
                          int maxBatch = 8, bool useContinuousBatch = true)
    {
        var voices = new Dictionary<string, VoiceEntry>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrWhiteSpace(defaultWav))
            voices["default"] = new VoiceEntry { Wav = defaultWav, RefText = defaultRefText };

        foreach (var spec in voiceSpecs)
        {
            int eq = spec.IndexOf('=');
            if (eq <= 0 || eq == spec.Length - 1)
            {
                Console.Error.WriteLine($"serve: --voice expects name=<wav>[,<transcript>], got '{spec}'");
                return 2;
            }
            var rest = spec[(eq + 1)..];
            int comma = rest.IndexOf(',');
            voices[spec[..eq]] = new VoiceEntry
            {
                Wav = comma < 0 ? rest : rest[..comma],
                RefText = comma < 0 ? null : rest[(comma + 1)..],
            };
        }

        using var root = new MingTtsEngine(gguf, modelDir, maxCtx: maxCtx, loadEncoder: voices.Count > 0);
        int qCount = Math.Max(1, root.QueueCount);
        foreach (var (name, v) in voices)
        {
            var swv = Stopwatch.StartNew();
            v.Encoded = root.EncodeReferenceVoice(v.Wav, v.RefText, includePromptLatent: !string.IsNullOrWhiteSpace(v.RefText));
            Console.WriteLine($"voice '{name}': prompt_latents={v.Encoded.PromptLatentSteps} ({swv.Elapsed.TotalMilliseconds:F0} ms)  {v.Wav}");
        }

        MingBatchScheduler? scheduler = null;
        BlockingCollection<MingTtsEngine>? pool = null;
        var forks = new List<MingTtsEngine>();

        if (useContinuousBatch && maxBatch > 1)
        {
            scheduler = root.CreateBatchScheduler(maxBatch: maxBatch);
            Console.WriteLine($"backend: {root.BackendName}  (mode=continuous-batch, max_batch={maxBatch}, main_q={scheduler.MainQueueIndex}, aux_q={scheduler.AuxQueueIndex}, load={root.LoadSeconds:F2} s)");
        }
        else
        {
            int nWorkers = workers > 0 ? workers : Math.Min(4, qCount);
            Console.WriteLine($"backend: {root.BackendName}  (mode=streams, queues={qCount}, workers={nWorkers}, load={root.LoadSeconds:F2} s)");
            pool = new BlockingCollection<MingTtsEngine>(nWorkers);
            pool.Add(root);
            for (int i = 1; i < nWorkers; i++)
            {
                var f = root.Fork();
                forks.Add(f);
                pool.Add(f);
            }
            Console.WriteLine($"worker queues: [{string.Join(", ", new[] { root.QueueIndex }.Concat(forks.Select(f => f.QueueIndex)))}]");
        }

        var listener = new HttpListener();
        string prefix = $"http://127.0.0.1:{port}/";
        listener.Prefixes.Add(prefix);
        try { listener.Start(); }
        catch (HttpListenerException e)
        {
            Console.Error.WriteLine($"serve: cannot listen on {prefix}: {e.Message}");
            scheduler?.Dispose();
            pool?.Dispose();
            foreach (var f in forks) f.Dispose();
            return 1;
        }
        Console.WriteLine($"listening on {prefix}  (POST /v1/audio/speech, sr={root.SampleRate} Hz)");

        try
        {
            while (true)
            {
                HttpListenerContext ctx;
                try { ctx = listener.GetContext(); }
                catch (HttpListenerException) { break; }

                _ = Task.Run(async () =>
                {
                    try { await HandleAsync(scheduler, pool, voices, root.SampleRate, ctx); }
                    catch (Exception e)
                    {
                        Console.Error.WriteLine($"serve: request failed: {e.Message}");
                        try { ctx.Response.StatusCode = 500; ctx.Response.Close(); } catch { }
                    }
                });
            }
        }
        finally
        {
            scheduler?.Dispose();
            pool?.Dispose();
            foreach (var f in forks) f.Dispose();
        }
        return 0;
    }

    private static async Task HandleAsync(MingBatchScheduler? scheduler, BlockingCollection<MingTtsEngine>? pool,
                                          Dictionary<string, VoiceEntry> voices, int sampleRate, HttpListenerContext ctx)
    {
        var req = ctx.Request;
        var res = ctx.Response;
        if (!string.Equals(req.HttpMethod, "POST", StringComparison.OrdinalIgnoreCase) ||
            !req.Url!.AbsolutePath.TrimEnd('/').Equals("/v1/audio/speech", StringComparison.OrdinalIgnoreCase))
        {
            res.StatusCode = 404;
            Json(res, """{"error":{"message":"POST /v1/audio/speech only"}}""");
            return;
        }

        string body;
        using (var r = new StreamReader(req.InputStream, Encoding.UTF8))
            body = r.ReadToEnd();

        string? input, voiceName, format, task, style, ip, dialect, emotion, instruction, targetLang;
        int seed = 1234, flowSteps = 10;
        float cfgScale = 2.0f, temperature = 0.0f, sigma = 0.25f;
        try
        {
            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;
            input = Str(root, "input");
            voiceName = Str(root, "voice");
            format = Str(root, "response_format") ?? "wav";
            task = Str(root, "task");
            style = Str(root, "style");
            ip = Str(root, "ip");
            dialect = Str(root, "dialect");
            emotion = Str(root, "emotion");
            instruction = Str(root, "instruction");
            targetLang = Str(root, "target_language");
            if (TryInt(root, "seed", out int sv)) seed = sv;
            if (TryInt(root, "flow_steps", out int fs)) flowSteps = fs;
            if (TryFloat(root, "cfg_scale", out float cs)) cfgScale = cs;
            if (TryFloat(root, "temperature", out float tp)) temperature = tp;
            if (TryFloat(root, "sigma", out float sg)) sigma = sg;
        }
        catch (JsonException e)
        {
            Bad(res, $"invalid JSON: {e.Message}");
            return;
        }

        if (string.IsNullOrWhiteSpace(input)) { Bad(res, "'input' is required"); return; }
        if (format is not ("wav" or "pcm")) { Bad(res, $"'response_format' must be 'wav' or 'pcm', got '{format}'"); return; }

        // Resolve task & voice
        MingReferenceVoice? cachedVoice = null;
        if (string.IsNullOrWhiteSpace(task))
        {
            if (!string.IsNullOrWhiteSpace(style)) task = "voice_design";
            else if (!string.IsNullOrWhiteSpace(ip)) task = "ip";
            else if (!string.IsNullOrWhiteSpace(dialect)) task = "dialect";
            else if (!string.IsNullOrWhiteSpace(emotion)) task = "emotion";
            else if (!string.IsNullOrWhiteSpace(instruction)) task = "freeform";
            else if (voiceName != null && voices.TryGetValue(voiceName, out var ve))
            {
                task = "seed";
                cachedVoice = ve.Encoded;
            }
            else if (!string.IsNullOrWhiteSpace(voiceName) && voiceName != "default")
            {
                // Treat an unregistered voice name as a built-in IP (e.g. "UK_Charlotte")
                task = "ip";
                ip = voiceName;
            }
            else if (voices.TryGetValue("default", out var defV))
            {
                task = "seed";
                cachedVoice = defV.Encoded;
            }
            else
            {
                task = "ip";
                ip = "UK_Charlotte";
            }
        }
        else if (voiceName != null && voices.TryGetValue(voiceName, out var ve2))
        {
            cachedVoice = ve2.Encoded;
        }
        else if (voices.TryGetValue("default", out var defV2) && task is "seed" or "zero_shot" or "dialect" or "emotion" or "basic")
        {
            cachedVoice = defV2.Encoded;
        }

        var mingReq = new MingRequest
        {
            Task = task,
            Text = input,
            Style = style,
            Ip = ip,
            Dialect = dialect,
            Emotion = emotion,
            Instruction = instruction,
            TargetLanguage = targetLang,
        };
        var opts = new MingOptions { Seed = seed, CfgScale = cfgScale, FlowSteps = flowSteps, Temperature = temperature, Sigma = sigma };

        if (format == "pcm")
        {
            // Real-time chunked PCM streaming as AR latents arrive (~180-250 ms TTFA)
            res.StatusCode = 200;
            res.ContentType = "audio/pcm";
            res.SendChunked = true;
            var outStream = res.OutputStream;
            var swReq = Stopwatch.StartNew();
            double firstMs = -1;
            bool clientGone = false;
            var pcmBuf = Array.Empty<byte>();
            bool OnChunk(ReadOnlyMemory<float> chunk)
            {
                if (firstMs < 0) firstMs = swReq.Elapsed.TotalMilliseconds;
                var span = chunk.Span;
                int nBytes = span.Length * 2;
                if (pcmBuf.Length < nBytes) pcmBuf = new byte[nBytes];
                for (int i = 0; i < span.Length; i++)
                {
                    short v = (short)Math.Round(Math.Clamp(span[i], -1f, 1f) * 32767f);
                    BinaryPrimitives.WriteInt16LittleEndian(pcmBuf.AsSpan(2 * i), v);
                }
                try { outStream.Write(pcmBuf, 0, nBytes); return true; }
                catch { clientGone = true; return false; }
            }

            MingSynthesisResult result;
            string tag;
            if (scheduler != null)
            {
                tag = $"cb{scheduler.MaxBatch}";
                try { result = await scheduler.GenerateStreamingAsync(mingReq, OnChunk, opts, cachedVoice, streamChunkLatents: 4); }
                catch (ArgumentException e) { if (firstMs < 0) Bad(res, e.Message); return; }
            }
            else
            {
                var worker = pool!.Take();
                try
                {
                    tag = $"q{worker.QueueIndex}";
                    result = worker.GenerateStreaming(mingReq, OnChunk, opts, cachedVoice, streamChunkLatents: 4);
                }
                catch (ArgumentException e) { if (firstMs < 0) Bad(res, e.Message); return; }
                finally { pool.Add(worker); }
            }
            try { res.Close(); } catch { }
            Console.WriteLine($"serve[{tag}]: task={task} stream '{Trim(input)}' -> {result.AudioSeconds:F2} s, first={firstMs:F0} ms, total={result.TimingsMs.Total:F0} ms, RTF={result.Rtf:F3}x"
                              + (clientGone ? " (client gone)" : ""));
            return;
        }

        MingSynthesisResult wavResult;
        string wTag;
        if (scheduler != null)
        {
            wTag = $"cb{scheduler.MaxBatch}";
            try { wavResult = await scheduler.GenerateAsync(mingReq, opts, cachedVoice); }
            catch (ArgumentException e) { Bad(res, e.Message); return; }
        }
        else
        {
            var wWorker = pool!.Take();
            try
            {
                wTag = $"q{wWorker.QueueIndex}";
                wavResult = wWorker.Generate(mingReq, opts, cachedVoice);
            }
            catch (ArgumentException e) { Bad(res, e.Message); return; }
            finally { pool.Add(wWorker); }
        }

        var pcm = FloatToPcm16(wavResult.Waveform);
        var hdr = WavHeader((uint)pcm.Length, sampleRate);
        res.StatusCode = 200;
        res.ContentType = "audio/wav";
        res.ContentLength64 = hdr.Length + pcm.Length;
        res.OutputStream.Write(hdr);
        res.OutputStream.Write(pcm);
        res.Close();
        Console.WriteLine($"serve[{wTag}]: task={task} '{Trim(input)}' -> {wavResult.AudioSeconds:F2} s, {wavResult.TimingsMs.Total:F0} ms, RTF={wavResult.Rtf:F3}x");
    }

    private static byte[] FloatToPcm16(float[] wav)
    {
        var pcm = new byte[wav.Length * 2];
        for (int i = 0; i < wav.Length; i++)
        {
            short v = (short)Math.Round(Math.Clamp(wav[i], -1f, 1f) * 32767f);
            BinaryPrimitives.WriteInt16LittleEndian(pcm.AsSpan(2 * i), v);
        }
        return pcm;
    }

    private static byte[] WavHeader(uint dataBytes, int sampleRate)
    {
        var h = new byte[44];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(h, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(h.AsSpan(4), 36 + dataBytes);
        Encoding.ASCII.GetBytes("WAVEfmt ").CopyTo(h, 8);
        BinaryPrimitives.WriteUInt32LittleEndian(h.AsSpan(16), 16);
        BinaryPrimitives.WriteUInt16LittleEndian(h.AsSpan(20), 1);
        BinaryPrimitives.WriteUInt16LittleEndian(h.AsSpan(22), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(h.AsSpan(24), (uint)sampleRate);
        BinaryPrimitives.WriteUInt32LittleEndian(h.AsSpan(28), (uint)(sampleRate * 2));
        BinaryPrimitives.WriteUInt16LittleEndian(h.AsSpan(32), 2);
        BinaryPrimitives.WriteUInt16LittleEndian(h.AsSpan(34), 16);
        Encoding.ASCII.GetBytes("data").CopyTo(h, 36);
        BinaryPrimitives.WriteUInt32LittleEndian(h.AsSpan(40), dataBytes);
        return h;
    }

    private static string? Str(JsonElement root, string name)
        => root.TryGetProperty(name, out var el) && el.ValueKind == JsonValueKind.String ? el.GetString() : null;

    private static bool TryInt(JsonElement root, string name, out int v)
    {
        v = 0;
        return root.TryGetProperty(name, out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out v);
    }

    private static bool TryFloat(JsonElement root, string name, out float v)
    {
        v = 0;
        if (root.TryGetProperty(name, out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out double d))
        {
            v = (float)d;
            return true;
        }
        return false;
    }

    private static void Bad(HttpListenerResponse res, string message)
    {
        res.StatusCode = 400;
        Json(res, JsonSerializer.Serialize(new { error = new { message } }));
    }

    private static void Json(HttpListenerResponse res, string body)
    {
        var bytes = Encoding.UTF8.GetBytes(body);
        res.ContentType = "application/json";
        res.ContentLength64 = bytes.Length;
        res.OutputStream.Write(bytes);
        res.Close();
    }

    private static string Trim(string s) => s.Length <= 40 ? s : s[..40] + "...";
}
