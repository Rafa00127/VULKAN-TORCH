using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace MingTts;

/// <summary>
/// Ming-3.0-tts-tiny command-line wrapper over <see cref="MingTtsEngine"/>:
///
///   synth   (default) synthesize speech across all 10 tasks -> 44.1 kHz WAV
///   serve             OpenAI-compatible HTTP server (POST /v1/audio/speech) with multi-queue workers
///   bench             multi-worker shared-weights concurrency benchmark
/// </summary>
internal static class Cli
{
    public static int Run(string[] args)
    {
        if (args.Length == 0 || args.Any(a => a is "-h" or "--help" or "help"))
        {
            Console.WriteLine(Help);
            return 0;
        }

        string mode = "synth";
        string? gguf = null, modelDir = null, outPath = null;
        string task = "seed", text = "";
        var promptWavs = new List<string>();
        var promptTexts = new List<string>();
        string? targetLanguage = null, instruction = null, dialect = null, emotion = null, style = null;
        string? speed = null, pitch = null, volume = null, ip = null;
        int seed = 1234, flowSteps = 10, maxCtx = 1024;
        float cfgScale = 2.0f, sigma = 0.25f, temperature = 0.0f;
        int? minSteps = null, maxSteps = null;
        float? stopThreshold = null;
        int port = 8000, workers = 0, repeats = 1, streamChunk = 4, maxBatch = 8;
        bool stream = false, staggered = false;
        string? serveMode = null;
        var voiceSpecs = new List<string>();

        var positional = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--gguf":
                case "--model": gguf = args[++i]; break;
                case "--model-dir": modelDir = args[++i]; break;
                case "--task": task = args[++i]; break;
                case "--text": text = args[++i]; break;
                case "--prompt-wav":
                case "--ref-wav": promptWavs.Add(args[++i]); break;
                case "--prompt-text":
                case "--ref-text": promptTexts.Add(args[++i]); break;
                case "--target-language": targetLanguage = args[++i]; break;
                case "--instruction": instruction = args[++i]; break;
                case "--dialect": dialect = args[++i]; break;
                case "--emotion": emotion = args[++i]; break;
                case "--style": style = args[++i]; break;
                case "--speed": speed = args[++i]; break;
                case "--pitch": pitch = args[++i]; break;
                case "--volume": volume = args[++i]; break;
                case "--ip": ip = args[++i]; break;
                case "--seed": seed = int.Parse(args[++i]); break;
                case "--cfg-scale": cfgScale = float.Parse(args[++i]); break;
                case "--flow-steps": flowSteps = int.Parse(args[++i]); break;
                case "--sigma": sigma = float.Parse(args[++i]); break;
                case "--temperature": temperature = float.Parse(args[++i]); break;
                case "--min-steps": minSteps = int.Parse(args[++i]); break;
                case "--max-steps": maxSteps = int.Parse(args[++i]); break;
                case "--stop-threshold": stopThreshold = float.Parse(args[++i]); break;
                case "--max-ctx": maxCtx = int.Parse(args[++i]); break;
                case "--out": outPath = args[++i]; break;
                case "--port": port = int.Parse(args[++i]); break;
                case "--workers":
                case "--concurrency": workers = int.Parse(args[++i]); break;
                case "--max-batch":
                case "--batch": maxBatch = int.Parse(args[++i]); break;
                case "--mode": serveMode = args[++i].ToLowerInvariant(); break;
                case "--staggered": staggered = true; break;
                case "--repeats": repeats = int.Parse(args[++i]); break;
                case "--stream": stream = true; break;
                case "--stream-chunk": streamChunk = int.Parse(args[++i]); break;
                case "--voice": voiceSpecs.Add(args[++i]); break;
                default: positional.Add(args[i]); break;
            }
        }
        if (positional.Count > 0) mode = positional[0].ToLowerInvariant();

        string root = Program.FindRoot();
        gguf ??= Path.Combine(root, "model", "ming-tiny", "ming-3.0-tts-tiny-q8_0.gguf");
        // modelDir stays null by default: self-contained GGUF embeds config.json, tokenizer.json, and campplus.*

        if (mode is "serve" or "server")
        {
            bool useBatch = serveMode != "streams" && (serveMode == "batch" || workers == 0);
            return Server.Run(gguf, modelDir, promptWavs.FirstOrDefault(), promptTexts.FirstOrDefault(),
                              voiceSpecs, port, workers, maxCtx, maxBatch, useBatch);
        }

        if (mode == "bench")
        {
            if (serveMode == "streams")
                return RunBench(gguf, modelDir, workers > 0 ? workers : 2, repeats, maxCtx, seed, cfgScale, flowSteps);
            return RunBatchBench(gguf, modelDir, workers > 0 ? workers : maxBatch, maxBatch, repeats, maxCtx,
                                 seed, cfgScale, flowSteps, stream, staggered);
        }

        if (string.IsNullOrWhiteSpace(text))
        {
            Console.Error.WriteLine("cli: --text is required");
            return 2;
        }
        outPath ??= Path.Combine(root, ".crush", "tmp", "ming_cs_out.wav");

        using var engine = new MingTtsEngine(gguf, modelDir, maxCtx: maxCtx);
        Console.WriteLine($"backend: {engine.BackendName}  (queues={engine.QueueCount}, load={engine.LoadSeconds:F2} s)");

        var req = new MingRequest
        {
            Task = task,
            Text = text,
            PromptWavs = promptWavs.Count > 0 ? promptWavs.ToArray() : null,
            PromptTexts = promptTexts.Count > 0 ? promptTexts.ToArray() : null,
            TargetLanguage = targetLanguage,
            Instruction = instruction,
            Dialect = dialect,
            Emotion = emotion,
            Style = style,
            Speed = speed,
            Pitch = pitch,
            Volume = volume,
            Ip = ip,
        };
        var opts = new MingOptions
        {
            Seed = seed,
            CfgScale = cfgScale,
            FlowSteps = flowSteps,
            Sigma = sigma,
            Temperature = temperature,
            MinDecodeSteps = minSteps,
            MaxDecodeSteps = maxSteps,
            StopThreshold = stopThreshold,
        };

        MingSynthesisResult res;
        double ttfaMs = -1;
        if (stream)
        {
            var sws = Stopwatch.StartNew();
            int nChunks = 0;
            res = engine.GenerateStreaming(req, chunk =>
            {
                if (ttfaMs < 0) ttfaMs = sws.Elapsed.TotalMilliseconds;
                nChunks++;
                return true;
            }, opts, streamChunkLatents: streamChunk);
            Console.WriteLine($"stream: TTFA={ttfaMs:F0} ms  chunks={nChunks} (chunk={streamChunk} latents)");
        }
        else
        {
            res = engine.Generate(req, opts);
        }
        Dsp.SaveWav(outPath, res.Waveform, res.SampleRate);
        var tm = res.TimingsMs;
        Console.WriteLine($"result: {res.AudioSeconds:F2} s ({res.LatentSteps} steps, stopped={res.Stopped}, prompt={res.PromptTokens} tok)");
        Console.WriteLine($"timing: total={tm.Total:F0} ms  RTF={res.Rtf:F3}x ({1.0 / Math.Max(res.Rtf, 1e-9):F2}x RT)");
        Console.WriteLine($"        cond={tm.CondEnc:F0}  pre={tm.Prefill:F0}  bb={tm.BackboneDecode:F0}  flow={tm.FlowDiT:F0}  agg={tm.Aggregator:F0}  vae={tm.AudioVaeDec:F0} ms");
        Console.WriteLine($"saved:  {outPath}");
        return 0;
    }

    private static int RunBench(string gguf, string? modelDir, int nWorkers, int repeats, int maxCtx,
                                int seed, float cfgScale, int flowSteps)
    {
        using var rootEngine = new MingTtsEngine(gguf, modelDir, maxCtx: maxCtx, loadEncoder: false);
        Console.WriteLine($"backend: {rootEngine.BackendName}  queues={rootEngine.QueueCount}  load={rootEngine.LoadSeconds:F2} s");

        var engines = new List<MingTtsEngine>(nWorkers) { rootEngine };
        var forks = new List<MingTtsEngine>(Math.Max(0, nWorkers - 1));
        for (int i = 1; i < nWorkers; i++)
        {
            var f = rootEngine.Fork();
            forks.Add(f);
            engines.Add(f);
        }
        Console.WriteLine($"workers={nWorkers}  queues=[{string.Join(", ", engines.Select(e => e.QueueIndex))}]  repeats={repeats}");

        try
        {
            var req = new MingRequest
            {
                Task = "ip",
                Ip = "UK_Charlotte",
                Text = "The garden will remain open until sunset, provided the weather stays clear.",
            };
            var opts = new MingOptions { Seed = seed, CfgScale = cfgScale, FlowSteps = flowSteps };

            // Warmup all workers in parallel
            Parallel.ForEach(engines, e => _ = e.Generate(req, new MingOptions { Seed = seed, CfgScale = cfgScale, FlowSteps = flowSteps, MaxDecodeSteps = 16 }));

            var results = new MingSynthesisResult[nWorkers * repeats];
            var sw = Stopwatch.StartNew();
            Parallel.For(0, nWorkers, w =>
            {
                for (int r = 0; r < repeats; r++)
                    results[w * repeats + r] = engines[w].Generate(req, opts);
            });
            double wallSec = sw.Elapsed.TotalSeconds;
            double totalAudioSec = results.Sum(r => r.AudioSeconds);
            double aggRt = totalAudioSec / wallSec;
            double maxDiff = 0.0;
            if (results.Length >= 2)
            {
                int len = Math.Min(results[0].Waveform.Length, results[1].Waveform.Length);
                for (int i = 0; i < len; i++)
                    maxDiff = Math.Max(maxDiff, Math.Abs(results[0].Waveform[i] - results[1].Waveform[i]));
            }
            Console.WriteLine($"bench: wall={wallSec:F2} s  total_audio={totalAudioSec:F2} s  throughput={aggRt:F2}x RT  eff_RTF={wallSec / totalAudioSec:F3}x  max_diff(w0,w1)={maxDiff:E2}");
        }
        finally
        {
            foreach (var f in forks) f.Dispose();
        }
        return 0;
    }

    private static int RunBatchBench(string gguf, string? modelDir, int concurrency, int maxBatch, int repeats,
                                     int maxCtx, int seed, float cfgScale, int flowSteps, bool streaming, bool staggered)
    {
        using var rootEngine = new MingTtsEngine(gguf, modelDir, maxCtx: maxCtx, loadEncoder: false);
        Console.WriteLine($"backend: {rootEngine.BackendName}  queues={rootEngine.QueueCount}  load={rootEngine.LoadSeconds:F2} s");
        using var sched = rootEngine.CreateBatchScheduler(maxBatch: maxBatch, prebuildBuckets: true);
        Console.WriteLine($"mode=continuous-batch  max_batch={maxBatch}  concurrency={concurrency}  repeats={repeats}  stream={streaming}  staggered={staggered}");

        var texts = staggered
            ? new[]
            {
                "Hello there.",
                "The garden will remain open until sunset, provided the weather stays clear.",
                "In the quiet hours before dawn, mist drifted across the river valley while distant bells echoed softly over the hills.",
                "Good morning, welcome aboard!",
                "Every step forward makes the path a little clearer than it was yesterday.",
                "Rain tapped gently on the glass as warm tea steamed beside an open book.",
                "Wait a second, let me check that again.",
                "The autumn wind swept golden leaves across the stone courtyard outside the old library.",
            }
            : new[]
            {
                "The garden will remain open until sunset, provided the weather stays clear.",
            };

        var refReq = new MingRequest { Task = "ip", Ip = "UK_Charlotte", Text = texts[0] };
        var baseOpts = new MingOptions { Seed = seed, CfgScale = cfgScale, FlowSteps = flowSteps };

        // Baseline single-stream reference for exact numerical verification
        var refRes = rootEngine.Generate(refReq, baseOpts);
        Console.WriteLine($"ref(single): {refRes.AudioSeconds:F2} s ({refRes.LatentSteps} steps)  total={refRes.TimingsMs.Total:F0} ms  RTF={refRes.Rtf:F3}x ({1.0 / Math.Max(refRes.Rtf, 1e-9):F2}x RT)");

        // Warmup scheduler at target concurrency
        var warmTasks = Enumerable.Range(0, concurrency).Select(_ =>
            sched.GenerateAsync(refReq, new MingOptions { Seed = seed, CfgScale = cfgScale, FlowSteps = flowSteps, MaxDecodeSteps = 8 })).ToArray();
        Task.WaitAll(warmTasks);

        int totalReqs = concurrency * repeats;
        var results = new MingSynthesisResult[totalReqs];
        var ttfas = new double[totalReqs];

        var sw = Stopwatch.StartNew();
        var tasks = new Task[concurrency];
        for (int c = 0; c < concurrency; c++)
        {
            int workerIdx = c;
            tasks[c] = Task.Run(async () =>
            {
                if (staggered && workerIdx > 0)
                    await Task.Delay(workerIdx * 80);
                for (int r = 0; r < repeats; r++)
                {
                    int idx = workerIdx * repeats + r;
                    var req = new MingRequest { Task = "ip", Ip = "UK_Charlotte", Text = texts[idx % texts.Length] };
                    var opts = new MingOptions { Seed = seed, CfgScale = cfgScale, FlowSteps = flowSteps };
                    if (streaming)
                    {
                        var swOne = Stopwatch.StartNew();
                        double ttfa = -1;
                        results[idx] = await sched.GenerateStreamingAsync(req, _ =>
                        {
                            if (ttfa < 0) ttfa = swOne.Elapsed.TotalMilliseconds;
                            return true;
                        }, opts, streamChunkLatents: 4);
                        ttfas[idx] = ttfa;
                    }
                    else
                    {
                        results[idx] = await sched.GenerateAsync(req, opts);
                    }
                }
            });
        }
        Task.WaitAll(tasks);
        double wallSec = sw.Elapsed.TotalSeconds;
        double totalAudioSec = results.Sum(r => r.AudioSeconds);
        double aggRt = totalAudioSec / wallSec;

        // Verify numerical equivalence against single-stream reference on matching request 0
        var r0 = results[0];
        int z = rootEngine.Config.Tts.LatentDim;
        double latStep0 = 0, latStep1 = 0, latStep2 = 0, latDot = 0, ln1 = 0, ln2 = 0;
        int nCmpSteps = Math.Min(refRes.LatentSteps, r0.LatentSteps);
        for (int s = 0; s < nCmpSteps; s++)
        {
            for (int d = 0; d < z; d++)
            {
                double a = refRes.Latents[s * z + d], b = r0.Latents[s * z + d];
                double df = Math.Abs(a - b);
                if (s == 0) latStep0 = Math.Max(latStep0, df);
                else if (s == 1) latStep1 = Math.Max(latStep1, df);
                else if (s == 2) latStep2 = Math.Max(latStep2, df);
                latDot += a * b; ln1 += a * a; ln2 += b * b;
            }
        }
        double latCos = latDot / Math.Max(Math.Sqrt(ln1 * ln2), 1e-12);
        double stopMaxDiff = 0;
        for (int s = 0; s < nCmpSteps; s++)
            stopMaxDiff = Math.Max(stopMaxDiff, Math.Abs(refRes.StopProbs[s] - r0.StopProbs[s]));

        string ttfaInfo = streaming
            ? $"  TTFA(min/med/max)={ttfas.Min():F0}/{ttfas.OrderBy(x => x).ElementAt(ttfas.Length / 2):F0}/{ttfas.Max():F0} ms"
            : "";
        var tm0 = r0.TimingsMs;
        Console.WriteLine($"batch_bench: wall={wallSec:F2} s  total_audio={totalAudioSec:F2} s  throughput={aggRt:F2}x RT  eff_RTF={wallSec / totalAudioSec:F3}x{ttfaInfo}");
        Console.WriteLine($"equiv(req0 vs single): steps={r0.LatentSteps}/{refRes.LatentSteps}  lat_cos={latCos:F6}  step0={latStep0:E2}  step1={latStep1:E2}  step2={latStep2:E2}  stop_max={stopMaxDiff:E2}");
        Console.WriteLine($"r0_timings: total={tm0.Total:F0}  cond={tm0.CondEnc:F0}  pre={tm0.Prefill:F0}  flow={tm0.FlowDiT:F0}  agg={tm0.Aggregator:F0}  bb={tm0.BackboneDecode:F0}  vae={tm0.AudioVaeDec:F0} ms");
        return 0;
    }

    private const string Help = """
MingTts.Net - Ming-3.0-tts-tiny native VulkanTorch C# CLI & OpenAI Server

Usage:
  MingTts.Net.exe [synth] --gguf <gguf> --task <task> --text <text> [options]
  MingTts.Net.exe serve   --gguf <gguf> [--port 8000] [--max-batch 8] [--mode batch|streams] [--voice name=wav[,text]]...
  MingTts.Net.exe bench   --gguf <gguf> [--max-batch 8] [--concurrency 4] [--mode batch|streams] [--stream] [--staggered]

Tasks:
  seed | zero_shot | multilingual | paralinguistic   (--prompt-wav + --prompt-text)
  podcast                                            (repeatable --prompt-wav + --prompt-text)
  basic                                              (--prompt-wav + --speed + --pitch + --volume)
  emotion                                            (--prompt-wav + --emotion)
  dialect                                            (--prompt-wav + --dialect)
  voice_design                                       (--style / --instruction)
  ip                                                 (--ip, e.g. UK_Charlotte)
  freeform                                           (--instruction, optional --prompt-wav)

Options:
  --gguf <path>         Ming-3.0-tts-tiny GGUF (default: model/ming-tiny/ming-3.0-tts-tiny-q8_0.gguf)
  --model-dir <dir>     HF directory with config.json, tokenizer.json, campplus.onnx (legacy GGUF fallback)
  --seed <n>            RNG seed (default 1234)
  --cfg-scale <f>       Flow CFG scale (default 2.0)
  --flow-steps <n>      EPSS ODE steps (default 10)
  --out <wav>           Output 44.1 kHz PCM16 WAV path
  --port <n>            serve: HTTP listen port (default 8000)
  --max-batch <n>       serve/bench: continuous batching max slots (default 8)
  --workers <n>         serve/bench: concurrent clients or legacy stream workers
  --mode batch|streams  serve/bench: continuous batching (default) or legacy multi-stream pool
  --stream              synth/bench: enable streaming AudioVAE output
  --staggered           bench: staggered mixed-length prompts to test dynamic slot join/leave
  --voice <spec>        serve: name=<wav>[,<transcript>] (repeatable)
""";
}
