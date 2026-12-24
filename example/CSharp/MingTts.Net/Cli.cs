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
        int port = 8000, workers = 0, repeats = 1, streamChunk = 4;
        bool stream = false;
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
            return Server.Run(gguf, modelDir, promptWavs.FirstOrDefault(), promptTexts.FirstOrDefault(),
                              voiceSpecs, port, workers, maxCtx);

        if (mode == "bench")
            return RunBench(gguf, modelDir, workers > 0 ? workers : 2, repeats, maxCtx, seed, cfgScale, flowSteps);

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

    private const string Help = """
MingTts.Net - Ming-3.0-tts-tiny native VulkanTorch C# CLI & OpenAI Server

Usage:
  MingTts.Net.exe [synth] --gguf <gguf> --model-dir <dir> --task <task> --text <text> [options]
  MingTts.Net.exe serve   --gguf <gguf> --model-dir <dir> [--port 8000] [--workers 0] [--voice name=wav[,text]]...
  MingTts.Net.exe bench   --gguf <gguf> --model-dir <dir> [--workers 2] [--repeats 1]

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
  --model-dir <dir>     HF directory with config.json, tokenizer.json, campplus.onnx
  --seed <n>            RNG seed (default 1234)
  --cfg-scale <f>       Flow CFG scale (default 2.0)
  --flow-steps <n>      EPSS ODE steps (default 10)
  --out <wav>           Output 44.1 kHz PCM16 WAV path
  --port <n>            serve: HTTP listen port (default 8000)
  --workers <n>         serve/bench: concurrent GPU stream workers (0 = auto min(4, queues))
  --voice <spec>        serve: name=<wav>[,<transcript>] (repeatable)
""";
}
