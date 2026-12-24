using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using VulkanTorch;

namespace MingTts;

public sealed class MingOptions
{
    public int Seed { get; set; } = 1234;
    public float CfgScale { get; set; } = 2.0f;
    public int FlowSteps { get; set; } = 10;
    public float Sigma { get; set; } = 0.25f;
    public float Temperature { get; set; } = 0.0f;
    public int? MinDecodeSteps { get; set; }
    public int? MaxDecodeSteps { get; set; }
    public float? StopThreshold { get; set; }
}

public sealed class MingTimingsMs
{
    public double CondEnc { get; init; }
    public double Prefill { get; init; }
    public double BackboneDecode { get; init; }
    public double FlowDiT { get; init; }
    public double Aggregator { get; init; }
    public double AudioVaeDec { get; init; }
    public double Total { get; init; }
}

public sealed class MingSynthesisResult
{
    public required float[] Waveform { get; init; }
    public int SampleRate { get; init; }
    public required float[] Latents { get; init; }
    public int LatentSteps { get; init; }
    public required float[] StopProbs { get; init; }
    public bool Stopped { get; init; }
    public int PromptTokens { get; init; }
    public int PromptLatentSteps { get; init; }
    public required MingTimingsMs TimingsMs { get; init; }
    public double AudioSeconds => Waveform.Length / (double)SampleRate;
    public double Rtf => AudioSeconds > 0 ? (TimingsMs.Total / 1000.0) / AudioSeconds : 0.0;
}

/// <summary>
/// Pre-encoded reference voice (CAM++ projected speaker embedding + optional AudioVAE prompt latents
/// and Aggregator hidden states). Reusable across requests and across forked worker streams.
/// </summary>
public sealed class MingReferenceVoice
{
    public required float[] SpeakerHidden { get; init; }      // [numSpeakers * 1536]
    public int NumSpeakers { get; init; }
    public float[]? PromptLatent { get; init; }               // [promptLatentSteps * 64]
    public float[]? PromptHidden { get; init; }               // [promptLatentSteps * 1536]
    public int PromptLatentSteps { get; init; }
    public string? PromptText { get; init; }
}

/// <summary>
/// Complete Ming-3.0-tts-tiny synthesis engine on VulkanTorch.
/// Loads all read-only GPU weights once from a GGUF file; call <see cref="Fork"/> to spawn
/// concurrent worker instances sharing 100% of GPU weights with zero VRAM duplication.
/// Not thread-safe per instance — use one forked instance per concurrent worker thread.
/// </summary>
public sealed class MingTtsEngine : IDisposable
{
    public const int DefaultSampleRate = 44100;

    internal sealed class SharedAssets
    {
        public required Runtime RootRuntime;
        public required MingConfig Config;
        public required GgufFile Gguf;
        public required Dictionary<string, Tensor> BackboneW;
        public required Dictionary<string, Tensor> FlowW;
        public required Dictionary<string, Tensor> AggW;
        public required Dictionary<string, Tensor> DecW;
        public required Dictionary<string, Tensor> EncW;
        public required Dictionary<string, Tensor> CampW;
        public required float[] IstftWindow;
        public required float[]? EncClsEmbed;
        public required MingTokenizer Tokenizer;
        public required MingPromptBuilder PromptBuilder;
        public required BailingMoeV3Runner RootBackbone;
        public required bool FlowF32Acc;
        public required bool FusedFlowEuler;
    }

    private readonly SharedAssets _shared;
    private readonly IExecutionContext _exec;
    private readonly ComputeStream? _ownedStream;
    private readonly bool _ownsShared;

    private readonly BailingMoeV3Runner _backbone;
    private readonly FlowDiTRunner _flow;
    private readonly AggregatorRunner _aggregator;
    private readonly AudioVaeDecoderRunner _decoder;
    private readonly CampPlusRunner _campPlus;
    private AudioVaeEncoderRunner? _encoder;
    private AudioVaeStreamSession? _streamDec;
    private bool _disposed;

    public MingConfig Config => _shared.Config;
    public MingTokenizer Tokenizer => _shared.Tokenizer;
    public MingPromptBuilder PromptBuilder => _shared.PromptBuilder;
    public CampPlusRunner CampPlus => _campPlus;
    public int SampleRate => _shared.Config.Tts.SampleRate;
    public int MaxCtx { get; }
    public string BackendName => _exec.Name;
    public int QueueIndex => _exec.QueueIndex;
    public int QueueCount => _exec.QueueCount;
    public double LoadSeconds { get; }

    /// <summary>
    /// Load a self-contained Ming-3.0-tts-tiny GGUF (config, tokenizer, and CAM++ weights embedded).
    /// <paramref name="modelDir"/> is optional and only used as a fallback for older GGUFs without embedded metadata.
    /// </summary>
    public MingTtsEngine(string ggufPath, string? modelDir = null, int maxCtx = 1024,
                         bool loadEncoder = true, bool flowF32Acc = true, bool fusedFlowEuler = true)
    {
        var sw = Stopwatch.StartNew();
        MaxCtx = maxCtx;
        var rootRt = new Runtime();
        _exec = rootRt;
        _ownsShared = true;

        var gpu = rootRt.Gpu();
        var meta = GgufMetadata.Read(ggufPath, "ming3_tts.config_json", "ming3_tts.tokenizer_json");
        var cfg = meta.TryGetValue("ming3_tts.config_json", out var cj) && cj is string cjs && cjs.Length > 0
            ? MingConfig.LoadFromJson(cjs)
            : !string.IsNullOrWhiteSpace(modelDir)
                ? MingConfig.Load(Path.Combine(modelDir, "config.json"))
                : throw new InvalidDataException($"GGUF has no embedded ming3_tts.config_json and no modelDir was given: {ggufPath}");

        var tok = meta.TryGetValue("ming3_tts.tokenizer_json", out var tj) && tj is string tjs && tjs.Length > 0
            ? MingTokenizer.FromJson(tjs)
            : !string.IsNullOrWhiteSpace(modelDir)
                ? new MingTokenizer(Path.Combine(modelDir, "tokenizer.json"))
                : throw new InvalidDataException($"GGUF has no embedded ming3_tts.tokenizer_json and no modelDir was given: {ggufPath}");

        var gf = new GgufFile(ggufPath, gpu, 512UL << 20);
        var names = gf.Names();

        var bbW = new Dictionary<string, Tensor>();
        var flowW = new Dictionary<string, Tensor>();
        var aggW = new Dictionary<string, Tensor>();
        var decW = new Dictionary<string, Tensor>();
        var encW = new Dictionary<string, Tensor>();
        var campW = new Dictionary<string, Tensor>();

        foreach (var k in names)
        {
            if (k.StartsWith("model.", StringComparison.Ordinal) ||
                k.StartsWith("stop_head.", StringComparison.Ordinal) ||
                k.StartsWith("spk_head.", StringComparison.Ordinal))
                bbW[k] = gf.Tensor(k);
            else if (k.StartsWith("flowloss.", StringComparison.Ordinal))
                flowW[k] = gf.Tensor(k);
            else if (k.StartsWith("linear_proj_audio.", StringComparison.Ordinal))
                aggW[k] = gf.Tensor(k);
            else if (k.StartsWith("audio.decoder.", StringComparison.Ordinal))
                decW[k] = gf.Tensor(k);
            else if (loadEncoder && k.StartsWith("audio.encoder.", StringComparison.Ordinal))
                encW[k] = gf.Tensor(k);
            else if (k.StartsWith("campplus.", StringComparison.Ordinal))
                campW[k] = gf.Tensor(k);
        }

        if (campW.Count == 0)
            throw new InvalidDataException($"GGUF has no embedded campplus.* weights: {ggufPath}. Re-run convert.py to create a self-contained GGUF.");

        var istftWin = decW["audio.decoder.head.istft.window"].ReadFloats();
        float[]? clsEmbed = encW.TryGetValue("audio.encoder.cls_embed", out var clsT) ? clsT.ReadFloats() : null;

        var pb = new MingPromptBuilder(tok, cfg.Tts);

        _backbone = new BailingMoeV3Runner(_exec, bbW, cfg.Llm, maxCtx);
        _flow = new FlowDiTRunner(_exec, flowW, cfg.Flow, cfg.Llm.HiddenSize, matmulF32Acc: flowF32Acc, fusedEuler: fusedFlowEuler);
        _aggregator = new AggregatorRunner(_exec, aggW, cfg.Aggregator, cfg.Llm.HiddenSize, matmulF32Acc: flowF32Acc);
        _decoder = new AudioVaeDecoderRunner(_exec, decW, cfg.Audio, istftWin);
        _campPlus = new CampPlusRunner(_exec, campW);
        _encoder = encW.Count > 0 && clsEmbed != null
            ? new AudioVaeEncoderRunner(_exec, encW, cfg.Audio, clsEmbed)
            : null;

        _shared = new SharedAssets
        {
            RootRuntime = rootRt,
            Config = cfg,
            Gguf = gf,
            BackboneW = bbW,
            FlowW = flowW,
            AggW = aggW,
            DecW = decW,
            EncW = encW,
            CampW = campW,
            IstftWindow = istftWin,
            EncClsEmbed = clsEmbed,
            Tokenizer = tok,
            PromptBuilder = pb,
            RootBackbone = _backbone,
            FlowF32Acc = flowF32Acc,
            FusedFlowEuler = fusedFlowEuler,
        };
        LoadSeconds = sw.Elapsed.TotalSeconds;
    }

    private MingTtsEngine(SharedAssets shared, ComputeStream stream, int maxCtx)
    {
        _shared = shared;
        _exec = stream;
        _ownedStream = stream;
        _ownsShared = false;
        MaxCtx = maxCtx;

        _backbone = shared.RootBackbone.Fork(stream);
        _flow = new FlowDiTRunner(stream, shared.FlowW, shared.Config.Flow, shared.Config.Llm.HiddenSize,
                                  matmulF32Acc: shared.FlowF32Acc, fusedEuler: shared.FusedFlowEuler);
        _aggregator = new AggregatorRunner(stream, shared.AggW, shared.Config.Aggregator, shared.Config.Llm.HiddenSize,
                                           matmulF32Acc: shared.FlowF32Acc);
        _decoder = new AudioVaeDecoderRunner(stream, shared.DecW, shared.Config.Audio, shared.IstftWindow);
        _campPlus = new CampPlusRunner(stream, shared.CampW);
        _encoder = shared.EncW.Count > 0 && shared.EncClsEmbed != null
            ? new AudioVaeEncoderRunner(stream, shared.EncW, shared.Config.Audio, shared.EncClsEmbed)
            : null;
        LoadSeconds = 0.0;
    }

    /// <summary>Spawn a concurrent worker on a separate Vulkan compute stream sharing all GPU weights.</summary>
    public MingTtsEngine Fork(int queueIndex = -1)
    {
        var stream = _shared.RootRuntime.CreateStream(queueIndex);
        return new MingTtsEngine(_shared, stream, MaxCtx);
    }

    /// <summary>
    /// Create a continuous-batching scheduler sharing 100% of this engine's GPU weights,
    /// running lockstep batched Backbone + Flow-DiT + Aggregator (<c>B = 1..maxBatch</c>) on one
    /// Vulkan stream while overlapping streaming AudioVAE + conditioning on a second Vulkan stream.
    /// </summary>
    public MingBatchScheduler CreateBatchScheduler(int maxBatch = 8, bool prebuildBuckets = false)
        => new(_shared, MaxCtx, maxBatch, prebuildBuckets);

    private AudioVaeEncoderRunner EnsureEncoder()
    {
        if (_encoder != null) return _encoder;
        if (_shared.EncW.Count == 0)
        {
            foreach (var k in _shared.Gguf.Names())
                if (k.StartsWith("audio.encoder.", StringComparison.Ordinal))
                    _shared.EncW[k] = _shared.Gguf.Tensor(k);
        }
        var clsEmbed = _shared.EncClsEmbed ??= _shared.EncW["audio.encoder.cls_embed"].ReadFloats();
        _encoder = new AudioVaeEncoderRunner(_exec, _shared.EncW, _shared.Config.Audio, clsEmbed);
        return _encoder;
    }

    private float[] LoadAlignedPromptWav(string[] wavPaths)
    {
        int sr = SampleRate;
        var chunks = wavPaths.Select(p => Dsp.LoadAudioMono(p, sr)).ToArray();
        int totalLen = chunks.Sum(c => c.Length);
        int align = _shared.Config.Audio.PadAlignSamples;
        int rem = totalLen % align;
        int paddedLen = rem == 0 ? totalLen : totalLen + (align - rem);
        var buf = new float[paddedLen];
        int off = 0;
        foreach (var c in chunks)
        {
            Array.Copy(c, 0, buf, off, c.Length);
            off += c.Length;
        }
        return buf;
    }

    /// <summary>Pre-encode a reference voice once so repeated requests skip CAM++ and AudioVAE encoding.</summary>
    public MingReferenceVoice EncodeReferenceVoice(string wavPath, string? promptText = null,
                                                   bool includePromptLatent = true, int seed = 1234)
    {
        var raw = Dsp.LoadWavRaw(wavPath, out int sr);
        return EncodeReferenceVoice(raw, sr, promptText, includePromptLatent, seed);
    }

    /// <summary>Pre-encode a reference voice from an in-memory mono float waveform at any sample rate.</summary>
    public MingReferenceVoice EncodeReferenceVoice(float[] monoSamples, int sampleRate,
                                                   string? promptText = null,
                                                   bool includePromptLatent = true, int seed = 1234)
    {
        var wav16k = sampleRate == 16000 ? monoSamples : Dsp.Resample(monoSamples, sampleRate, 16000);
        var spkEmb = _campPlus.ExtractFromWaveform16k(wav16k);
        var spkHidden = _backbone.ProjectSpeaker(spkEmb, 1);

        float[]? promptLatent = null;
        float[]? promptHidden = null;
        int promptSteps = 0;
        if (includePromptLatent)
        {
            var enc = EnsureEncoder();
            var wav44k = sampleRate == SampleRate ? monoSamples : Dsp.Resample(monoSamples, sampleRate, SampleRate);
            int align = _shared.Config.Audio.PadAlignSamples;
            int rem = wav44k.Length % align;
            if (rem != 0)
            {
                var padded = new float[wav44k.Length + (align - rem)];
                Array.Copy(wav44k, padded, wav44k.Length);
                wav44k = padded;
            }
            var rng = new GaussianRng(seed);
            (promptLatent, promptSteps) = enc.EncodeLatent(wav44k, rng);
            promptHidden = _aggregator.RunBatch(promptLatent, promptSteps);
        }

        return new MingReferenceVoice
        {
            SpeakerHidden = spkHidden,
            NumSpeakers = 1,
            PromptLatent = promptLatent,
            PromptHidden = promptHidden,
            PromptLatentSteps = promptSteps,
            PromptText = promptText,
        };
    }

    public MingSynthesisResult Generate(MingRequest request, MingOptions? options = null,
                                        MingReferenceVoice? cachedVoice = null)
        => GenerateCore(request, options, cachedVoice, onAudioChunk: null, streamChunkLatents: 4);

    /// <summary>
    /// Streaming synthesis: invokes <paramref name="onAudioChunk"/> with finalized 44.1 kHz float32 PCM chunks
    /// every <paramref name="streamChunkLatents"/> AR steps (default 4 = 320 ms chunks, ~180-250 ms TTFA).
    /// Return false from the callback to stop generation early (e.g., client disconnected).
    /// </summary>
    public MingSynthesisResult GenerateStreaming(
        MingRequest request,
        Func<ReadOnlyMemory<float>, bool> onAudioChunk,
        MingOptions? options = null,
        MingReferenceVoice? cachedVoice = null,
        int streamChunkLatents = 4)
        => GenerateCore(request, options, cachedVoice, onAudioChunk, Math.Max(1, streamChunkLatents));

    private MingSynthesisResult GenerateCore(
        MingRequest request,
        MingOptions? options,
        MingReferenceVoice? cachedVoice,
        Func<ReadOnlyMemory<float>, bool>? onAudioChunk,
        int streamChunkLatents)
    {
        options ??= new MingOptions();
        var swTotal = Stopwatch.StartNew();

        // If a cached voice is provided for zero_shot/seed, supply placeholder wav path for ResolveTask
        MingRequest effReq = request;
        if (cachedVoice != null && string.IsNullOrWhiteSpace(request.PromptWav))
        {
            effReq = new MingRequest
            {
                Task = request.Task,
                Text = request.Text,
                PromptWav = "<cached>",
                PromptText = request.PromptText ?? cachedVoice.PromptText,
                TargetLanguage = request.TargetLanguage,
                Instruction = request.Instruction,
                Dialect = request.Dialect,
                Emotion = request.Emotion,
                Style = request.Style,
                Speed = request.Speed,
                Pitch = request.Pitch,
                Volume = request.Volume,
                Ip = request.Ip,
            };
        }

        var req = MingPromptBuilder.ResolveTask(effReq);
        var ttsCfg = _shared.Config.Tts;
        int minSteps = options.MinDecodeSteps ?? ttsCfg.MinimumDecodeSteps;
        int maxSteps = options.MaxDecodeSteps ?? ttsCfg.MaximumDecodeSteps;
        float stopTh = options.StopThreshold ?? ttsCfg.StopThreshold;
        int hiddenSize = _backbone.HiddenSize;
        int latentDim = ttsCfg.LatentDim;

        var rng = new GaussianRng(options.Seed);

        // 1. Conditioning (CAM++ + optional AudioVAE Encoder + Aggregator)
        var sw = Stopwatch.StartNew();
        float[]? spkHidden = null;
        float[]? promptLatent = null;
        float[]? promptHidden = null;
        int promptLatentSteps = 0;

        if (cachedVoice != null && req.Conditioning is "prompt_latent" or "speaker_only")
        {
            spkHidden = cachedVoice.SpeakerHidden;
            if (req.Conditioning == "prompt_latent")
            {
                promptLatent = cachedVoice.PromptLatent
                    ?? throw new InvalidOperationException("Cached voice was encoded without prompt latents.");
                promptHidden = cachedVoice.PromptHidden;
                promptLatentSteps = cachedVoice.PromptLatentSteps;
            }
        }
        else
        {
            if (req.Conditioning == "multi_speaker")
            {
                var wavs = req.PromptWavs!;
                var spkAll = new float[wavs.Length * 192];
                for (int i = 0; i < wavs.Length; i++)
                    Array.Copy(_campPlus.Extract(wavs[i]), 0, spkAll, i * 192, 192);
                spkHidden = _backbone.ProjectSpeaker(spkAll, wavs.Length);
            }
            else if (req.Conditioning is "prompt_latent" or "speaker_only")
            {
                var spkEmb = _campPlus.Extract(req.PromptWavs![0]);
                spkHidden = _backbone.ProjectSpeaker(spkEmb, 1);
            }

            if (req.Conditioning is "prompt_latent" or "multi_speaker")
            {
                var enc = EnsureEncoder();
                var wav44k = LoadAlignedPromptWav(req.PromptWavs!);
                (promptLatent, promptLatentSteps) = enc.EncodeLatent(wav44k, rng);
                promptHidden = _aggregator.RunBatch(promptLatent, promptLatentSteps);
            }
        }
        double condMs = sw.Elapsed.TotalMilliseconds;

        // 2. Prompt tokens & inputs_embeds assembly
        var (tokenIds, spkPositions) = _shared.PromptBuilder.Build(req, promptLatentSteps, assistantInstruction: true);
        int tPrompt = tokenIds.Length;
        var embeds = _backbone.EmbedTokens(tokenIds);

        if (promptHidden != null && promptLatentSteps > 0)
        {
            int dstOff = (tPrompt - promptLatentSteps) * hiddenSize;
            Array.Copy(promptHidden, 0, embeds, dstOff, promptLatentSteps * hiddenSize);
        }
        if (req.Conditioning == "masked_speaker")
        {
            foreach (int pIdx in spkPositions)
                Array.Clear(embeds, pIdx * hiddenSize, hiddenSize);
        }
        else if (spkHidden != null)
        {
            for (int r = 0; r < spkPositions.Length; r++)
                Array.Copy(spkHidden, r * hiddenSize, embeds, spkPositions[r] * hiddenSize, hiddenSize);
        }

        // 3. Backbone Prefill
        sw.Restart();
        var (hidden, stopLogits) = _backbone.Prefill(embeds, tPrompt);
        double preMs = sw.Elapsed.TotalMilliseconds;

        // 4. Autoregressive loop (old_shift: sample latent BEFORE stop check on hidden)
        var latentHistory = new float[latentDim];
        if (promptLatent != null && promptLatentSteps > 0)
            Array.Copy(promptLatent, (promptLatentSteps - 1) * latentDim, latentHistory, 0, latentDim);

        var generated = new List<float[]>(maxSteps);
        var stopProbs = new List<float>(maxSteps);
        bool stopped = false;
        bool abortedByCaller = false;
        int curPos = tPrompt;

        double tFlowMs = 0, tAggMs = 0, tBbDecMs = 0, tVaeMs = 0;
        List<float>? streamedPcm = null;
        if (onAudioChunk != null)
        {
            _streamDec ??= _decoder.CreateStreamSession(Math.Max(300, maxSteps + 8));
            _streamDec.Reset();
            streamedPcm = new List<float>(maxSteps * _shared.Config.Audio.PadAlignSamples);
        }

        for (int step = 0; step < maxSteps; step++)
        {
            sw.Restart();
            var sampled = _flow.Sample(
                hidden, latentHistory, rng,
                steps: options.FlowSteps,
                cfgScale: options.CfgScale,
                sigma: options.Sigma,
                temperature: options.Temperature);
            tFlowMs += sw.Elapsed.TotalMilliseconds;
            generated.Add(sampled);

            // old_shift stop probability
            double s0 = stopLogits[0], s1 = stopLogits[1];
            double sm = Math.Max(s0, s1);
            double e0 = Math.Exp(s0 - sm), e1 = Math.Exp(s1 - sm);
            float sp = (float)(e1 / (e0 + e1));
            stopProbs.Add(sp);

            bool shouldStop = ((step + 1) >= minSteps && sp > stopTh)
                              || (step + 1) >= maxSteps
                              || curPos >= MaxCtx;
            if ((step + 1) >= minSteps && sp > stopTh) stopped = true;

            if (onAudioChunk != null && _streamDec != null)
            {
                sw.Restart();
                _streamDec.PushLatent(sampled);
                bool flushNow = shouldStop || ((step + 1) % streamChunkLatents == 0);
                if (flushNow)
                {
                    var chunk = _streamDec.FlushAvailable(isFinal: shouldStop);
                    tVaeMs += sw.Elapsed.TotalMilliseconds;
                    if (chunk.Length > 0)
                    {
                        streamedPcm!.AddRange(chunk);
                        if (!onAudioChunk(chunk))
                        {
                            abortedByCaller = true;
                            break;
                        }
                    }
                }
                else
                {
                    tVaeMs += sw.Elapsed.TotalMilliseconds;
                }
            }

            if (shouldStop) break;

            sw.Restart();
            var nextEmb = _aggregator.RunSingle(sampled);
            tAggMs += sw.Elapsed.TotalMilliseconds;

            latentHistory = sampled;

            sw.Restart();
            (hidden, stopLogits) = _backbone.DecodeStep(nextEmb, curPos);
            tBbDecMs += sw.Elapsed.TotalMilliseconds;
            curPos++;
        }

        int nSteps = generated.Count;
        var latentsFlat = new float[nSteps * latentDim];
        for (int i = 0; i < nSteps; i++)
            Array.Copy(generated[i], 0, latentsFlat, i * latentDim, latentDim);

        // 5. AudioVAE Decode (one-shot batch when not streaming)
        float[] waveform;
        if (onAudioChunk != null)
        {
            if (!abortedByCaller && _streamDec != null)
            {
                sw.Restart();
                var tail = _streamDec.FlushAvailable(isFinal: true);
                tVaeMs += sw.Elapsed.TotalMilliseconds;
                if (tail.Length > 0)
                {
                    streamedPcm!.AddRange(tail);
                    onAudioChunk(tail);
                }
            }
            waveform = streamedPcm!.ToArray();
        }
        else
        {
            sw.Restart();
            waveform = _decoder.Decode(latentsFlat, nSteps);
            tVaeMs = sw.Elapsed.TotalMilliseconds;
        }
        double totalMs = swTotal.Elapsed.TotalMilliseconds;

        return new MingSynthesisResult
        {
            Waveform = waveform,
            SampleRate = SampleRate,
            Latents = latentsFlat,
            LatentSteps = nSteps,
            StopProbs = stopProbs.ToArray(),
            Stopped = stopped,
            PromptTokens = tPrompt,
            PromptLatentSteps = promptLatentSteps,
            TimingsMs = new MingTimingsMs
            {
                CondEnc = condMs,
                Prefill = preMs,
                BackboneDecode = tBbDecMs,
                FlowDiT = tFlowMs,
                Aggregator = tAggMs,
                AudioVaeDec = tVaeMs,
                Total = totalMs,
            },
        };
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _streamDec?.Dispose();
        _backbone.Dispose();
        _flow.Dispose();
        _aggregator.Dispose();
        _ownedStream?.Dispose();
        if (_ownsShared)
        {
            _shared.Gguf.Dispose();
            _shared.RootRuntime.Dispose();
        }
    }
}
