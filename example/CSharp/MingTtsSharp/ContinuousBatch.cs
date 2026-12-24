using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using VulkanTorch;

namespace MingTts;

/// <summary>
/// Home-edition Continuous Batching scheduler for Ming-3.0-tts-tiny:
///   * Main Vulkan stream (<c>_mainStream</c>): runs lockstep batched <c>FlowDiT(B)</c>,
///     <c>Aggregator(B)</c>, and <c>BailingMoeV3BatchRunner(B)</c> across batch buckets
///     <c>B ∈ {1, 2, 4, 8}</c> (capped at <see cref="MaxBatch"/>).
///   * Auxiliary Vulkan stream (<c>_auxStream</c>): runs prompt preparation (CAM++, AudioVAE
///     encoder, token embeddings) and streaming/final AudioVAE waveform decoding asynchronously,
///     overlapping cleanly with GPU Backbone+Flow compute.
///   * True dynamic join/leave: newly arrived requests prefill directly into free slots between
///     decode ticks; finished slots free immediately and compact only when shrinking batch buckets.
/// </summary>
public sealed class MingBatchScheduler : IDisposable
{
    private readonly record struct FlowGroupKey(int Steps, int CfgBits, bool Sde, int SigmaBits, int TempBits);

    private sealed class PreparedJob
    {
        public required MingOptions Options;
        public required float[] Embeds;
        public required int PromptTokens;
        public required int PromptLatentSteps;
        public required float[] InitialLatentHistory;
        public required GaussianRng Rng;
        public required int MinSteps;
        public required int MaxSteps;
        public required float StopThreshold;
        public required Func<ReadOnlyMemory<float>, bool>? OnAudioChunk;
        public required int StreamChunkLatents;
        public required double CondMs;
        public required Stopwatch SwTotal;
        public required CancellationToken Ct;
        public required TaskCompletionSource<MingSynthesisResult> Tcs;
        public AudioVaeStreamSession? StreamSession;
    }

    private sealed class ActiveSlot
    {
        public required PreparedJob Job;
        public required float[] Hidden;
        public required float[] StopLogits;
        public required float[] LatentHistory;
        public required List<float[]> Generated;
        public required List<float> StopProbs;
        public int CurPos;
        public bool Stopped;
        public volatile bool AbortedByCaller;
        public double PrefillMs;
        public double FlowMs;
        public double AggMs;
        public double BbDecMs;
        public double VaeMs;
        public List<float>? StreamedPcm;
        public List<float[]>? PendingVaeLatents;
    }

    private readonly MingTtsEngine.SharedAssets _shared;
    private readonly ComputeStream _mainStream;
    private readonly ComputeStream _auxStream;

    private readonly BailingMoeV3BatchRunner _backbone;
    private readonly FlowDiTRunner _flow;
    private readonly AggregatorRunner _aggregator;

    // Auxiliary stream runners (guarded by _auxLock for prompt prep & VAE decode)
    private readonly object _auxLock = new();
    private readonly BailingMoeV3Runner _auxEmbedRunner;
    private readonly AudioVaeDecoderRunner _auxDecoder;
    private readonly CampPlusRunner _auxCampPlus;
    private readonly AggregatorRunner _auxAggregator;
    private AudioVaeEncoderRunner? _auxEncoder;
    private readonly ConcurrentBag<AudioVaeStreamSession> _streamSessionPool = new();

    private readonly ConcurrentQueue<PreparedJob> _pending = new();
    private readonly AutoResetEvent _wake = new(false);
    private readonly BlockingCollection<Action> _vaeWork = new();
    private readonly Thread _loopThread;
    private readonly Thread _vaeThread;
    private volatile bool _stopping;
    private bool _disposed;

    // Reusable per-tick scratch buffers for main loop
    private readonly float[] _condBuf;
    private readonly float[] _histBuf;
    private readonly float[] _y0Buf;
    private readonly float[] _sampledBuf;
    private readonly float[] _embedsBuf;
    private readonly float[] _hiddenBuf;
    private readonly float[] _stopBuf;
    private readonly int[] _posBuf;

    public int MaxBatch { get; }
    public int MaxCtx { get; }
    public int SampleRate => _shared.Config.Tts.SampleRate;
    public int MainQueueIndex => _mainStream.QueueIndex;
    public int AuxQueueIndex => _auxStream.QueueIndex;

    internal MingBatchScheduler(MingTtsEngine.SharedAssets shared, int maxCtx, int maxBatch, bool prebuildBuckets)
    {
        if (maxBatch <= 0 || maxBatch > 16)
            throw new ArgumentOutOfRangeException(nameof(maxBatch), "maxBatch must be in 1..16");
        _shared = shared;
        MaxBatch = maxBatch;
        MaxCtx = maxCtx;

        _mainStream = shared.RootRuntime.CreateStream();
        _auxStream = shared.RootRuntime.CreateStream();

        var llmCfg = shared.Config.Llm;
        var ttsCfg = shared.Config.Tts;
        _backbone = new BailingMoeV3BatchRunner(
            _mainStream, shared.BackboneW, llmCfg,
            shared.RootBackbone.MaskTable, shared.RootBackbone.ExpA,
            maxBatch: maxBatch, maxCtx: maxCtx, prebuildBuckets: prebuildBuckets);
        _flow = new FlowDiTRunner(
            _mainStream, shared.FlowW, shared.Config.Flow, llmCfg.HiddenSize,
            matmulF32Acc: shared.FlowF32Acc, fusedEuler: true);
        _aggregator = new AggregatorRunner(
            _mainStream, shared.AggW, shared.Config.Aggregator, llmCfg.HiddenSize,
            matmulF32Acc: shared.FlowF32Acc);

        _auxEmbedRunner = shared.RootBackbone.Fork(_auxStream);
        _auxDecoder = new AudioVaeDecoderRunner(_auxStream, shared.DecW, shared.Config.Audio, shared.IstftWindow);
        _auxCampPlus = new CampPlusRunner(_auxStream, shared.CampW);
        _auxAggregator = new AggregatorRunner(_auxStream, shared.AggW, shared.Config.Aggregator, llmCfg.HiddenSize,
                                              matmulF32Acc: shared.FlowF32Acc);
        _auxEncoder = shared.EncW.Count > 0 && shared.EncClsEmbed != null
            ? new AudioVaeEncoderRunner(_auxStream, shared.EncW, shared.Config.Audio, shared.EncClsEmbed)
            : null;

        int h = llmCfg.HiddenSize;
        int z = ttsCfg.LatentDim;
        _condBuf = new float[maxBatch * h];
        _histBuf = new float[maxBatch * z];
        _y0Buf = new float[maxBatch * z];
        _sampledBuf = new float[maxBatch * z];
        _embedsBuf = new float[maxBatch * h];
        _hiddenBuf = new float[maxBatch * h];
        _stopBuf = new float[maxBatch * 2];
        _posBuf = new int[maxBatch];

        _vaeThread = new Thread(RunVaeLoop) { IsBackground = true, Name = "MingBatch-AudioVAE" };
        _vaeThread.Start();
        _loopThread = new Thread(RunMainLoop) { IsBackground = true, Name = "MingBatch-Main" };
        _loopThread.Start();
    }

    private int NextBucket(int count)
    {
        if (count <= 1) return 1;
        int b = 1;
        while (b < count && b < MaxBatch) b <<= 1;
        return Math.Min(b, MaxBatch);
    }

    private AudioVaeEncoderRunner EnsureAuxEncoderLocked()
    {
        if (_auxEncoder != null) return _auxEncoder;
        if (_shared.EncW.Count == 0)
        {
            foreach (var k in _shared.Gguf.Names())
                if (k.StartsWith("audio.encoder.", StringComparison.Ordinal))
                    _shared.EncW[k] = _shared.Gguf.Tensor(k);
        }
        var clsEmbed = _shared.EncClsEmbed ??= _shared.EncW["audio.encoder.cls_embed"].ReadFloats();
        _auxEncoder = new AudioVaeEncoderRunner(_auxStream, _shared.EncW, _shared.Config.Audio, clsEmbed);
        return _auxEncoder;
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

    public Task<MingSynthesisResult> GenerateAsync(
        MingRequest request,
        MingOptions? options = null,
        MingReferenceVoice? cachedVoice = null,
        CancellationToken ct = default)
        => EnqueueAsync(request, options, cachedVoice, onAudioChunk: null, streamChunkLatents: 4, ct);

    public Task<MingSynthesisResult> GenerateStreamingAsync(
        MingRequest request,
        Func<ReadOnlyMemory<float>, bool> onAudioChunk,
        MingOptions? options = null,
        MingReferenceVoice? cachedVoice = null,
        int streamChunkLatents = 4,
        CancellationToken ct = default)
        => EnqueueAsync(request, options, cachedVoice, onAudioChunk, Math.Max(1, streamChunkLatents), ct);

    private Task<MingSynthesisResult> EnqueueAsync(
        MingRequest request,
        MingOptions? options,
        MingReferenceVoice? cachedVoice,
        Func<ReadOnlyMemory<float>, bool>? onAudioChunk,
        int streamChunkLatents,
        CancellationToken ct)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= new MingOptions();
        var swTotal = Stopwatch.StartNew();

        // Validate & resolve task synchronously on caller thread so ArgumentException surfaces immediately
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
        var resolved = MingPromptBuilder.ResolveTask(effReq);

        var ttsCfg = _shared.Config.Tts;
        int minSteps = options.MinDecodeSteps ?? ttsCfg.MinimumDecodeSteps;
        int maxSteps = options.MaxDecodeSteps ?? ttsCfg.MaximumDecodeSteps;
        float stopTh = options.StopThreshold ?? ttsCfg.StopThreshold;
        int hiddenSize = _backbone.HiddenSize;
        int latentDim = ttsCfg.LatentDim;

        var rng = new GaussianRng(options.Seed);
        var swCond = Stopwatch.StartNew();

        float[]? spkHidden = null;
        float[]? promptLatent = null;
        float[]? promptHidden = null;
        int promptLatentSteps = 0;

        float[] embeds;
        int tPrompt;

        // Run conditioning + token embedding on auxiliary stream (does not stall main batch loop!)
        lock (_auxLock)
        {
            if (cachedVoice != null && resolved.Conditioning is "prompt_latent" or "speaker_only")
            {
                spkHidden = cachedVoice.SpeakerHidden;
                if (resolved.Conditioning == "prompt_latent")
                {
                    promptLatent = cachedVoice.PromptLatent
                        ?? throw new InvalidOperationException("Cached voice was encoded without prompt latents.");
                    promptHidden = cachedVoice.PromptHidden;
                    promptLatentSteps = cachedVoice.PromptLatentSteps;
                }
            }
            else
            {
                if (resolved.Conditioning == "multi_speaker")
                {
                    var wavs = resolved.PromptWavs!;
                    var spkAll = new float[wavs.Length * 192];
                    for (int i = 0; i < wavs.Length; i++)
                        Array.Copy(_auxCampPlus.Extract(wavs[i]), 0, spkAll, i * 192, 192);
                    spkHidden = _auxEmbedRunner.ProjectSpeaker(spkAll, wavs.Length);
                }
                else if (resolved.Conditioning is "prompt_latent" or "speaker_only")
                {
                    var spkEmb = _auxCampPlus.Extract(resolved.PromptWavs![0]);
                    spkHidden = _auxEmbedRunner.ProjectSpeaker(spkEmb, 1);
                }

                if (resolved.Conditioning is "prompt_latent" or "multi_speaker")
                {
                    var enc = EnsureAuxEncoderLocked();
                    var wav44k = LoadAlignedPromptWav(resolved.PromptWavs!);
                    (promptLatent, promptLatentSteps) = enc.EncodeLatent(wav44k, rng);
                    promptHidden = _auxAggregator.RunBatch(promptLatent, promptLatentSteps);
                }
            }

            var (tokenIds, spkPositions) = _shared.PromptBuilder.Build(resolved, promptLatentSteps, assistantInstruction: true);
            tPrompt = tokenIds.Length;
            embeds = _auxEmbedRunner.EmbedTokens(tokenIds);

            if (promptHidden != null && promptLatentSteps > 0)
            {
                int dstOff = (tPrompt - promptLatentSteps) * hiddenSize;
                Array.Copy(promptHidden, 0, embeds, dstOff, promptLatentSteps * hiddenSize);
            }
            if (resolved.Conditioning == "masked_speaker")
            {
                foreach (int pIdx in spkPositions)
                    Array.Clear(embeds, pIdx * hiddenSize, hiddenSize);
            }
            else if (spkHidden != null)
            {
                for (int r = 0; r < spkPositions.Length; r++)
                    Array.Copy(spkHidden, r * hiddenSize, embeds, spkPositions[r] * hiddenSize, hiddenSize);
            }
        }
        double condMs = swCond.Elapsed.TotalMilliseconds;

        var latentHist = new float[latentDim];
        if (promptLatent != null && promptLatentSteps > 0)
            Array.Copy(promptLatent, (promptLatentSteps - 1) * latentDim, latentHist, 0, latentDim);

        var tcs = new TaskCompletionSource<MingSynthesisResult>(TaskCreationOptions.RunContinuationsAsynchronously);
        var job = new PreparedJob
        {
            Options = options,
            Embeds = embeds,
            PromptTokens = tPrompt,
            PromptLatentSteps = promptLatentSteps,
            InitialLatentHistory = latentHist,
            Rng = rng,
            MinSteps = minSteps,
            MaxSteps = maxSteps,
            StopThreshold = stopTh,
            OnAudioChunk = onAudioChunk,
            StreamChunkLatents = streamChunkLatents,
            CondMs = condMs,
            SwTotal = swTotal,
            Ct = ct,
            Tcs = tcs,
        };

        _pending.Enqueue(job);
        _wake.Set();
        return tcs.Task;
    }

    private void RunVaeLoop()
    {
        foreach (var work in _vaeWork.GetConsumingEnumerable())
        {
            try { work(); }
            catch (Exception e) { Console.Error.WriteLine($"MingBatchScheduler VAE error: {e}"); }
        }
    }

    private AudioVaeStreamSession AcquireStreamSession(int minCap)
    {
        if (_streamSessionPool.TryTake(out var sess))
        {
            sess.Reset();
            return sess;
        }
        lock (_auxLock)
        {
            var created = _auxDecoder.CreateStreamSession(Math.Max(300, minCap));
            created.Reset();
            return created;
        }
    }

    private void RunMainLoop()
    {
        var slots = new ActiveSlot?[MaxBatch];
        int activeCount = 0;
        int hiddenSize = _backbone.HiddenSize;
        int latentDim = _shared.Config.Tts.LatentDim;
        var sw = new Stopwatch();
        var activeIdx = new List<int>(MaxBatch);
        var flowGroups = new Dictionary<FlowGroupKey, List<int>>();
        float[] sdeNoiseScratch = Array.Empty<float>();

        while (!_stopping)
        {
            // 1. Sleep cleanly when idle
            if (activeCount == 0 && _pending.IsEmpty)
            {
                _wake.WaitOne(50);
                continue;
            }

            // 2. Admit pending requests into free slots (in-place, zero copy!)
            while (activeCount < MaxBatch && _pending.TryDequeue(out var job))
            {
                if (job.Ct.IsCancellationRequested)
                {
                    job.Tcs.TrySetCanceled(job.Ct);
                    continue;
                }
                int freeSlot = -1;
                for (int i = 0; i < MaxBatch; i++)
                {
                    if (slots[i] == null) { freeSlot = i; break; }
                }
                if (freeSlot < 0) { _pending.Enqueue(job); break; }

                try
                {
                    sw.Restart();
                    var (h0, s0) = _backbone.PrefillSlot(freeSlot, job.Embeds, job.PromptTokens);
                    double preMs = sw.Elapsed.TotalMilliseconds;

                    var act = new ActiveSlot
                    {
                        Job = job,
                        Hidden = h0,
                        StopLogits = s0,
                        LatentHistory = job.InitialLatentHistory,
                        Generated = new List<float[]>(Math.Min(job.MaxSteps, 128)),
                        StopProbs = new List<float>(Math.Min(job.MaxSteps, 128)),
                        CurPos = job.PromptTokens,
                        PrefillMs = preMs,
                    };
                    if (job.OnAudioChunk != null)
                    {
                        act.StreamedPcm = new List<float>(job.MaxSteps * _shared.Config.Audio.PadAlignSamples);
                        act.PendingVaeLatents = new List<float[]>(job.StreamChunkLatents);
                        job.StreamSession = AcquireStreamSession(job.MaxSteps + 8);
                    }
                    slots[freeSlot] = act;
                    activeCount++;
                }
                catch (Exception ex)
                {
                    job.Tcs.TrySetException(ex);
                }
            }

            if (activeCount == 0) continue;

            // 3. Compact slots only when queue is empty and compaction shrinks the static graph bucket
            CompactIfSmallerBucket(slots, activeCount);

            int highest = HighestActive(slots);
            int bucketB = NextBucket(highest + 1);

            // 4. Batched Flow-DiT step across all active slots
            activeIdx.Clear();
            flowGroups.Clear();
            for (int i = 0; i <= highest; i++)
            {
                var sl = slots[i];
                if (sl == null) continue;
                activeIdx.Add(i);
                var opt = sl.Job.Options;
                bool sde = opt.Temperature > 0f && opt.Sigma > 0f;
                var fk = new FlowGroupKey(
                    opt.FlowSteps,
                    BitConverter.SingleToInt32Bits(opt.CfgScale),
                    sde,
                    sde ? BitConverter.SingleToInt32Bits(opt.Sigma) : 0,
                    sde ? BitConverter.SingleToInt32Bits(opt.Temperature) : 0);
                if (!flowGroups.TryGetValue(fk, out var list))
                {
                    list = new List<int>(MaxBatch);
                    flowGroups[fk] = list;
                }
                list.Add(i);
            }

            // Fast path: all active slots share the same Flow parameters (single fused static graph!)
            if (flowGroups.Count == 1)
            {
                var firstSlot = slots[activeIdx[0]]!;
                var opt = firstSlot.Job.Options;
                bool sde = opt.Temperature > 0f && opt.Sigma > 0f;
                int steps = opt.FlowSteps;

                ReadOnlySpan<float> noiseSpan = default;
                if (sde)
                {
                    int need = steps * bucketB * latentDim;
                    if (sdeNoiseScratch.Length < need) sdeNoiseScratch = new float[need];
                    Array.Clear(sdeNoiseScratch, 0, need);
                }

                for (int i = 0; i < bucketB; i++)
                {
                    var sl = slots[i];
                    if (sl != null)
                    {
                        Array.Copy(sl.Hidden, 0, _condBuf, i * hiddenSize, hiddenSize);
                        Array.Copy(sl.LatentHistory, 0, _histBuf, i * latentDim, latentDim);
                        sl.Job.Rng.FillNormal(_y0Buf.AsSpan(i * latentDim, latentDim));
                        if (sde)
                        {
                            for (int s = 0; s < steps; s++)
                                sl.Job.Rng.FillNormal(sdeNoiseScratch.AsSpan((s * bucketB + i) * latentDim, latentDim));
                        }
                    }
                    else
                    {
                        Array.Clear(_condBuf, i * hiddenSize, hiddenSize);
                        Array.Clear(_histBuf, i * latentDim, latentDim);
                        Array.Clear(_y0Buf, i * latentDim, latentDim);
                    }
                }
                if (sde) noiseSpan = sdeNoiseScratch.AsSpan(0, steps * bucketB * latentDim);

                sw.Restart();
                _flow.SampleBatch(
                    bucketB,
                    _condBuf.AsSpan(0, bucketB * hiddenSize),
                    _histBuf.AsSpan(0, bucketB * latentDim),
                    _y0Buf.AsSpan(0, bucketB * latentDim),
                    _sampledBuf.AsSpan(0, bucketB * latentDim),
                    noiseSpan,
                    steps: steps,
                    cfgScale: opt.CfgScale,
                    sigma: opt.Sigma,
                    temperature: opt.Temperature);
                double flowMs = sw.Elapsed.TotalMilliseconds;
                foreach (int i in activeIdx) slots[i]!.FlowMs += flowMs;
            }
            else
            {
                // Mixed Flow parameters: batch each parameter group independently
                var gCond = new float[MaxBatch * hiddenSize];
                var gHist = new float[MaxBatch * latentDim];
                var gY0 = new float[MaxBatch * latentDim];
                var gOut = new float[MaxBatch * latentDim];

                foreach (var (fk, members) in flowGroups)
                {
                    int gb = NextBucket(members.Count);
                    var opt = slots[members[0]]!.Job.Options;
                    bool sde = fk.Sde;
                    int steps = fk.Steps;
                    ReadOnlySpan<float> noiseSpan = default;
                    if (sde)
                    {
                        int need = steps * gb * latentDim;
                        if (sdeNoiseScratch.Length < need) sdeNoiseScratch = new float[need];
                        Array.Clear(sdeNoiseScratch, 0, need);
                    }
                    Array.Clear(gCond, 0, gb * hiddenSize);
                    Array.Clear(gHist, 0, gb * latentDim);
                    Array.Clear(gY0, 0, gb * latentDim);
                    for (int m = 0; m < members.Count; m++)
                    {
                        var sl = slots[members[m]]!;
                        Array.Copy(sl.Hidden, 0, gCond, m * hiddenSize, hiddenSize);
                        Array.Copy(sl.LatentHistory, 0, gHist, m * latentDim, latentDim);
                        sl.Job.Rng.FillNormal(gY0.AsSpan(m * latentDim, latentDim));
                        if (sde)
                        {
                            for (int s = 0; s < steps; s++)
                                sl.Job.Rng.FillNormal(sdeNoiseScratch.AsSpan((s * gb + m) * latentDim, latentDim));
                        }
                    }
                    if (sde) noiseSpan = sdeNoiseScratch.AsSpan(0, steps * gb * latentDim);
                    sw.Restart();
                    _flow.SampleBatch(
                        gb,
                        gCond.AsSpan(0, gb * hiddenSize),
                        gHist.AsSpan(0, gb * latentDim),
                        gY0.AsSpan(0, gb * latentDim),
                        gOut.AsSpan(0, gb * latentDim),
                        noiseSpan,
                        steps: steps,
                        cfgScale: opt.CfgScale,
                        sigma: opt.Sigma,
                        temperature: opt.Temperature);
                    double flowMs = sw.Elapsed.TotalMilliseconds;
                    for (int m = 0; m < members.Count; m++)
                    {
                        int slotIdx = members[m];
                        Array.Copy(gOut, m * latentDim, _sampledBuf, slotIdx * latentDim, latentDim);
                        slots[slotIdx]!.FlowMs += flowMs;
                    }
                }
            }

            // 5. Stop check + async AudioVAE streaming/finalization
            foreach (int i in activeIdx)
            {
                var sl = slots[i]!;
                var sampled = new float[latentDim];
                Array.Copy(_sampledBuf, i * latentDim, sampled, 0, latentDim);
                sl.Generated.Add(sampled);
                sl.LatentHistory = sampled;

                double s0 = sl.StopLogits[0], s1 = sl.StopLogits[1];
                double sm = Math.Max(s0, s1);
                double e0 = Math.Exp(s0 - sm), e1 = Math.Exp(s1 - sm);
                float sp = (float)(e1 / (e0 + e1));
                sl.StopProbs.Add(sp);

                int stepDone = sl.Generated.Count;
                bool hitStop = stepDone >= sl.Job.MinSteps && sp > sl.Job.StopThreshold;
                if (hitStop) sl.Stopped = true;
                bool shouldStop = hitStop
                                  || stepDone >= sl.Job.MaxSteps
                                  || sl.CurPos >= MaxCtx
                                  || sl.Job.Ct.IsCancellationRequested
                                  || sl.AbortedByCaller;

                if (sl.Job.OnAudioChunk != null)
                {
                    sl.PendingVaeLatents!.Add(sampled);
                    bool flushNow = shouldStop || (stepDone % sl.Job.StreamChunkLatents == 0);
                    if (flushNow)
                    {
                        var capturedSlot = sl;
                        var batchLatents = sl.PendingVaeLatents.ToArray();
                        sl.PendingVaeLatents.Clear();
                        bool capturedFinal = shouldStop;
                        _vaeWork.Add(() => ProcessStreamingChunk(capturedSlot, batchLatents, capturedFinal));
                    }
                }

                if (shouldStop)
                {
                    slots[i] = null;
                    activeCount--;
                    if (sl.Job.OnAudioChunk == null)
                    {
                        var capturedSlot = sl;
                        _vaeWork.Add(() => FinalizeNonStreaming(capturedSlot));
                    }
                }
            }

            if (activeCount == 0) continue;

            // Compact surviving slots if queue is empty and we can drop to a smaller decode bucket
            CompactIfSmallerBucket(slots, activeCount);

            // 6. Batched Aggregator + Batched Backbone Decode for all surviving slots
            int highestSurv = HighestActive(slots);
            int decB = NextBucket(highestSurv + 1);

            for (int i = 0; i < decB; i++)
            {
                var sl = slots[i];
                if (sl != null)
                {
                    Array.Copy(sl.LatentHistory, 0, _sampledBuf, i * latentDim, latentDim);
                    _posBuf[i] = sl.CurPos;
                }
                else
                {
                    Array.Clear(_sampledBuf, i * latentDim, latentDim);
                    _posBuf[i] = 0;
                }
            }

            sw.Restart();
            _aggregator.RunBatchStatic(_sampledBuf.AsSpan(0, decB * latentDim), decB, _embedsBuf.AsSpan(0, decB * hiddenSize));
            double aggMs = sw.Elapsed.TotalMilliseconds;

            sw.Restart();
            _backbone.DecodeBatch(
                decB,
                _embedsBuf.AsSpan(0, decB * hiddenSize),
                _posBuf.AsSpan(0, decB),
                _hiddenBuf.AsSpan(0, decB * hiddenSize),
                _stopBuf.AsSpan(0, decB * 2));
            double bbMs = sw.Elapsed.TotalMilliseconds;

            for (int i = 0; i <= highestSurv; i++)
            {
                var sl = slots[i];
                if (sl == null) continue;
                Array.Copy(_hiddenBuf, i * hiddenSize, sl.Hidden, 0, hiddenSize);
                sl.StopLogits[0] = _stopBuf[i * 2];
                sl.StopLogits[1] = _stopBuf[i * 2 + 1];
                sl.CurPos++;
                sl.AggMs += aggMs;
                sl.BbDecMs += bbMs;
            }
        }

        // Drain / cancel remaining active slots on shutdown
        for (int i = 0; i < MaxBatch; i++)
        {
            if (slots[i] != null)
            {
                slots[i]!.Job.Tcs.TrySetCanceled();
                slots[i] = null;
            }
        }
        while (_pending.TryDequeue(out var j)) j.Tcs.TrySetCanceled();
    }

    private void ProcessStreamingChunk(ActiveSlot sl, float[][] latents, bool isFinal)
    {
        try
        {
            var sess = sl.Job.StreamSession!;
            var sw = Stopwatch.StartNew();
            float[] chunk = Array.Empty<float>();
            if (!sl.AbortedByCaller)
            {
                lock (_auxLock)
                {
                    for (int k = 0; k < latents.Length; k++)
                        sess.PushLatent(latents[k]);
                    chunk = sess.FlushAvailable(isFinal: isFinal);
                }
            }
            sl.VaeMs += sw.Elapsed.TotalMilliseconds;

            if (chunk.Length > 0 && !sl.AbortedByCaller)
            {
                sl.StreamedPcm!.AddRange(chunk);
                if (!sl.Job.OnAudioChunk!(chunk))
                    sl.AbortedByCaller = true;
            }

            if (isFinal)
            {
                _streamSessionPool.Add(sess);
                sl.Job.StreamSession = null;
                CompleteSlot(sl, sl.StreamedPcm!.ToArray());
            }
        }
        catch (Exception ex)
        {
            if (sl.Job.StreamSession != null)
            {
                _streamSessionPool.Add(sl.Job.StreamSession);
                sl.Job.StreamSession = null;
            }
            sl.Job.Tcs.TrySetException(ex);
        }
    }

    private void FinalizeNonStreaming(ActiveSlot sl)
    {
        try
        {
            int nSteps = sl.Generated.Count;
            int latentDim = _shared.Config.Tts.LatentDim;
            var latentsFlat = new float[nSteps * latentDim];
            for (int k = 0; k < nSteps; k++)
                Array.Copy(sl.Generated[k], 0, latentsFlat, k * latentDim, latentDim);

            var sw = Stopwatch.StartNew();
            float[] waveform;
            lock (_auxLock)
            {
                waveform = _auxDecoder.Decode(latentsFlat, nSteps);
            }
            sl.VaeMs = sw.Elapsed.TotalMilliseconds;
            CompleteSlot(sl, waveform, latentsFlat);
        }
        catch (Exception ex)
        {
            sl.Job.Tcs.TrySetException(ex);
        }
    }

    private void CompleteSlot(ActiveSlot sl, float[] waveform, float[]? prebuiltLatentsFlat = null)
    {
        int nSteps = sl.Generated.Count;
        int latentDim = _shared.Config.Tts.LatentDim;
        var latentsFlat = prebuiltLatentsFlat;
        if (latentsFlat == null)
        {
            latentsFlat = new float[nSteps * latentDim];
            for (int k = 0; k < nSteps; k++)
                Array.Copy(sl.Generated[k], 0, latentsFlat, k * latentDim, latentDim);
        }
        var res = new MingSynthesisResult
        {
            Waveform = waveform,
            SampleRate = SampleRate,
            Latents = latentsFlat,
            LatentSteps = nSteps,
            StopProbs = sl.StopProbs.ToArray(),
            Stopped = sl.Stopped,
            PromptTokens = sl.Job.PromptTokens,
            PromptLatentSteps = sl.Job.PromptLatentSteps,
            TimingsMs = new MingTimingsMs
            {
                CondEnc = sl.Job.CondMs,
                Prefill = sl.PrefillMs,
                BackboneDecode = sl.BbDecMs,
                FlowDiT = sl.FlowMs,
                Aggregator = sl.AggMs,
                AudioVaeDec = sl.VaeMs,
                Total = sl.Job.SwTotal.Elapsed.TotalMilliseconds,
            },
        };
        sl.Job.Tcs.TrySetResult(res);
    }

    private int HighestActive(ActiveSlot?[] slots)
    {
        for (int i = MaxBatch - 1; i >= 0; i--)
            if (slots[i] != null) return i;
        return -1;
    }

    private void CompactIfSmallerBucket(ActiveSlot?[] slots, int activeCount)
    {
        if (activeCount <= 0 || !_pending.IsEmpty) return;
        int targetB = NextBucket(activeCount);
        int highest = HighestActive(slots);
        if (NextBucket(highest + 1) <= targetB) return;

        int lo = 0, hi = highest;
        while (hi >= targetB)
        {
            while (hi >= targetB && slots[hi] == null) hi--;
            if (hi < targetB) break;
            while (lo < hi && slots[lo] != null) lo++;
            if (lo >= hi) break;
            _backbone.CopySlot(hi, lo);
            slots[lo] = slots[hi];
            slots[hi] = null;
            hi--;
            lo++;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _stopping = true;
        _wake.Set();
        _loopThread.Join(TimeSpan.FromSeconds(5));
        _vaeWork.CompleteAdding();
        _vaeThread.Join(TimeSpan.FromSeconds(5));

        while (_streamSessionPool.TryTake(out var s)) s.Dispose();
        _vaeWork.Dispose();
        _wake.Dispose();
        _backbone.Dispose();
        _flow.Dispose();
        _aggregator.Dispose();
        _auxEmbedRunner.Dispose();
        _auxAggregator.Dispose();
        _mainStream.Dispose();
        _auxStream.Dispose();
    }
}
