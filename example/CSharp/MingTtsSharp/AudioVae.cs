using System;
using System.Collections.Generic;
using VulkanTorch;

namespace MingTts;

internal static class AudioVaeCommon
{
    /// <summary>F16 causal + sliding-window mask <c>[seqLen, seqLen]</c>: 0 for <c>r - window &lt; c &lt;= r</c>, else -inf.</summary>
    internal static (Memory mem, Tensor tensor) MakeSlidingWindowMaskF16(Device gpu, int seqLen, int window)
    {
        var bits = new ushort[(long)seqLen * seqLen];
        for (int r = 0; r < seqLen; r++)
        {
            long rowOff = (long)r * seqLen;
            int minC = Math.Max(0, r - window + 1);
            for (int c = 0; c < minC; c++) bits[rowOff + c] = 0xFC00;
            for (int c = r + 1; c < seqLen; c++) bits[rowOff + c] = 0xFC00;
        }
        var raw = new byte[bits.Length * sizeof(ushort)];
        Buffer.BlockCopy(bits, 0, raw, 0, raw.Length);
        var mem = new Memory(gpu, (ulong)raw.Length);
        var t = mem.Tensor(new long[] { seqLen, seqLen }, Ops.F16, raw);
        return (mem, t);
    }

    internal static Tensor Qwen2Stack(
        Tensor x,
        Tensor pos,
        Tensor maskF16,
        IReadOnlyDictionary<string, Tensor> w,
        string prefix,
        Qwen2BackboneConfig cfg,
        int numLayers,
        int tLen)
    {
        int hidden = cfg.HiddenSize;
        int nH = cfg.NumAttentionHeads;
        int nKv = cfg.NumKeyValueHeads;
        int hd = cfg.HeadDim;
        float eps = cfg.RmsNormEps;
        float theta = cfg.RopeTheta;
        float scale = 1f / MathF.Sqrt(hd);

        for (int i = 0; i < numLayers; i++)
        {
            string lp = $"{prefix}.layers.{i}";
            var h = Ops.Mul(Ops.RmsNorm(x, eps), w[$"{lp}.input_layernorm.weight"]);

            var q = Ops.Add(Ops.Linear(h, w[$"{lp}.self_attn.q_proj.weight"]), w[$"{lp}.self_attn.q_proj.bias"]);
            var k = Ops.Add(Ops.Linear(h, w[$"{lp}.self_attn.k_proj.weight"]), w[$"{lp}.self_attn.k_proj.bias"]);
            var v = Ops.Add(Ops.Linear(h, w[$"{lp}.self_attn.v_proj.weight"]), w[$"{lp}.self_attn.v_proj.bias"]);

            // NeoX RoPE (mode=2, theta=1e6)
            q = Ops.Rope(Ops.Reshape(q, new long[] { 1, tLen, nH, hd }), pos, hd, mode: 2, nCtxOrig: 0, freqBase: theta);
            k = Ops.Rope(Ops.Reshape(k, new long[] { 1, tLen, nKv, hd }), pos, hd, mode: 2, nCtxOrig: 0, freqBase: theta);
            v = Ops.Reshape(v, new long[] { 1, tLen, nKv, hd });

            var qf = Ops.Contiguous(Ops.PermutePt(q, 0, 2, 1, 3));
            var kf = Ops.Cast(Ops.Contiguous(Ops.PermutePt(k, 0, 2, 1, 3)), Ops.F16);
            var vf = Ops.Cast(Ops.Contiguous(Ops.PermutePt(v, 0, 2, 1, 3)), Ops.F16);

            var attn = Ops.FlashAttn(qf, kf, vf, maskF16, scale);
            attn = Ops.Reshape(Ops.Contiguous(attn), new long[] { tLen, hidden });
            attn = Ops.Linear(attn, w[$"{lp}.self_attn.o_proj.weight"]);
            x = Ops.Add(x, attn);

            var h2 = Ops.Mul(Ops.RmsNorm(x, eps), w[$"{lp}.post_attention_layernorm.weight"]);
            var gate = Ops.Silu(Ops.Linear(h2, w[$"{lp}.mlp.gate_proj.weight"]));
            var up = Ops.Linear(h2, w[$"{lp}.mlp.up_proj.weight"]);
            var mlpOut = Ops.Linear(Ops.Mul(gate, up), w[$"{lp}.mlp.down_proj.weight"]);
            x = Ops.Add(x, mlpOut);
        }

        return Ops.Mul(Ops.RmsNorm(x, eps), w[$"{prefix}.norm.weight"]);
    }

    internal static int[] Arange(int n)
    {
        var a = new int[n];
        for (int i = 0; i < n; i++) a[i] = i;
        return a;
    }
}

/// <summary>44.1 kHz AudioVAE Decoder on VulkanTorch (24L Qwen2 SW=64 + 3528-pt ISTFT).</summary>
public sealed class AudioVaeDecoderRunner
{
    private readonly IExecutionContext _exec;
    private readonly Device _gpu;
    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private readonly AudioConfig _cfg;
    private readonly float[] _istftWindow;

    public AudioVaeDecoderRunner(IExecutionContext exec, IReadOnlyDictionary<string, Tensor> weights,
                                 AudioConfig cfg, float[] istftWindow)
    {
        _exec = exec;
        _gpu = exec.Gpu();
        _w = weights;
        _cfg = cfg;
        _istftWindow = istftWindow;
    }

    /// <summary>Decode flat <c>[tLat, 64]</c> latents into 44.1 kHz mono float32 waveform.</summary>
    public float[] Decode(float[] latentsFlat, int tLat)
    {
        var bb = _cfg.DecBackbone;
        int latentDim = _cfg.DecLatentDim;
        int hidden = bb.HiddenSize;
        int hop = _cfg.DecOutputDim;
        int nFft = hop * 4;

        // Step 1: fc1 (64 -> 896) on GPU
        float[] h1;
        using (var g1 = new Graph(_exec, _gpu))
        {
            g1.Enter();
            var zIn = g1.Input(new long[] { tLat, latentDim }, latentsFlat);
            var h = Ops.Add(Ops.Linear(zIn, _w["audio.decoder.fc1.weight"]), _w["audio.decoder.fc1.bias"]);
            h.MarkOutput();
            g1.Exit();
            g1.SetMatmulF32Acc(true);
            g1.AllocStatic();
            g1.ComputeStatic();
            h1 = h.ToFloats(g1);
        }

        // Step 2: 4x linear upsample (align_corners=False)
        float[] hUp = _cfg.PatchSize != -1
            ? Dsp.LinearUpsample1d(h1, tLat, hidden, _cfg.PatchSize)
            : h1;
        int tUp = hUp.Length / hidden;

        // Step 3: 24L Qwen2 (SW=64) + ISTFTHead linear projection on GPU
        float[] specPred;
        var (maskMem, maskT) = AudioVaeCommon.MakeSlidingWindowMaskF16(_gpu, tUp, bb.SlidingWindow);
        using (maskMem)
        using (var g2 = new Graph(_exec, _gpu, 16384))
        {
            g2.Enter();
            var xIn = g2.Input(new long[] { tUp, hidden }, hUp);
            var pos = g2.InputI32(new long[] { tUp }, AudioVaeCommon.Arange(tUp));
            var x = AudioVaeCommon.Qwen2Stack(xIn, pos, maskT, _w, "audio.decoder.decoder", bb, bb.NumHiddenLayers, tUp);
            var sp = Ops.Add(Ops.Linear(x, _w["audio.decoder.head.out.weight"]), _w["audio.decoder.head.out.bias"]);
            sp.MarkOutput();
            g2.Exit();
            g2.SetMatmulF32Acc(true);
            g2.AllocStatic();
            g2.ComputeStatic();
            specPred = sp.ToFloats(g2);
        }

        return Dsp.IstftSame(specPred, tUp, _istftWindow, nFft, hop);
    }

    /// <summary>Create a reusable incremental KV-cached streaming decoder session (100% exact vs batch Decode).</summary>
    public AudioVaeStreamSession CreateStreamSession(int maxLatents = 300)
        => new(_exec, _gpu, _w, _cfg, _istftWindow, maxLatents);
}

/// <summary>
/// Exact incremental KV-cached streaming AudioVAE Decoder.
/// Accepts 64-dim latents as they are produced by the AR loop and emits finalized 44.1 kHz PCM chunks
/// with ~180-250 ms TTFA and zero window-boundary artifacts (numerically identical to batch Decode).
/// </summary>
public sealed class AudioVaeStreamSession : IDisposable
{
    private readonly IExecutionContext _exec;
    private readonly Device _gpu;
    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private readonly AudioConfig _cfg;
    private readonly float[] _istftWindow;
    private readonly double[] _winD;
    private readonly double[] _winSq;

    private readonly KvCache _kv;
    private readonly int _maxUp;
    private readonly int _hidden;
    private readonly int _hop;
    private readonly int _nFft;
    private readonly int _pad;

    // Static single-latent fc1 graph (64 -> 896)
    private readonly Graph _gFc1;
    private readonly Tensor _fc1In;
    private readonly Tensor _fc1Out;
    private readonly float[] _fc1Buf;

    // Single reusable static Qwen2 chunk graph (fixed t=16, lk=_maxUp) -> ZERO per-chunk
    // Memory/Graph allocations and ZERO Vulkan buffer_gen invalidations of main batch graphs!
    private const int ChunkFixedT = 16;
    private readonly Graph _gChunk;
    private readonly Tensor _chunkXIn;
    private readonly Tensor _chunkPosIn;
    private readonly Tensor _chunkMaskIn;
    private readonly Tensor _chunkOut;
    private readonly float[] _chunkXBuf;
    private readonly int[] _chunkPosBuf;
    private readonly float[] _chunkMaskBuf;
    private readonly float[] _chunkOutBuf;

    // Accumulated h1 frames [nLat, 896] and ISTFT overlap-add buffers
    private readonly List<float[]> _h1Frames = new();
    private double[] _yBuf;
    private double[] _winEnv;
    private int _upProcessed;
    private int _emittedSamples;

    internal AudioVaeStreamSession(
        IExecutionContext exec,
        Device gpu,
        IReadOnlyDictionary<string, Tensor> weights,
        AudioConfig cfg,
        float[] istftWindow,
        int maxLatents)
    {
        _exec = exec;
        _gpu = gpu;
        _w = weights;
        _cfg = cfg;
        _istftWindow = istftWindow;

        var bb = cfg.DecBackbone;
        _hidden = bb.HiddenSize;
        _hop = cfg.DecOutputDim;
        _nFft = _hop * 4;
        _pad = (_nFft - _hop) / 2;
        int ps = cfg.PatchSize > 0 ? cfg.PatchSize : 1;
        // Reserve last slot (_maxUp - 1) as scratch position for padded rows in _gChunk
        _maxUp = maxLatents * ps + 17;

        _winD = new double[_nFft];
        _winSq = new double[_nFft];
        for (int i = 0; i < _nFft; i++)
        {
            _winD[i] = istftWindow[i];
            _winSq[i] = _winD[i] * _winD[i];
        }

        _kv = new KvCache(gpu, bb.NumHiddenLayers, bb.NumKeyValueHeads, bb.HeadDim, _maxUp);

        _gFc1 = new Graph(exec, gpu);
        _gFc1.Enter();
        _fc1In = _gFc1.Input(new long[] { 1, cfg.DecLatentDim }, new float[cfg.DecLatentDim]);
        _fc1Out = Ops.Add(Ops.Linear(_fc1In, weights["audio.decoder.fc1.weight"]), weights["audio.decoder.fc1.bias"]);
        _fc1Out.MarkOutput();
        _gFc1.Exit();
        _gFc1.SetMatmulF32Acc(true);
        _gFc1.AllocStatic();
        _fc1Buf = new float[_hidden];

        int feat = _nFft + 2;
        _chunkXBuf = new float[ChunkFixedT * _hidden];
        _chunkPosBuf = new int[ChunkFixedT];
        _chunkMaskBuf = new float[ChunkFixedT * _maxUp];
        _chunkOutBuf = new float[ChunkFixedT * feat];
        (_gChunk, _chunkXIn, _chunkPosIn, _chunkMaskIn, _chunkOut) = BuildStaticChunkGraph();
        _gChunk.AllocStatic();

        int initSamples = _maxUp * _hop + _nFft;
        _yBuf = new double[initSamples];
        _winEnv = new double[initSamples];
    }

    public void Reset()
    {
        _h1Frames.Clear();
        int used = Math.Min(_yBuf.Length, _upProcessed * _hop + _nFft);
        if (used > 0)
        {
            Array.Clear(_yBuf, 0, used);
            Array.Clear(_winEnv, 0, used);
        }
        _upProcessed = 0;
        _emittedSamples = 0;
    }

    /// <summary>Push one new 64-dim latent frame from the AR loop (runs tiny fc1 on GPU).</summary>
    public void PushLatent(ReadOnlySpan<float> latent64)
    {
        _gFc1.UploadInput(_fc1In, latent64);
        _gFc1.ComputeStatic();
        _fc1Out.ReadInto(_gFc1, _fc1Buf);
        var copy = new float[_hidden];
        Array.Copy(_fc1Buf, copy, _hidden);
        _h1Frames.Add(copy);
    }

    /// <summary>
    /// Run incremental 24L Qwen2 + ISTFT on any newly ready upsampled frames and return newly finalized PCM samples.
    /// Pass <paramref name="isFinal"/>=true after the last latent to flush the trailing edge.
    /// </summary>
    public float[] FlushAvailable(bool isFinal)
    {
        int nLat = _h1Frames.Count;
        if (nLat == 0) return Array.Empty<float>();

        int ps = _cfg.PatchSize;
        int readyUp = ps == -1
            ? nLat
            : (isFinal ? nLat * ps : Math.Max(0, nLat * ps - (ps / 2)));

        int tNew = readyUp - _upProcessed;
        if (tNew > 0)
        {
            if (_upProcessed + tNew > _maxUp)
                throw new InvalidOperationException($"AudioVaeStreamSession exceeded maxUp={_maxUp}");

            // 1. Exact incremental LinearUpsample1d for upsampled indices [_upProcessed .. readyUp)
            var hUp = new float[tNew * _hidden];
            if (ps == -1)
            {
                for (int k = 0; k < tNew; k++)
                    Array.Copy(_h1Frames[_upProcessed + k], 0, hUp, k * _hidden, _hidden);
            }
            else
            {
                float invScale = 1f / ps;
                for (int k = 0; k < tNew; k++)
                {
                    int o = _upProcessed + k;
                    float coord = (o + 0.5f) * invScale - 0.5f;
                    if (coord < 0f) coord = 0f;
                    else if (coord > nLat - 1) coord = nLat - 1;
                    int i0 = (int)MathF.Floor(coord);
                    int i1 = Math.Min(i0 + 1, nLat - 1);
                    float w1 = coord - i0;
                    float w0 = 1f - w1;
                    var f0 = _h1Frames[i0];
                    var f1 = _h1Frames[i1];
                    int dst = k * _hidden;
                    for (int c = 0; c < _hidden; c++)
                        hUp[dst + c] = w0 * f0[c] + w1 * f1[c];
                }
            }

            // 2. Incremental 24L Qwen2 (SW=64, KV-cached) + ISTFTHead linear on GPU
            var specNew = RunQwen2Chunk(hUp, _upProcessed, tNew);

            // 3. Incremental ISTFT overlap-add into _yBuf / _winEnv
            int needBuf = (_upProcessed + tNew - 1) * _hop + _nFft;
            if (needBuf > _yBuf.Length)
            {
                Array.Resize(ref _yBuf, needBuf + 65536);
                Array.Resize(ref _winEnv, needBuf + 65536);
            }

            int feat = _nFft + 2;
            int half = feat / 2;
            var sRe = new double[half];
            var sIm = new double[half];
            int mFft = 1;
            while (mFft < 2 * _nFft - 1) mFft <<= 1;
            var wRe = new double[mFft];
            var wIm = new double[mFft];
            var frame = new double[_nFft];

            for (int k = 0; k < tNew; k++)
            {
                int row = k * feat;
                for (int b = 0; b < half; b++)
                {
                    double mag = Math.Min(Math.Exp(specNew[row + b]), 100.0);
                    double ph = specNew[row + half + b];
                    sRe[b] = mag * Math.Cos(ph);
                    sIm[b] = mag * Math.Sin(ph);
                }
                Dsp.Irfft(sRe, sIm, _nFft, frame, wRe, wIm);
                int s = (_upProcessed + k) * _hop;
                for (int i = 0; i < _nFft; i++)
                {
                    _yBuf[s + i] += frame[i] * _winD[i];
                    _winEnv[s + i] += _winSq[i];
                }
            }

            _upProcessed += tNew;
        }

        // 4. Emit newly finalized PCM samples
        int targetSamples = isFinal
            ? _upProcessed * _hop
            : Math.Max(0, _upProcessed * _hop - _pad);

        int emitCount = targetSamples - _emittedSamples;
        if (emitCount <= 0) return Array.Empty<float>();

        var pcm = new float[emitCount];
        for (int i = 0; i < emitCount; i++)
        {
            int rawIdx = _pad + _emittedSamples + i;
            pcm[i] = (float)(_yBuf[rawIdx] / _winEnv[rawIdx]);
        }
        _emittedSamples += emitCount;
        return pcm;
    }

    private (Graph g, Tensor xIn, Tensor posIn, Tensor maskIn, Tensor spOut) BuildStaticChunkGraph()
    {
        var bb = _cfg.DecBackbone;
        int nH = bb.NumAttentionHeads;
        int nKv = bb.NumKeyValueHeads;
        int hd = bb.HeadDim;
        float eps = bb.RmsNormEps;
        float theta = bb.RopeTheta;
        float scale = 1f / MathF.Sqrt(hd);

        var g = new Graph(_exec, _gpu, 16384);
        g.Enter();
        var xIn = g.Input(new long[] { ChunkFixedT, _hidden }, new float[ChunkFixedT * _hidden]);
        var posIn = g.InputI32(new long[] { ChunkFixedT }, new int[ChunkFixedT]);
        var maskIn = g.Input(new long[] { ChunkFixedT, _maxUp }, new float[ChunkFixedT * _maxUp]);
        var maskF16 = Ops.Cast(maskIn, Ops.F16);

        var x = xIn;
        for (int i = 0; i < bb.NumHiddenLayers; i++)
        {
            string lp = $"audio.decoder.decoder.layers.{i}";
            var h = Ops.Mul(Ops.RmsNorm(x, eps), _w[$"{lp}.input_layernorm.weight"]);

            var q = Ops.Add(Ops.Linear(h, _w[$"{lp}.self_attn.q_proj.weight"]), _w[$"{lp}.self_attn.q_proj.bias"]);
            var k = Ops.Add(Ops.Linear(h, _w[$"{lp}.self_attn.k_proj.weight"]), _w[$"{lp}.self_attn.k_proj.bias"]);
            var v = Ops.Add(Ops.Linear(h, _w[$"{lp}.self_attn.v_proj.weight"]), _w[$"{lp}.self_attn.v_proj.bias"]);

            q = Ops.Rope(Ops.Reshape(q, new long[] { 1, ChunkFixedT, nH, hd }), posIn, hd, mode: 2, nCtxOrig: 0, freqBase: theta);
            k = Ops.Rope(Ops.Reshape(k, new long[] { 1, ChunkFixedT, nKv, hd }), posIn, hd, mode: 2, nCtxOrig: 0, freqBase: theta);
            v = Ops.Reshape(v, new long[] { 1, ChunkFixedT, nKv, hd });

            var qf = Ops.Contiguous(Ops.PermutePt(q, 0, 2, 1, 3));
            var kf = Ops.Contiguous(Ops.PermutePt(k, 0, 2, 1, 3));
            var vf = Ops.Contiguous(Ops.PermutePt(v, 0, 2, 1, 3));

            var (kw, vw) = _kv.WriteView(i);
            var kWritten = Ops.SetRows(kw, kf, posIn);
            var vWritten = Ops.SetRows(vw, vf, posIn);

            var attn = Ops.FlashAttn(qf, kWritten, vWritten, maskF16, scale);
            attn = Ops.Reshape(Ops.Contiguous(attn), new long[] { ChunkFixedT, _hidden });
            attn = Ops.Linear(attn, _w[$"{lp}.self_attn.o_proj.weight"]);
            x = Ops.Add(x, attn);

            var h2 = Ops.Mul(Ops.RmsNorm(x, eps), _w[$"{lp}.post_attention_layernorm.weight"]);
            var gate = Ops.Silu(Ops.Linear(h2, _w[$"{lp}.mlp.gate_proj.weight"]));
            var up = Ops.Linear(h2, _w[$"{lp}.mlp.up_proj.weight"]);
            var mlpOut = Ops.Linear(Ops.Mul(gate, up), _w[$"{lp}.mlp.down_proj.weight"]);
            x = Ops.Add(x, mlpOut);
        }

        x = Ops.Mul(Ops.RmsNorm(x, eps), _w["audio.decoder.decoder.norm.weight"]);
        var sp = Ops.Add(Ops.Linear(x, _w["audio.decoder.head.out.weight"]), _w["audio.decoder.head.out.bias"]);
        sp.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(true);
        return (g, xIn, posIn, maskIn, sp);
    }

    private float[] RunQwen2Chunk(float[] hUp, int nPast, int tNew)
    {
        int feat = _nFft + 2;
        int sw = _cfg.DecBackbone.SlidingWindow;
        int scratchPos = _maxUp - 1;
        var result = new float[tNew * feat];

        int done = 0;
        while (done < tNew)
        {
            int curT = Math.Min(ChunkFixedT, tNew - done);
            int curPast = nPast + done;
            if (curPast + curT > scratchPos)
                throw new InvalidOperationException($"AudioVaeStreamSession exceeded capacity ({scratchPos})");

            Array.Clear(_chunkXBuf, 0, _chunkXBuf.Length);
            Array.Copy(hUp, done * _hidden, _chunkXBuf, 0, curT * _hidden);

            Array.Fill(_chunkMaskBuf, float.NegativeInfinity);
            for (int r = 0; r < ChunkFixedT; r++)
            {
                int rowOff = r * _maxUp;
                if (r < curT)
                {
                    int absQ = curPast + r;
                    _chunkPosBuf[r] = absQ;
                    int kStart = Math.Max(0, absQ - sw + 1);
                    for (int k = kStart; k <= absQ; k++)
                        _chunkMaskBuf[rowOff + k] = 0f;
                }
                else
                {
                    _chunkPosBuf[r] = scratchPos;
                    _chunkMaskBuf[rowOff] = 0f;
                }
            }

            _gChunk.UploadInput(_chunkXIn, _chunkXBuf);
            _gChunk.SetInput(_chunkPosIn, _chunkPosBuf);
            _gChunk.UploadInput(_chunkMaskIn, _chunkMaskBuf);
            _gChunk.ComputeStatic();
            _chunkOut.ReadInto(_gChunk, _chunkOutBuf);

            Array.Copy(_chunkOutBuf, 0, result, done * feat, curT * feat);
            done += curT;
        }
        return result;
    }

    public void Dispose()
    {
        _gChunk.Dispose();
        _gFc1.Dispose();
        _kv.Dispose();
    }
}

/// <summary>44.1 kHz AudioVAE Encoder on VulkanTorch (24L + 4L Qwen2 SW=64) for zero-shot cloning.</summary>
public sealed class AudioVaeEncoderRunner
{
    private readonly IExecutionContext _exec;
    private readonly Device _gpu;
    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private readonly AudioConfig _cfg;
    private readonly float[] _clsEmbed;

    public AudioVaeEncoderRunner(IExecutionContext exec, IReadOnlyDictionary<string, Tensor> weights,
                                 AudioConfig cfg, float[] clsEmbed)
    {
        _exec = exec;
        _gpu = exec.Gpu();
        _w = weights;
        _cfg = cfg;
        _clsEmbed = clsEmbed;
    }

    public (float[] Mean, float[] Std, int NumLatents) EncodePosterior(float[] waveform44k)
    {
        var bb = _cfg.EncBackbone;
        int inputDim = _cfg.EncInputDim;
        int hop = _cfg.EncHopSize;
        int hidden = bb.HiddenSize;
        int latentDim = _cfg.EncLatentDim;

        int nFrames = (waveform44k.Length + hop - 1) / hop;
        int expectedLen = (nFrames - 1) * hop + inputDim;
        float[] frames;
        if (inputDim == hop && expectedLen == waveform44k.Length)
        {
            frames = waveform44k;
        }
        else if (inputDim == hop)
        {
            frames = new float[nFrames * inputDim];
            Array.Copy(waveform44k, frames, Math.Min(waveform44k.Length, frames.Length));
        }
        else
        {
            frames = new float[nFrames * inputDim];
            for (int i = 0; i < nFrames; i++)
            {
                int srcOff = i * hop;
                int copyLen = Math.Min(inputDim, Math.Max(0, waveform44k.Length - srcOff));
                if (copyLen > 0) Array.Copy(waveform44k, srcOff, frames, i * inputDim, copyLen);
            }
        }

        // Pass 1: fc1 -> fc2 -> 24L Qwen2 encoder
        float[] encOut;
        var (mask1Mem, mask1T) = AudioVaeCommon.MakeSlidingWindowMaskF16(_gpu, nFrames, bb.SlidingWindow);
        using (mask1Mem)
        using (var g1 = new Graph(_exec, _gpu, 16384))
        {
            g1.Enter();
            var fIn = g1.Input(new long[] { nFrames, inputDim }, frames);
            var pos1 = g1.InputI32(new long[] { nFrames }, AudioVaeCommon.Arange(nFrames));
            var x = Ops.Linear(fIn, _w["audio.encoder.fc1.weight"]);
            x = Ops.Add(Ops.Linear(x, _w["audio.encoder.fc2.weight"]), _w["audio.encoder.fc2.bias"]);
            x = AudioVaeCommon.Qwen2Stack(x, pos1, mask1T, _w, "audio.encoder.encoder", bb, bb.NumHiddenLayers, nFrames);
            x.MarkOutput();
            g1.Exit();
            g1.SetMatmulF32Acc(true);
            g1.AllocStatic();
            g1.ComputeStatic();
            encOut = x.ToFloats(g1);
        }

        // Pass 2: pad_patch_insert_cls -> 4L Qwen2 aggregator -> take CLS -> fc3
        float[] hFlat;
        int nLatents;
        if (_cfg.PatchSize != -1)
        {
            int ps = _cfg.PatchSize;
            int paddedFrames = ((nFrames + ps - 1) / ps) * ps;
            int nPatches = paddedFrames / ps;
            nLatents = nPatches;
            int strideTok = ps + 1;
            int tAgg = nPatches * strideTok;
            var aggIn = new float[tAgg * hidden];

            for (int p = 0; p < nPatches; p++)
            {
                for (int k = 0; k < ps; k++)
                {
                    int fIdx = p * ps + k;
                    if (fIdx < nFrames)
                        Array.Copy(encOut, fIdx * hidden, aggIn, (p * strideTok + k) * hidden, hidden);
                }
                Array.Copy(_clsEmbed, 0, aggIn, (p * strideTok + ps) * hidden, hidden);
            }

            var clsIds = new int[nPatches];
            for (int p = 0; p < nPatches; p++) clsIds[p] = p * strideTok + ps;

            var (mask2Mem, mask2T) = AudioVaeCommon.MakeSlidingWindowMaskF16(_gpu, tAgg, bb.SlidingWindow);
            using (mask2Mem)
            using (var g2 = new Graph(_exec, _gpu, 8192))
            {
                g2.Enter();
                var aIn = g2.Input(new long[] { tAgg, hidden }, aggIn);
                var pos2 = g2.InputI32(new long[] { tAgg }, AudioVaeCommon.Arange(tAgg));
                var aOut = AudioVaeCommon.Qwen2Stack(aIn, pos2, mask2T, _w, "audio.encoder.aggregator", bb, 4, tAgg);
                var clsIdsT = g2.InputI32(new long[] { nPatches }, clsIds);
                var clsH = Ops.GetRows(aOut, clsIdsT);
                var hOut = Ops.Add(Ops.Linear(clsH, _w["audio.encoder.fc3.weight"]), _w["audio.encoder.fc3.bias"]);
                hOut.MarkOutput();
                g2.Exit();
                g2.SetMatmulF32Acc(true);
                g2.AllocStatic();
                g2.ComputeStatic();
                hFlat = hOut.ToFloats(g2);
            }
        }
        else
        {
            nLatents = nFrames;
            using var g2 = new Graph(_exec, _gpu);
            g2.Enter();
            var aIn = g2.Input(new long[] { nFrames, hidden }, encOut);
            var hOut = Ops.Add(Ops.Linear(aIn, _w["audio.encoder.fc3.weight"]), _w["audio.encoder.fc3.bias"]);
            hOut.MarkOutput();
            g2.Exit();
            g2.SetMatmulF32Acc(true);
            g2.AllocStatic();
            g2.ComputeStatic();
            hFlat = hOut.ToFloats(g2);
        }

        var mean = new float[nLatents * latentDim];
        var std = new float[nLatents * latentDim];
        int rowStride = latentDim * 2;
        for (int i = 0; i < nLatents; i++)
        {
            int src = i * rowStride;
            int dst = i * latentDim;
            for (int d = 0; d < latentDim; d++)
            {
                mean[dst + d] = hFlat[src + d];
                float sc = hFlat[src + latentDim + d];
                // Numerically stable softplus(sc) + 1e-4
                float sp = MathF.Log(1f + MathF.Exp(-MathF.Abs(sc))) + MathF.Max(sc, 0f) + 1e-4f;
                std[dst + d] = sp;
            }
        }
        return (mean, std, nLatents);
    }

    public (float[] LatentsFlat, int NumLatents) EncodeLatent(float[] waveform44k, GaussianRng rng)
    {
        var (mean, std, n) = EncodePosterior(waveform44k);
        var z = new float[mean.Length];
        for (int i = 0; i < z.Length; i++)
            z[i] = mean[i] + std[i] * rng.NextNormal();
        return (z, n);
    }
}
