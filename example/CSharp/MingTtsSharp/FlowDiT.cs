using System;
using System.Collections.Generic;
using VulkanTorch;

namespace MingTts;

/// <summary>Deterministic standard-normal RNG (Box-Muller over System.Random).</summary>
public sealed class GaussianRng
{
    private readonly Random _rng;
    private bool _hasSpare;
    private float _spare;

    public GaussianRng(int seed) => _rng = new Random(seed);

    public float NextNormal()
    {
        if (_hasSpare) { _hasSpare = false; return _spare; }
        double u1, u2;
        do { u1 = _rng.NextDouble(); } while (u1 <= 1e-12);
        u2 = _rng.NextDouble();
        double mag = Math.Sqrt(-2.0 * Math.Log(u1));
        double ang = 2.0 * Math.PI * u2;
        _spare = (float)(mag * Math.Sin(ang));
        _hasSpare = true;
        return (float)(mag * Math.Cos(ang));
    }

    public void FillNormal(Span<float> dst)
    {
        for (int i = 0; i < dst.Length; i++) dst[i] = NextNormal();
    }
}

internal static class DiTHelpers
{
    internal static Tensor LinearBias(Tensor x, Tensor w, Tensor b)
        => Ops.Add(Ops.Linear(x, w), b);

    /// <summary>
    /// One DiTBlock operating on flat 2D <c>[bsz * seqLen, hidden]</c> activations so all
    /// Linear / RMSNorm ops hit fast 2D kernels on Vulkan.
    /// </summary>
    internal static Tensor DiTBlock(
        Tensor x,
        Tensor pos,
        IReadOnlyDictionary<string, Tensor> w,
        string prefix,
        int bsz,
        int seqLen,
        int numHeads,
        int headDim,
        float eps = 1e-6f)
    {
        int nTok = bsz * seqLen;
        int hidden = numHeads * headDim;
        var h = Ops.Mul(Ops.RmsNorm(x, eps), w[$"{prefix}.norm1.weight"]);
        var q = LinearBias(h, w[$"{prefix}.attn.to_q.weight"], w[$"{prefix}.attn.to_q.bias"]);
        var k = LinearBias(h, w[$"{prefix}.attn.to_k.weight"], w[$"{prefix}.attn.to_k.bias"]);
        var v = LinearBias(h, w[$"{prefix}.attn.to_v.weight"], w[$"{prefix}.attn.to_v.bias"]);

        q = Ops.Reshape(q, new long[] { bsz, seqLen, numHeads, headDim });
        k = Ops.Reshape(k, new long[] { bsz, seqLen, numHeads, headDim });
        v = Ops.Reshape(v, new long[] { bsz, seqLen, numHeads, headDim });

        // Interleaved RoPE (mode=0, theta=10000) matching x_transformers
        q = Ops.Rope(q, pos, headDim, mode: 0, nCtxOrig: 0, freqBase: 10000f);
        k = Ops.Rope(k, pos, headDim, mode: 0, nCtxOrig: 0, freqBase: 10000f);

        var qh = Ops.Contiguous(Ops.PermutePt(q, 0, 2, 1, 3));
        var kh = Ops.Contiguous(Ops.PermutePt(k, 0, 2, 1, 3));
        var vh = Ops.Contiguous(Ops.PermutePt(v, 0, 2, 1, 3));

        var kt = Ops.Contiguous(Ops.Transpose(kh));
        var scores = Ops.Scale(Ops.Bmm(qh, kt), 1f / MathF.Sqrt(headDim));
        var probs = Ops.SoftMax(scores);
        var attnOut = Ops.Bmm(probs, vh);

        attnOut = Ops.Reshape(Ops.Contiguous(Ops.PermutePt(attnOut, 0, 2, 1, 3)), new long[] { nTok, hidden });
        attnOut = LinearBias(attnOut, w[$"{prefix}.attn.to_out.0.weight"], w[$"{prefix}.attn.to_out.0.bias"]);
        x = Ops.Add(x, attnOut);

        var h2 = Ops.Mul(Ops.RmsNorm(x, eps), w[$"{prefix}.norm2.weight"]);
        var ff = LinearBias(h2, w[$"{prefix}.mlp.ff.0.0.weight"], w[$"{prefix}.mlp.ff.0.0.bias"]);
        ff = Ops.Gelu(ff);
        ff = LinearBias(ff, w[$"{prefix}.mlp.ff.2.weight"], w[$"{prefix}.mlp.ff.2.bias"]);
        return Ops.Add(x, ff);
    }

    internal static void FillSinusTimeEmbedding(float tScalar, Span<float> dst, int dim = 256, float scale = 1000f)
    {
        int half = dim / 2;
        double step = Math.Log(10000.0) / (half - 1);
        double st = scale * tScalar;
        for (int i = 0; i < half; i++)
        {
            double ang = st * Math.Exp(-i * step);
            dst[i] = (float)Math.Sin(ang);
            dst[half + i] = (float)Math.Cos(ang);
        }
    }

    internal static float[] GetEpssTimesteps(int n, float swaySamplingCoef = -1.0f)
    {
        float[] t;
        int[]? pre = n switch
        {
            5 => new[] { 0, 2, 4, 8, 16, 32 },
            6 => new[] { 0, 2, 4, 6, 8, 16, 32 },
            7 => new[] { 0, 2, 4, 6, 8, 16, 24, 32 },
            10 => new[] { 0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32 },
            12 => new[] { 0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32 },
            16 => new[] { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32 },
            _ => null,
        };
        if (pre != null)
        {
            t = new float[pre.Length];
            for (int i = 0; i < pre.Length; i++) t[i] = pre[i] / 32f;
        }
        else
        {
            t = new float[n + 1];
            for (int i = 0; i <= n; i++) t[i] = (float)i / n;
        }
        for (int i = 0; i < t.Length; i++)
        {
            float ti = t[i];
            t[i] = ti + swaySamplingCoef * (MathF.Cos(MathF.PI * 0.5f * ti) - 1f + ti);
        }
        return t;
    }
}

/// <summary>8-layer DiT Aggregator (<c>linear_proj_audio</c>): <c>[N, 64] -> [N, 1536]</c>.</summary>
public sealed class AggregatorRunner : IDisposable
{
    private readonly IExecutionContext _exec;
    private readonly Device _gpu;
    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private readonly AggregatorConfig _cfg;
    private readonly int _outDim;
    private readonly bool _f32Acc;

    private readonly Graph _g1;
    private readonly Tensor _x1In;
    private readonly Tensor _y1Out;
    private readonly float[] _out1Buf;
    private readonly Dictionary<int, (Graph g, Tensor xIn, Tensor yOut)> _batchPlans = new();

    public AggregatorRunner(IExecutionContext exec, IReadOnlyDictionary<string, Tensor> weights,
                            AggregatorConfig cfg, int llmHiddenSize = 1536, bool matmulF32Acc = true)
    {
        _exec = exec;
        _gpu = exec.Gpu();
        _w = weights;
        _cfg = cfg;
        _outDim = llmHiddenSize;
        _f32Acc = matmulF32Acc;

        (_g1, _x1In, _y1Out) = BuildGraph(bsz: 1, patchSize: 1);
        _g1.AllocStatic();
        _out1Buf = new float[_outDim];
    }

    private (Graph g, Tensor xIn, Tensor yOut) BuildGraph(int bsz, int patchSize)
    {
        int seqLen = 1 + patchSize;
        int hidden = _cfg.HiddenSize;
        var g = new Graph(_exec, _gpu);
        g.Enter();
        var xIn = g.Input(new long[] { bsz, patchSize, _cfg.InChannels }, new float[bsz * patchSize * _cfg.InChannels]);
        var posArr = new int[seqLen];
        for (int i = 0; i < seqLen; i++) posArr[i] = i;
        var pos = g.InputI32(new long[] { seqLen }, posArr);

        var x = DiTHelpers.LinearBias(xIn, _w["linear_proj_audio.x_embedder.weight"], _w["linear_proj_audio.x_embedder.bias"]);
        var clsW = Ops.Reshape(_w["linear_proj_audio.word_embedder.weight"], new long[] { 1, 1, hidden });
        if (bsz == 1)
        {
            x = Ops.Reshape(
                Ops.Concat(Ops.Reshape(clsW, new long[] { hidden }), Ops.Reshape(x, new long[] { patchSize * hidden }), 0),
                new long[] { 1, seqLen, hidden });
        }
        else
        {
            var clsB = Ops.Repeat(clsW, new long[] { bsz, 1, hidden });
            x = Ops.Concat(clsB, x, 1);
        }
        x = Ops.Reshape(x, new long[] { bsz * seqLen, hidden });

        for (int i = 0; i < _cfg.Depth; i++)
            x = DiTHelpers.DiTBlock(x, pos, _w, $"linear_proj_audio.blocks.{i}", bsz, seqLen, _cfg.NumHeads, _cfg.HeadDim);

        x = Ops.Mul(Ops.RmsNorm(x, 1e-6f), _w["linear_proj_audio.final_layer.norm_final.weight"]);
        x = DiTHelpers.LinearBias(x, _w["linear_proj_audio.final_layer.linear.weight"], _w["linear_proj_audio.final_layer.linear.bias"]);
        x = Ops.Reshape(x, new long[] { bsz, seqLen, _outDim });

        // Extract CLS token (index 0): PT [B, seqLen, outDim] -> [B, 1, outDim]
        var y = Ops.Contiguous(Ops.View3d(x, _outDim, 1, bsz, (ulong)(_outDim * 4), (ulong)(seqLen * _outDim * 4), 0));
        y.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(_f32Acc);
        return (g, xIn, y);
    }

    /// <summary>Static-graph decode path for 1 latent <c>[64] -> [1536]</c>.</summary>
    public float[] RunSingle(ReadOnlySpan<float> latent64)
    {
        _g1.UploadInput(_x1In, latent64);
        _g1.ComputeStatic();
        _y1Out.ReadInto(_g1, _out1Buf);
        var copy = new float[_outDim];
        Array.Copy(_out1Buf, copy, _outDim);
        return copy;
    }

    /// <summary>Batch path for prompt audio latents <c>[n, 64] -> [n * 1536]</c>.</summary>
    public float[] RunBatch(float[] latentsFlat, int n)
    {
        if (n == 1) return RunSingle(latentsFlat);
        var (gb, xIn, yOut) = BuildGraph(bsz: n, patchSize: 1);
        using (gb)
        {
            gb.AllocStatic();
            gb.UploadInput(xIn, latentsFlat);
            gb.ComputeStatic();
            var result = new float[n * _outDim];
            yOut.ReadInto(gb, result);
            return result;
        }
    }

    /// <summary>Cached static-graph batch decode path for continuous batching: <c>[bsz, 64] -> [bsz, 1536]</c>.</summary>
    public void RunBatchStatic(ReadOnlySpan<float> latentsFlat, int bsz, Span<float> dstFlat)
    {
        if (bsz == 1)
        {
            _g1.UploadInput(_x1In, latentsFlat);
            _g1.ComputeStatic();
            _y1Out.ReadInto(_g1, dstFlat);
            return;
        }
        if (!_batchPlans.TryGetValue(bsz, out var plan))
        {
            plan = BuildGraph(bsz: bsz, patchSize: 1);
            plan.g.AllocStatic();
            _batchPlans[bsz] = plan;
        }
        plan.g.UploadInput(plan.xIn, latentsFlat);
        plan.g.ComputeStatic();
        plan.yOut.ReadInto(plan.g, dstFlat);
    }

    public void Dispose()
    {
        _g1.Dispose();
        foreach (var p in _batchPlans.Values) p.g.Dispose();
        _batchPlans.Clear();
    }
}

/// <summary>
/// 16-layer Flow-Matching DiT + EPSS Euler-Maruyama CFG sampler.
/// By default (<see cref="FusedEuler"/> = true), unrolls the entire N-step ODE/CFG loop into
/// ONE single static Vulkan graph so all N steps execute in a single submit + fence wait with
/// zero intermediate CPU-GPU round-trips and zero redundant cond/hist/time projections.
/// </summary>
public sealed class FlowDiTRunner : IDisposable
{
    private readonly record struct FusedKey(int BatchSize, int Steps, int CfgBits, int SwayBits, bool Sde, int SdeScaleBits);

    private sealed class FusedPlan : IDisposable
    {
        public required Graph G;
        public required Memory ConstMem;
        public required Tensor Y0In;
        public required Tensor HistIn;
        public required Tensor CIn;
        public Tensor? NoiseIn;
        public required Tensor SolOut;
        public void Dispose() { G.Dispose(); ConstMem.Dispose(); }
    }

    private readonly IExecutionContext _exec;
    private readonly Device _gpu;
    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private readonly FlowConfig _cfg;
    private readonly int _llmCondDim;
    private readonly bool _f32Acc;

    // Fused multi-step static graphs keyed by (steps, cfg, sway, sde)
    private readonly Dictionary<FusedKey, FusedPlan> _fusedPlans = new();

    // Unfused single-step fallback graphs (also used for A/B benchmarking when FusedEuler=false)
    private Graph? _gCfg, _gSingle;
    private Tensor? _cfgX, _cfgHist, _cfgC, _cfgTsin, _cfgOut;
    private Tensor? _sglX, _sglHist, _sglC, _sglTsin, _sglOut;

    private readonly float[] _x2, _h2, _c2, _t2, _out2;
    private readonly float[] _c1Zero, _t1, _out1;

    /// <summary>Unroll all Euler steps into one static Vulkan graph (1 submit/token instead of N).</summary>
    public bool FusedEuler { get; set; } = true;

    public FlowDiTRunner(IExecutionContext exec, IReadOnlyDictionary<string, Tensor> weights,
                         FlowConfig cfg, int llmHiddenSize = 1536, bool matmulF32Acc = true,
                         bool fusedEuler = true)
    {
        _exec = exec;
        _gpu = exec.Gpu();
        _w = weights;
        _cfg = cfg;
        _llmCondDim = llmHiddenSize;
        _f32Acc = matmulF32Acc;
        FusedEuler = fusedEuler;

        int z = cfg.ZChannels;
        _x2 = new float[2 * z];
        _h2 = new float[2 * z];
        _c2 = new float[2 * _llmCondDim];
        _t2 = new float[2 * 256];
        _out2 = new float[2 * z];
        _c1Zero = new float[_llmCondDim];
        _t1 = new float[256];
        _out1 = new float[z];

        if (FusedEuler)
        {
            // Pre-build the default (B=1, 10 steps, CFG=2.0, ODE) fused static graph at startup
            GetOrBuildFused(bszReq: 1, steps: 10, cfgScale: 2.0f, swaySamplingCoef: -1.0f, sde: false, sigma: 0.25f, temperature: 0.0f);
        }
        else
        {
            EnsureUnfusedGraphs();
        }
    }

    private void EnsureUnfusedGraphs()
    {
        if (_gCfg != null) return;
        (_gCfg, _cfgX, _cfgHist, _cfgC, _cfgTsin, _cfgOut) = BuildStepGraph(bsz: 2);
        _gCfg.AllocStatic();
        (_gSingle, _sglX, _sglHist, _sglC, _sglTsin, _sglOut) = BuildStepGraph(bsz: 1);
        _gSingle.AllocStatic();
    }

    private (Graph g, Tensor xIn, Tensor histIn, Tensor cIn, Tensor tsinIn, Tensor vOut) BuildStepGraph(int bsz)
    {
        const int seqLen = 3;
        int z = _cfg.ZChannels;
        int hidden = _cfg.HiddenSize;
        var g = new Graph(_exec, _gpu);
        g.Enter();
        var xIn = g.Input(new long[] { bsz, 1, z }, new float[bsz * z]);
        var histIn = g.Input(new long[] { bsz, 1, z }, new float[bsz * z]);
        var cIn = g.Input(new long[] { bsz, 1, _llmCondDim }, new float[bsz * _llmCondDim]);
        var tsinIn = g.Input(new long[] { bsz, 1, 256 }, new float[bsz * 256]);
        var pos = g.InputI32(new long[] { seqLen }, new[] { 0, 1, 2 });

        const string p = "flowloss.cfm.model";
        var tEmb = DiTHelpers.LinearBias(tsinIn, _w[$"{p}.t_embedder.time_mlp.0.weight"], _w[$"{p}.t_embedder.time_mlp.0.bias"]);
        tEmb = Ops.Silu(tEmb);
        tEmb = DiTHelpers.LinearBias(tEmb, _w[$"{p}.t_embedder.time_mlp.2.weight"], _w[$"{p}.t_embedder.time_mlp.2.bias"]);

        var cEmb = DiTHelpers.LinearBias(cIn, _w[$"{p}.c_embedder.cond_embedder.weight"], _w[$"{p}.c_embedder.cond_embedder.bias"]);
        var yTok = Ops.Add(tEmb, cEmb);

        var xHist = DiTHelpers.LinearBias(histIn, _w[$"{p}.x_embedder.weight"], _w[$"{p}.x_embedder.bias"]);
        var xNow = DiTHelpers.LinearBias(xIn, _w[$"{p}.x_embedder.weight"], _w[$"{p}.x_embedder.bias"]);

        Tensor seq;
        if (bsz == 1)
        {
            seq = Ops.Reshape(
                Ops.Concat(
                    Ops.Concat(Ops.Reshape(yTok, new long[] { hidden }), Ops.Reshape(xHist, new long[] { hidden }), 0),
                    Ops.Reshape(xNow, new long[] { hidden }), 0),
                new long[] { 1, seqLen, hidden });
        }
        else
        {
            seq = Ops.Concat(Ops.Concat(yTok, xHist, 1), xNow, 1);
        }
        seq = Ops.Reshape(seq, new long[] { bsz * seqLen, hidden });

        for (int i = 0; i < _cfg.Depth; i++)
            seq = DiTHelpers.DiTBlock(seq, pos, _w, $"{p}.blocks.{i}", bsz, seqLen, _cfg.NumHeads, _cfg.HeadDim);

        seq = Ops.Mul(Ops.RmsNorm(seq, 1e-6f), _w[$"{p}.final_layer.norm_final.weight"]);
        seq = DiTHelpers.LinearBias(seq, _w[$"{p}.final_layer.linear.weight"], _w[$"{p}.final_layer.linear.bias"]);
        seq = Ops.Reshape(seq, new long[] { bsz, seqLen, z });

        var vOut = Ops.Contiguous(Ops.View3d(seq, z, 1, bsz, (ulong)(z * 4), (ulong)(seqLen * z * 4), (ulong)(2 * z * 4)));
        vOut.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(_f32Acc);
        return (g, xIn, histIn, cIn, tsinIn, vOut);
    }

    private FusedPlan GetOrBuildFused(int bszReq, int steps, float cfgScale, float swaySamplingCoef,
                                      bool sde, float sigma, float temperature)
    {
        float sdeCoeff = sde ? sigma * MathF.Sqrt(temperature) : 0f;
        var key = new FusedKey(
            bszReq,
            steps,
            BitConverter.SingleToInt32Bits(cfgScale),
            BitConverter.SingleToInt32Bits(swaySamplingCoef),
            sde,
            BitConverter.SingleToInt32Bits(sdeCoeff));
        if (_fusedPlans.TryGetValue(key, out var hit)) return hit;

        const int seqLen = 3;
        int z = _cfg.ZChannels;
        int hidden = _cfg.HiddenSize;
        var ts = DiTHelpers.GetEpssTimesteps(steps, swaySamplingCoef);
        bool useCfg = !(cfgScale < 1e-5f || MathF.Abs(cfgScale - 1.0f) < 1e-6f);
        int bsz = useCfg ? 2 * bszReq : bszReq;

        // Precompute constant sinusoidal time embeddings [steps, 256] on GPU once
        var tsinAll = new float[steps * 256];
        for (int s = 0; s < steps; s++)
            DiTHelpers.FillSinusTimeEmbedding(ts[s], tsinAll.AsSpan(s * 256, 256));
        var tsinBytes = new byte[tsinAll.Length * 4];
        Buffer.BlockCopy(tsinAll, 0, tsinBytes, 0, tsinBytes.Length);

        var posArr = new[] { 0, 1, 2 };
        var posBytes = new byte[posArr.Length * 4];
        Buffer.BlockCopy(posArr, 0, posBytes, 0, posBytes.Length);

        var constMem = new Memory(_gpu, (ulong)(tsinBytes.Length + posBytes.Length + 256));
        var tsinConst = constMem.Tensor(new long[] { steps, 256 }, Ops.F32, tsinBytes);
        var posConst = constMem.Tensor(new long[] { seqLen }, 26 /* GGML_TYPE_I32 */, posBytes);

        // Estimate node capacity: ~550 nodes per Euler step + overhead
        ulong maxNodes = (ulong)Math.Max(16384, steps * 750 + 2048);
        var g = new Graph(_exec, _gpu, maxNodes);
        g.Enter();

        var y0In = g.Input(new long[] { bszReq, z }, new float[bszReq * z]);
        var histIn = g.Input(new long[] { bszReq, z }, new float[bszReq * z]);
        var cIn = g.Input(new long[] { bszReq, _llmCondDim }, new float[bszReq * _llmCondDim]);
        Tensor? noiseIn = sde ? g.Input(new long[] { steps, bszReq, z }, new float[steps * bszReq * z]) : null;

        const string p = "flowloss.cfm.model";

        // Compute constant projections ONCE across all N Euler steps:
        // 1) All N timestep embeddings [steps, 1024]
        var tEmbAll = DiTHelpers.LinearBias(tsinConst, _w[$"{p}.t_embedder.time_mlp.0.weight"], _w[$"{p}.t_embedder.time_mlp.0.bias"]);
        tEmbAll = Ops.Silu(tEmbAll);
        tEmbAll = DiTHelpers.LinearBias(tEmbAll, _w[$"{p}.t_embedder.time_mlp.2.weight"], _w[$"{p}.t_embedder.time_mlp.2.bias"]);

        // Helper: stack two [bszReq, hidden] tensors along batch -> [2*bszReq, 1, hidden]
        // (When bszReq==1, ggml collapses rank to 1 so Concat(..., 0) lays them end-to-end along ne[0],
        //  which reshapes identically to [2, 1, hidden].)
        static Tensor StackBatch2(Tensor a, Tensor b, int n, int h)
        {
            if (n == 1)
                return Ops.Reshape(Ops.Concat(Ops.Reshape(a, new long[] { h }), Ops.Reshape(b, new long[] { h }), 0),
                                   new long[] { 2, 1, h });
            return Ops.Reshape(Ops.Concat(Ops.Reshape(a, new long[] { n, h }), Ops.Reshape(b, new long[] { n, h }), 0),
                               new long[] { 2 * n, 1, h });
        }

        // 2) History embedding: [bszReq, 1024] -> [bsz, 1, 1024]
        var xHistFlat = DiTHelpers.LinearBias(histIn, _w[$"{p}.x_embedder.weight"], _w[$"{p}.x_embedder.bias"]);
        var xHistB = useCfg
            ? StackBatch2(xHistFlat, xHistFlat, bszReq, hidden)
            : Ops.Reshape(xHistFlat, new long[] { bszReq, 1, hidden });

        // 3) Conditioning embedding: [bsz, 1, 1024]
        //    For CFG (bsz = 2*B): rows 0..B-1 = Linear(c) + b, rows B..2B-1 = Linear(0) + b = b
        Tensor cEmbB;
        var cBias = _w[$"{p}.c_embedder.cond_embedder.bias"];
        var cNullFlat = bszReq == 1
            ? Ops.Reshape(cBias, new long[] { 1, hidden })
            : Ops.Repeat(Ops.Reshape(cBias, new long[] { 1, hidden }), new long[] { bszReq, hidden });
        if (useCfg)
        {
            var cCondFlat = DiTHelpers.LinearBias(cIn, _w[$"{p}.c_embedder.cond_embedder.weight"], cBias);
            cEmbB = StackBatch2(cCondFlat, cNullFlat, bszReq, hidden);
        }
        else if (cfgScale < 1e-5f)
        {
            cEmbB = Ops.Reshape(cNullFlat, new long[] { bszReq, 1, hidden });
        }
        else
        {
            cEmbB = Ops.Reshape(
                DiTHelpers.LinearBias(cIn, _w[$"{p}.c_embedder.cond_embedder.weight"], cBias),
                new long[] { bszReq, 1, hidden });
        }

        Tensor y = y0In; // [bszReq, 64]
        Tensor solLast = y;

        for (int s = 0; s < steps; s++)
        {
            float dt = ts[s + 1] - ts[s];

            // Slice s-th timestep embedding [1024] -> [bsz, 1, 1024]
            var tEmbS = Ops.Reshape(
                Ops.Contiguous(Ops.View1d(tEmbAll, hidden, (ulong)((long)s * hidden * 4))),
                new long[] { 1, 1, hidden });
            var tEmbB = bsz == 1 ? tEmbS : Ops.Repeat(tEmbS, new long[] { bsz, 1, hidden });
            var yTokB = Ops.Add(tEmbB, cEmbB);

            var xNowFlat = DiTHelpers.LinearBias(y, _w[$"{p}.x_embedder.weight"], _w[$"{p}.x_embedder.bias"]);
            var xNowB = useCfg
                ? StackBatch2(xNowFlat, xNowFlat, bszReq, hidden)
                : Ops.Reshape(xNowFlat, new long[] { bszReq, 1, hidden });

            Tensor seq;
            if (bsz == 1)
            {
                seq = Ops.Concat(
                    Ops.Concat(Ops.Reshape(yTokB, new long[] { hidden }), Ops.Reshape(xHistB, new long[] { hidden }), 0),
                    Ops.Reshape(xNowB, new long[] { hidden }), 0);
            }
            else
            {
                seq = Ops.Concat(Ops.Concat(yTokB, xHistB, 1), xNowB, 1); // [bsz, 3, 1024]
            }
            seq = Ops.Reshape(seq, new long[] { bsz * seqLen, hidden });

            for (int i = 0; i < _cfg.Depth; i++)
                seq = DiTHelpers.DiTBlock(seq, posConst, _w, $"{p}.blocks.{i}", bsz, seqLen, _cfg.NumHeads, _cfg.HeadDim);

            seq = Ops.Mul(Ops.RmsNorm(seq, 1e-6f), _w[$"{p}.final_layer.norm_final.weight"]);
            seq = DiTHelpers.LinearBias(seq, _w[$"{p}.final_layer.linear.weight"], _w[$"{p}.final_layer.linear.bias"]);

            // Extract token index 2 of each batch item -> [bsz, z]
            var vAll = Ops.Reshape(
                Ops.Contiguous(Ops.View3d(seq, z, 1, bsz, (ulong)(z * 4), (ulong)(seqLen * z * 4), (ulong)(2 * z * 4))),
                new long[] { bsz, z });

            Tensor v;
            if (useCfg)
            {
                var condV = Ops.Contiguous(Ops.View2d(vAll, z, bszReq, (ulong)(z * 4), 0));
                var nullV = Ops.Contiguous(Ops.View2d(vAll, z, bszReq, (ulong)(z * 4), (ulong)((long)bszReq * z * 4)));
                v = Ops.Add(condV, Ops.Scale(Ops.Sub(condV, nullV), cfgScale));
            }
            else
            {
                v = vAll;
            }

            var y1 = Ops.Add(y, Ops.Scale(v, dt));
            solLast = y1;
            if (sde && noiseIn != null && s < steps - 1)
            {
                var nz = Ops.Contiguous(Ops.View2d(noiseIn, z, bszReq, (ulong)(z * 4), (ulong)((long)s * bszReq * z * 4)));
                y = Ops.Add(y1, Ops.Scale(nz, sdeCoeff * MathF.Sqrt(MathF.Abs(dt))));
            }
            else
            {
                y = y1;
            }
        }

        solLast.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(_f32Acc);
        g.AllocStatic();

        var plan = new FusedPlan
        {
            G = g,
            ConstMem = constMem,
            Y0In = y0In,
            HistIn = histIn,
            CIn = cIn,
            NoiseIn = noiseIn,
            SolOut = solLast,
        };
        _fusedPlans[key] = plan;
        return plan;
    }

    /// <summary>
    /// Batched fused EPSS Euler-Maruyama sampler for continuous batching: samples <paramref name="bsz"/>
    /// independent 64-dim latents in ONE static Vulkan graph (<c>M = 6 * bsz</c> activating coopmat!).
    /// </summary>
    public void SampleBatch(
        int bsz,
        ReadOnlySpan<float> condFlat,
        ReadOnlySpan<float> histFlat,
        ReadOnlySpan<float> y0Flat,
        Span<float> dstFlat,
        ReadOnlySpan<float> noisesFlat = default,
        int steps = 10,
        float cfgScale = 2.0f,
        float sigma = 0.25f,
        float temperature = 0.0f,
        float swaySamplingCoef = -1.0f)
    {
        bool sde = temperature > 0f && sigma > 0f;
        var plan = GetOrBuildFused(bsz, steps, cfgScale, swaySamplingCoef, sde, sigma, temperature);
        plan.G.UploadInput(plan.Y0In, y0Flat);
        plan.G.UploadInput(plan.HistIn, histFlat);
        plan.G.UploadInput(plan.CIn, condFlat);
        if (sde && plan.NoiseIn != null)
            plan.G.UploadInput(plan.NoiseIn, noisesFlat);
        plan.G.ComputeStatic();
        plan.SolOut.ReadInto(plan.G, dstFlat);
    }

    /// <summary>Sample one 64-dim acoustic latent via EPSS Euler-Maruyama ODE/SDE.</summary>
    public float[] Sample(
        ReadOnlySpan<float> cond1536,
        ReadOnlySpan<float> hist64,
        GaussianRng rng,
        int steps = 10,
        float cfgScale = 2.0f,
        float sigma = 0.25f,
        float temperature = 0.0f,
        float swaySamplingCoef = -1.0f)
    {
        int z = _cfg.ZChannels;
        var y = new float[z];
        rng.FillNormal(y);

        if (FusedEuler)
        {
            bool sde = temperature > 0f && sigma > 0f;
            var plan = GetOrBuildFused(bszReq: 1, steps, cfgScale, swaySamplingCoef, sde, sigma, temperature);
            plan.G.UploadInput(plan.Y0In, y);
            plan.G.UploadInput(plan.HistIn, hist64);
            plan.G.UploadInput(plan.CIn, cond1536);
            if (sde && plan.NoiseIn != null)
            {
                var noises = new float[steps * z];
                rng.FillNormal(noises);
                plan.G.UploadInput(plan.NoiseIn, noises);
            }
            plan.G.ComputeStatic();
            plan.SolOut.ReadInto(plan.G, _out1);
            var res = new float[z];
            Array.Copy(_out1, res, z);
            return res;
        }

        return SampleUnfused(y, cond1536, hist64, rng, steps, cfgScale, sigma, temperature, swaySamplingCoef);
    }

    private float[] SampleUnfused(
        float[] y,
        ReadOnlySpan<float> cond1536,
        ReadOnlySpan<float> hist64,
        GaussianRng rng,
        int steps,
        float cfgScale,
        float sigma,
        float temperature,
        float swaySamplingCoef)
    {
        EnsureUnfusedGraphs();
        int z = _cfg.ZChannels;
        var ts = DiTHelpers.GetEpssTimesteps(steps, swaySamplingCoef);
        bool useCfg = !(cfgScale < 1e-5f || MathF.Abs(cfgScale - 1.0f) < 1e-6f);

        if (useCfg)
        {
            hist64.CopyTo(_h2.AsSpan(0, z));
            hist64.CopyTo(_h2.AsSpan(z, z));
            cond1536.CopyTo(_c2.AsSpan(0, _llmCondDim));
            Array.Clear(_c2, _llmCondDim, _llmCondDim);
        }

        var solLast = new float[z];
        var v = new float[z];

        for (int s = 0; s < ts.Length - 1; s++)
        {
            float t0 = ts[s];
            float t1 = ts[s + 1];
            float dt = t1 - t0;

            if (useCfg)
            {
                Array.Copy(y, 0, _x2, 0, z);
                Array.Copy(y, 0, _x2, z, z);
                DiTHelpers.FillSinusTimeEmbedding(t0, _t2.AsSpan(0, 256));
                Array.Copy(_t2, 0, _t2, 256, 256);

                _gCfg!.UploadInput(_cfgX!, _x2);
                _gCfg.UploadInput(_cfgHist!, _h2);
                _gCfg.UploadInput(_cfgC!, _c2);
                _gCfg.UploadInput(_cfgTsin!, _t2);
                _gCfg.ComputeStatic();
                _cfgOut!.ReadInto(_gCfg, _out2);

                for (int i = 0; i < z; i++)
                {
                    float cv = _out2[i];
                    float nv = _out2[z + i];
                    v[i] = cv + (cv - nv) * cfgScale;
                }
            }
            else
            {
                DiTHelpers.FillSinusTimeEmbedding(t0, _t1);
                _gSingle!.UploadInput(_sglX!, y);
                _gSingle.UploadInput(_sglHist!, hist64);
                _gSingle.UploadInput(_sglC!, cfgScale < 1e-5f ? _c1Zero : cond1536);
                _gSingle.UploadInput(_sglTsin!, _t1);
                _gSingle.ComputeStatic();
                _sglOut!.ReadInto(_gSingle, _out1);
                Array.Copy(_out1, v, z);
            }

            float sdeScale = (temperature > 0f && sigma > 0f)
                ? sigma * MathF.Sqrt(temperature) * MathF.Sqrt(MathF.Abs(dt))
                : 0f;

            for (int i = 0; i < z; i++)
            {
                float y1 = y[i] + dt * v[i];
                solLast[i] = y1;
                y[i] = sdeScale > 0f ? y1 + sdeScale * rng.NextNormal() : y1;
            }
        }

        return solLast;
    }

    public void Dispose()
    {
        foreach (var p in _fusedPlans.Values) p.Dispose();
        _fusedPlans.Clear();
        _gCfg?.Dispose();
        _gSingle?.Dispose();
    }
}
