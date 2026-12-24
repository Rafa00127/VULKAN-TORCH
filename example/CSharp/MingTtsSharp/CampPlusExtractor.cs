using System;
using System.Collections.Generic;
using VulkanTorch;

namespace MingTts;

/// <summary>
/// Native VulkanTorch CAM++ speaker encoder (FCM 2D res-block front-end + TDNN +
/// 3 CAMDenseTDNNBlocks [12, 24, 16] + StatsPool + 192-d dense head).
/// Runs 100% on GPU from GGUF <c>campplus.*</c> tensors — zero ONNX Runtime dependency.
/// </summary>
public sealed class CampPlusRunner
{
    private const int Feat = 80, MC = 32, Growth = 32, BnSize = 4, SegLen = 100;
    private const string P = "campplus.";
    private static readonly (int Layers, int Dil)[] Blocks = { (12, 1), (24, 2), (16, 2) };

    private readonly IExecutionContext _exec;
    private readonly Device _gpu;
    private readonly IReadOnlyDictionary<string, Tensor> _w;

    public CampPlusRunner(IExecutionContext exec, IReadOnlyDictionary<string, Tensor> weights)
    {
        _exec = exec;
        _gpu = exec.Gpu();
        _w = weights;
    }

    public float[] Extract(string wavPath)
        => ExtractFromWaveform16k(Dsp.LoadAudioMono(wavPath, 16000));

    public float[] ExtractFromWaveform16k(float[] wav16k)
    {
        var fbank = Dsp.KaldiFbank80Cmvn(wav16k, out int tIn);
        using var g = new Graph(_exec, _gpu, 16384);
        g.Enter();
        var x = g.Input(new long[] { tIn, Feat }, fbank);

        // FCM 2D front-end: (T, 80) -> (1, 1, 80, T)
        var h = Ops.Reshape(Ops.Contiguous(Ops.Transpose(x)), new long[] { 1, 1, Feat, tIn });
        h = Ops.Relu(Conv2dBias(h, "head.conv1", 1, 1, 1, 1));
        h = ResBlock2d(h, "head.layer1.0", 2);
        h = ResBlock2d(h, "head.layer1.1", 1);
        h = ResBlock2d(h, "head.layer2.0", 2);
        h = ResBlock2d(h, "head.layer2.1", 1);
        h = Ops.Relu(Conv2dBias(h, "head.conv2", 1, 2, 1, 1));

        // (1, 32, 10, T) -> (T, 320)
        var y = Ops.Contiguous(Ops.Transpose(Ops.Reshape(h, new long[] { MC * (Feat / 8), tIn })));

        // TDNN: Conv1d(k=5, s=2, p=2) + folded BN bias + ReLU
        y = Ops.Relu(Ops.Add(Ops.Conv1d(y, _w[P + "xvector.tdnn.linear.weight"], stride: 2, pad: 2, dilation: 1),
                             _w[P + "xvector.tdnn.linear.bias"]));
        int t = (int)y.Shape[0];

        int ch = 128;
        for (int b = 0; b < Blocks.Length; b++)
        {
            var (layers, dil) = Blocks[b];
            y = CamDenseBlock(g, y, $"xvector.block{b + 1}", layers, dil, t);
            ch += layers * Growth;
            y = Transit(y, $"xvector.transit{b + 1}", hasFoldedOutBn: b == 2);
            ch /= 2;
        }

        // StatsPool + pre-split dense head + affine-free BN
        var (pmean, pstd) = StatsPool(g, y, t, ch);
        var dense = Ops.Add(Ops.Linear(pmean, _w[P + "xvector.dense.weight_mean"]),
                            Ops.Linear(pstd, _w[P + "xvector.dense.weight_std"]));
        dense = Bn(dense, "xvector.dense.nonlinear.batchnorm");
        dense.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(true);
        g.AllocStatic();
        g.ComputeStatic();
        return dense.ToFloats(g);
    }

    private Tensor Bn(Tensor x, string name)
        => Ops.Add(Ops.Mul(x, _w[P + name + ".scale"]), _w[P + name + ".shift"]);

    private Tensor Conv2dBias(Tensor x, string name, int s0, int s1, int p0, int p1)
        => Ops.Add(Ops.Conv2d(_w[P + name + ".weight"], x, s0, s1, p0, p1, 1, 1), _w[P + name + ".bias"]);

    private Tensor ResBlock2d(Tensor x, string name, int stride)
    {
        var o = Ops.Relu(Conv2dBias(x, name + ".conv1", 1, stride, 1, 1));
        o = Conv2dBias(o, name + ".conv2", 1, 1, 1, 1);
        if (stride != 1)
            x = Conv2dBias(x, name + ".shortcut.0", 1, stride, 0, 0);
        return Ops.Relu(Ops.Add(o, x));
    }

    private Tensor Transit(Tensor x, string name, bool hasFoldedOutBn)
    {
        var y = Ops.Relu(Bn(x, name + ".nonlinear.batchnorm"));
        y = Ops.Conv1d(y, _w[P + name + ".linear.weight"], 1, 0, 1);
        if (hasFoldedOutBn)
            y = Ops.Relu(Ops.Add(y, _w[P + name + ".linear.bias"]));
        return y;
    }

    private Tensor CamDenseBlock(Graph g, Tensor x, string name, int layers, int dil, int t)
    {
        for (int i = 0; i < layers; i++)
        {
            string p = $"{name}.tdnnd{i + 1}.";
            var h = Ops.Relu(Bn(x, p + "nonlinear1.batchnorm"));
            h = Ops.Relu(Ops.Add(Ops.Conv1d(h, _w[P + p + "linear1.weight"], 1, 0, 1),
                                 _w[P + p + "linear1.bias"]));
            h = Cam(g, h, p + "cam_layer", dil, t);
            x = Ops.Concat(x, h, 1);
        }
        return x;
    }

    private Tensor Cam(Graph g, Tensor x, string name, int dil, int t)
    {
        int bc = BnSize * Growth;
        int pad = dil; // (3 - 1) / 2 * dil
        var local = Ops.Conv1d(x, _w[P + name + ".linear_local.weight"], 1, pad, dil);

        var mean = Ops.Scale(Ops.Matmul(Ones(g, t), x), 1f / t);
        var seg = SegPool(g, x, t);
        var ctx = Ops.Add(seg, Ops.Repeat(Ops.Reshape(mean, new long[] { 1, bc }), new long[] { t, bc }));
        ctx = Ops.Relu(Ops.Add(Ops.Conv1d(ctx, _w[P + name + ".linear1.weight"], 1, 0, 1),
                               _w[P + name + ".linear1.bias"]));
        var m = Ops.Sigmoid(Ops.Add(Ops.Conv1d(ctx, _w[P + name + ".linear2.weight"], 1, 0, 1),
                                    _w[P + name + ".linear2.bias"]));
        return Ops.Mul(local, m);
    }

    private static Tensor SegPool(Graph g, Tensor x, int t)
    {
        int nSeg = (t + SegLen - 1) / SegLen;
        var fwd = new float[nSeg * t];
        for (int s = 0; s < nSeg; s++)
        {
            int lo = s * SegLen, hi = Math.Min(lo + SegLen, t);
            float w = 1f / (hi - lo);
            for (int i = lo; i < hi; i++) fwd[s * t + i] = w;
        }
        var segs = Ops.Matmul(g.Input(new long[] { nSeg, t }, fwd), x);
        var back = new float[t * nSeg];
        for (int s = 0; s < nSeg; s++)
            for (int i = s * SegLen; i < Math.Min((s + 1) * SegLen, t); i++)
                back[i * nSeg + s] = 1f;
        return Ops.Matmul(g.Input(new long[] { t, nSeg }, back), segs);
    }

    private static Tensor Ones(Graph g, int t)
    {
        var v = new float[t];
        Array.Fill(v, 1f);
        return g.Input(new long[] { 1, t }, v);
    }

    private static (Tensor Mean, Tensor Std) StatsPool(Graph g, Tensor x, int t, int c)
    {
        var ones = Ones(g, t);
        var mean = Ops.Scale(Ops.Matmul(ones, x), 1f / t);
        var d = Ops.Sub(x, Ops.Repeat(mean, new long[] { t, c }));
        var varT = Ops.Scale(Ops.Matmul(ones, Ops.Mul(d, d)), 1f / (t - 1));
        return (mean, Ops.Sqrt(varT));
    }
}
