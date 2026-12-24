using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace MingTts;

/// <summary>
/// Deterministic host-side DSP for Ming-3.0-tts-tiny:
///   - Audio loading (WAV via NAudio.Core + ffmpeg fallback) and WDL polyphase resampling
///   - Kaldi 80-bin FBank (16 kHz, Povey window, preemphasis 0.97) for CAM++
///   - Exact Bluestein FFT / IRFFT for arbitrary n_fft (including AudioVAE n_fft=3528 = 2^3 * 3^2 * 7^2)
///   - ISTFT overlap-add (padding='same') and 1D linear upsampling (align_corners=False)
/// </summary>
public static class Dsp
{
    public const double FloatEps = 1.1920928955078125e-07;

    // ---- Audio I/O & Resampling ------------------------------------------------------------

    public static float[] LoadAudioMono(string path, int targetSr)
    {
        var mono = LoadWavRaw(path, out int sr);
        return sr == targetSr ? mono : Resample(mono, sr, targetSr);
    }

    public static float[] LoadWavRaw(string path, out int sampleRate)
    {
        using var src = IsRiff(path) ? File.OpenRead(path) : FfmpegWav(path);
        using var r = new WaveFileReader(src);
        var sp = r.ToSampleProvider();
        sampleRate = r.WaveFormat.SampleRate;
        int ch = r.WaveFormat.Channels;
        var buf = new List<float>();
        var tmp = new float[4096];
        int n;
        while ((n = sp.Read(tmp, 0, tmp.Length)) > 0)
            for (int i = 0; i < n; i++) buf.Add(tmp[i]);
        var all = buf.ToArray();
        if (ch == 1) return all;
        int frames = all.Length / ch;
        var mono = new float[frames];
        float invCh = 1f / ch;
        for (int i = 0; i < frames; i++)
        {
            float sum = 0f;
            for (int c = 0; c < ch; c++) sum += all[i * ch + c];
            mono[i] = sum * invCh;
        }
        return mono;
    }

    public static float[] Resample(float[] x, int srIn, int srOut)
    {
        if (srIn == srOut) return x;
        var src = new FloatArrayProvider(x, srIn);
        var dst = new WdlResamplingSampleProvider(src, srOut);
        var outList = new List<float>((int)((long)x.Length * srOut / srIn) + 16);
        var buf = new float[4096];
        int n;
        while ((n = dst.Read(buf, 0, buf.Length)) > 0)
            for (int i = 0; i < n; i++) outList.Add(buf[i]);
        return outList.ToArray();
    }

    public static void SaveWav(string path, ReadOnlySpan<float> samples, int sampleRate = 44100)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        using var w = new WaveFileWriter(path, new WaveFormat(sampleRate, 16, 1));
        var bytes = new byte[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            short pcm = (short)Math.Round(Math.Clamp(samples[i], -1f, 1f) * 32767f);
            bytes[2 * i] = (byte)pcm;
            bytes[2 * i + 1] = (byte)(pcm >> 8);
        }
        w.Write(bytes, 0, bytes.Length);
    }

    private static bool IsRiff(string path)
    {
        using var f = File.OpenRead(path);
        var magic = new byte[4];
        return f.Read(magic, 0, 4) == 4 && magic[0] == 'R' && magic[1] == 'I' && magic[2] == 'F' && magic[3] == 'F';
    }

    private static Stream FfmpegWav(string path)
    {
        var psi = new ProcessStartInfo("ffmpeg")
        {
            RedirectStandardOutput = true,
            UseShellExecute = false,
        };
        foreach (var a in new[] { "-v", "error", "-i", path, "-f", "wav", "-" })
            psi.ArgumentList.Add(a);
        Process p;
        try { p = Process.Start(psi)!; }
        catch (Exception e) { throw new InvalidOperationException($"'{path}' is not a WAV and ffmpeg could not be started: {e.Message}"); }
        var mem = new MemoryStream();
        p.StandardOutput.BaseStream.CopyTo(mem);
        p.WaitForExit();
        if (p.ExitCode != 0) throw new InvalidOperationException($"ffmpeg failed on '{path}' (exit {p.ExitCode})");
        var b = mem.ToArray();
        static void PutU32(byte[] arr, int at, long v)
        {
            for (int k = 0; k < 4; k++) arr[at + k] = (byte)(v >> (8 * k));
        }
        PutU32(b, 4, b.Length - 8);
        for (int i = 12; i + 8 <= b.Length;)
        {
            if (b[i] == 'd' && b[i + 1] == 'a' && b[i + 2] == 't' && b[i + 3] == 'a')
            {
                PutU32(b, i + 4, b.Length - i - 8);
                break;
            }
            long sz = BitConverter.ToUInt32(b, i + 4);
            if (sz == 0xFFFFFFFF || sz > 0x7FFFFF00) break;
            i += 8 + (int)sz;
        }
        return new MemoryStream(b);
    }

    private sealed class FloatArrayProvider : ISampleProvider
    {
        private readonly float[] _data;
        private int _pos;
        public FloatArrayProvider(float[] data, int sampleRate)
        {
            _data = data;
            WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);
        }
        public WaveFormat WaveFormat { get; }
        public int Read(float[] buffer, int offset, int count)
        {
            int n = Math.Min(count, _data.Length - _pos);
            if (n <= 0) return 0;
            Array.Copy(_data, _pos, buffer, offset, n);
            _pos += n;
            return n;
        }
    }

    // ---- Radix-2 FFT & Bluestein Arbitrary-N FFT -------------------------------------------

    /// <summary>In-place iterative radix-2 Cooley-Tukey FFT. <paramref name="inverse"/>=true computes unnormalized IFFT.</summary>
    public static void FftRadix2(double[] re, double[] im, bool inverse = false)
    {
        int n = re.Length;
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { (re[i], re[j]) = (re[j], re[i]); (im[i], im[j]) = (im[j], im[i]); }
        }
        double sign = inverse ? 2.0 * Math.PI : -2.0 * Math.PI;
        for (int len = 2; len <= n; len <<= 1)
        {
            double ang = sign / len;
            double wr = Math.Cos(ang), wi = Math.Sin(ang);
            int half = len >> 1;
            for (int i = 0; i < n; i += len)
            {
                double cr = 1.0, ci = 0.0;
                for (int k = 0; k < half; k++)
                {
                    int a = i + k, b = a + half;
                    double xr = re[b] * cr - im[b] * ci;
                    double xi = re[b] * ci + im[b] * cr;
                    re[b] = re[a] - xr; im[b] = im[a] - xi;
                    re[a] += xr; im[a] += xi;
                    double ncr = cr * wr - ci * wi;
                    ci = cr * wi + ci * wr;
                    cr = ncr;
                }
            }
        }
        if (inverse)
        {
            double invN = 1.0 / n;
            for (int i = 0; i < n; i++) { re[i] *= invN; im[i] *= invN; }
        }
    }

    private sealed class BluesteinPlan
    {
        public readonly int N;
        public readonly int M;
        public readonly double[] ChirpRe;
        public readonly double[] ChirpIm;
        public readonly double[] BRe;
        public readonly double[] BIm;

        public BluesteinPlan(int n)
        {
            N = n;
            int m = 1;
            while (m < 2 * n - 1) m <<= 1;
            M = m;
            ChirpRe = new double[n];
            ChirpIm = new double[n];
            BRe = new double[m];
            BIm = new double[m];

            long twoN = 2L * n;
            for (int k = 0; k < n; k++)
            {
                long kk = ((long)k * k) % twoN;
                double ang = Math.PI * kk / n;
                double c = Math.Cos(ang), s = Math.Sin(ang);
                // Forward chirp: exp(-i * pi * k^2 / N)
                ChirpRe[k] = c;
                ChirpIm[k] = -s;
                // Kernel b[k] = exp(+i * pi * k^2 / N), wrapped symmetrically for circular conv
                BRe[k] = c;
                BIm[k] = s;
                if (k > 0)
                {
                    BRe[m - k] = c;
                    BIm[m - k] = s;
                }
            }
            FftRadix2(BRe, BIm, inverse: false);
        }
    }

    private static readonly ConcurrentDictionary<int, BluesteinPlan> BluesteinCache = new();

    /// <summary>
    /// Exact backward-normalized IRFFT of length <paramref name="nFft"/> matching <c>np.fft.irfft(spec, n=nFft, norm="backward")</c>.
    /// Input <paramref name="specRe"/> / <paramref name="specIm"/> have length <c>nFft / 2 + 1</c>.
    /// </summary>
    public static void Irfft(ReadOnlySpan<double> specRe, ReadOnlySpan<double> specIm, int nFft,
                             Span<double> outReal, double[] workARe, double[] workAIm)
    {
        int half = nFft / 2 + 1;
        var plan = BluesteinCache.GetOrAdd(nFft, static n => new BluesteinPlan(n));
        int m = plan.M;
        Array.Clear(workARe, 0, m);
        Array.Clear(workAIm, 0, m);

        // Compute IFFT(X) = conj(FFT(conj(X))) / N.
        // Build conj(X) of full length N (Hermitian symmetry) and multiply by forward chirp.
        for (int k = 0; k < half; k++)
        {
            double xr = specRe[k];
            double xi = -specIm[k]; // conj(X[k])
            double cr = plan.ChirpRe[k], ci = plan.ChirpIm[k];
            workARe[k] = xr * cr - xi * ci;
            workAIm[k] = xr * ci + xi * cr;
        }
        for (int k = 1; k < nFft - half + 1; k++)
        {
            int idx = nFft - k;
            // X[N-k] = conj(X[k]) -> conj(X[N-k]) = X[k]
            double xr = specRe[k];
            double xi = specIm[k];
            double cr = plan.ChirpRe[idx], ci = plan.ChirpIm[idx];
            workARe[idx] = xr * cr - xi * ci;
            workAIm[idx] = xr * ci + xi * cr;
        }

        FftRadix2(workARe, workAIm, inverse: false);
        var bRe = plan.BRe;
        var bIm = plan.BIm;
        for (int i = 0; i < m; i++)
        {
            double ar = workARe[i], ai = workAIm[i];
            double br = bRe[i], bi = bIm[i];
            workARe[i] = ar * br - ai * bi;
            workAIm[i] = ar * bi + ai * br;
        }
        FftRadix2(workARe, workAIm, inverse: true);

        double invN = 1.0 / nFft;
        for (int n = 0; n < nFft; n++)
        {
            double yr = workARe[n], yi = workAIm[n];
            double cr = plan.ChirpRe[n], ci = plan.ChirpIm[n];
            // Real part of (y * chirp) / N (conj does not affect the real part)
            outReal[n] = (yr * cr - yi * ci) * invN;
        }
    }

    // ---- AudioVAE Helpers (LinearUpsample1d & ISTFTHead padding='same') --------------------

    /// <summary>Exact match to <c>torch.nn.Upsample(scale_factor, mode='linear', align_corners=False)</c>.
    /// Input flat <c>[tIn, channels]</c> -> flat <c>[tIn * scaleFactor, channels]</c>.</summary>
    public static float[] LinearUpsample1d(float[] x, int tIn, int channels, int scaleFactor = 4)
    {
        int tOut = tIn * scaleFactor;
        var y = new float[tOut * channels];
        float invScale = 1f / scaleFactor;
        for (int o = 0; o < tOut; o++)
        {
            float coord = (o + 0.5f) * invScale - 0.5f;
            if (coord < 0f) coord = 0f;
            else if (coord > tIn - 1) coord = tIn - 1;
            int i0 = (int)MathF.Floor(coord);
            int i1 = Math.Min(i0 + 1, tIn - 1);
            float w1 = coord - i0;
            float w0 = 1f - w1;
            int base0 = i0 * channels;
            int base1 = i1 * channels;
            int dst = o * channels;
            for (int c = 0; c < channels; c++)
                y[dst + c] = w0 * x[base0 + c] + w1 * x[base1 + c];
        }
        return y;
    }

    /// <summary>Exact match to <c>istft_same_np</c> / <c>ISTFTHead(n_fft=3528, hop=882, padding='same')</c>.
    /// Input <paramref name="specPred"/> is flat <c>[tLen, nFft + 2]</c> float32.</summary>
    public static float[] IstftSame(float[] specPred, int tLen, float[] window, int nFft = 3528, int hopLength = 882)
    {
        int feat = nFft + 2;
        int half = feat / 2; // 1765
        var plan = BluesteinCache.GetOrAdd(nFft, static n => new BluesteinPlan(n));
        var frames = new double[tLen][];
        var winD = new double[nFft];
        for (int i = 0; i < nFft; i++) winD[i] = window[i];

        Parallel.For(0, tLen,
            () => (new double[half], new double[half], new double[plan.M], new double[plan.M]),
            (t, _, tls) =>
            {
                var (sRe, sIm, wRe, wIm) = tls;
                int row = t * feat;
                for (int k = 0; k < half; k++)
                {
                    double mag = Math.Min(Math.Exp(specPred[row + k]), 100.0);
                    double ph = specPred[row + half + k];
                    sRe[k] = mag * Math.Cos(ph);
                    sIm[k] = mag * Math.Sin(ph);
                }
                var frame = new double[nFft];
                Irfft(sRe, sIm, nFft, frame, wRe, wIm);
                for (int i = 0; i < nFft; i++) frame[i] *= winD[i];
                frames[t] = frame;
                return tls;
            },
            _ => { });

        int outSize = (tLen - 1) * hopLength + nFft;
        var y = new double[outSize];
        var winEnv = new double[outSize];
        var winSq = new double[nFft];
        for (int i = 0; i < nFft; i++) winSq[i] = winD[i] * winD[i];

        for (int t = 0; t < tLen; t++)
        {
            int s = t * hopLength;
            var fr = frames[t];
            for (int i = 0; i < nFft; i++)
            {
                y[s + i] += fr[i];
                winEnv[s + i] += winSq[i];
            }
        }

        int pad = (nFft - hopLength) / 2; // 1323
        int finalLen = outSize - 2 * pad;
        var wav = new float[finalLen];
        for (int i = 0; i < finalLen; i++)
            wav[i] = (float)(y[pad + i] / winEnv[pad + i]);
        return wav;
    }

    // ---- Kaldi 80-bin FBank (for CAM++) ----------------------------------------------------

    private static double HzToMelKaldi(double hz) => 1127.0 * Math.Log(1.0 + hz / 700.0);
    private static double MelToHzKaldi(double mel) => 700.0 * (Math.Exp(mel / 1127.0) - 1.0);

    private static readonly Lazy<double[,]> KaldiMelBank80 = new(() =>
    {
        const int sr = 16000, fftLen = 512, nMels = 80;
        const int nFreqBins = fftLen / 2 + 1;
        var f = new double[nMels + 2];
        double mMin = HzToMelKaldi(20.0), mMax = HzToMelKaldi(sr / 2.0);
        for (int i = 0; i < f.Length; i++)
            f[i] = MelToHzKaldi(mMin + (mMax - mMin) * i / (nMels + 1));

        var bins = new double[nFreqBins];
        double binWidth = (double)sr / fftLen;
        for (int i = 0; i < nFreqBins; i++) bins[i] = HzToMelKaldi(binWidth * i);

        var m = new double[nMels, nFreqBins];
        for (int k = 0; k < nMels; k++)
        {
            double lo = HzToMelKaldi(f[k]);
            double ce = HzToMelKaldi(f[k + 1]);
            double hi = HzToMelKaldi(f[k + 2]);
            for (int i = 0; i < nFreqBins; i++)
            {
                double x = bins[i];
                double up = (x - lo) / (ce - lo);
                double down = (hi - x) / (hi - ce);
                m[k, i] = Math.Max(0.0, Math.Min(up, down));
            }
        }
        return m;
    });

    /// <summary>Kaldi 80-dim fbank with per-column mean subtraction for CAM++ (<c>[frames, 80]</c> flat).</summary>
    public static float[] KaldiFbank80Cmvn(float[] wav16k, out int frames)
    {
        const int frameLen = 400, frameShift = 160, fftLen = 512, nMels = 80;
        double[] wav;
        if (wav16k.Length < frameLen)
        {
            wav = new double[frameLen];
            for (int i = 0; i < wav16k.Length; i++) wav[i] = wav16k[i];
        }
        else
        {
            wav = new double[wav16k.Length];
            for (int i = 0; i < wav16k.Length; i++) wav[i] = wav16k[i];
        }

        frames = 1 + (wav.Length - frameLen) / frameShift;
        var banks = KaldiMelBank80.Value;
        var win = new double[frameLen];
        for (int i = 0; i < frameLen; i++)
        {
            double hann = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / (frameLen - 1));
            win[i] = Math.Pow(hann, 0.85);
        }

        var feat = new float[frames * nMels];
        var re = new double[fftLen];
        var im = new double[fftLen];
        var buf = new double[frameLen];

        for (int t = 0; t < frames; t++)
        {
            int start = t * frameShift;
            double mean = 0;
            for (int i = 0; i < frameLen; i++) mean += wav[start + i];
            mean /= frameLen;

            for (int i = 0; i < frameLen; i++) buf[i] = wav[start + i] - mean;
            for (int i = frameLen - 1; i >= 1; i--) buf[i] -= 0.97 * buf[i - 1];
            buf[0] *= 0.03;
            for (int i = 0; i < frameLen; i++) buf[i] *= win[i];

            Array.Clear(re); Array.Clear(im);
            Array.Copy(buf, re, frameLen);
            FftRadix2(re, im, inverse: false);

            int row = t * nMels;
            for (int k = 0; k < nMels; k++)
            {
                double acc = 0;
                for (int b = 0; b < fftLen / 2 + 1; b++)
                    acc += banks[k, b] * (re[b] * re[b] + im[b] * im[b]);
                feat[row + k] = (float)Math.Log(Math.Max(acc, FloatEps));
            }
        }

        // Subtract per-column mean (feat - feat.mean(dim=0))
        for (int k = 0; k < nMels; k++)
        {
            double colMean = 0;
            for (int t = 0; t < frames; t++) colMean += feat[t * nMels + k];
            colMean /= frames;
            float m = (float)colMean;
            for (int t = 0; t < frames; t++) feat[t * nMels + k] -= m;
        }
        return feat;
    }
}
