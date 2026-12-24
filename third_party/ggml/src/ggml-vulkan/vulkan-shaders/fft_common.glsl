// Shared 1D mixed-radix Stockham FFT helpers for the FFT_2D compute shaders.
//
// Included before the storage-buffer bindings in each shader. One workgroup
// runs FFT_T independent transforms in parallel (one "slot" each, FFT_TPT
// threads per slot): all slots have the same transform length FFT_N and the
// same radix sequence, so a single workgroup-wide barrier per stage
// synchronises every slot at once.
//
// Radix decomposition: powers of two are grouped into radix-4 butterflies
// (plus at most one radix-2), then radix 3/5/7, which cuts the number of
// shared-memory passes/barriers almost in half versus radix-2-only.
//
// Layout and math follow the mixed-radix Stockham formulation verified in
// numpy: with N = m * r * l, stage radix r reads
//   x[k*(r*l) + q*l + j], q = 0..r-1
// computes the radix-r DFT over q and writes
//   dst[(k + m*k1)*l + j] = S[k1] * W_N^(j*k1*m), k1 = 0..r-1
// so every stage output is contiguous and naturally ordered (no bit/digit
// reversal pass).
//
// Shared memory: 2 buffers * FFT_T slots * FFT_N complex + one FFT_N complex
// twiddle table = (32*FFT_T + 8) * FFT_N bytes; the host chooses FFT_T to fit
// the device's maxComputeSharedMemorySize (Vulkan guarantees >= 16 KiB).

layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 1) const uint FFT_N = 64;
layout(constant_id = 2) const uint FFT_T = 1;
layout(constant_id = 3) const uint FFT_TPT = 64;

layout(push_constant) uniform parameter {
    uint W;      // full spatial width (PT W dim of the real tensor)
    uint H;      // full spatial height
    uint C;      // channel count of the real tensor
    uint Wf;     // W/2 + 1 (half-spectrum width)
    uint r4;     // radix decomposition of this shader's transform length:
    uint r2;     //   N = 4^r4 * 2^r2 * 3^r3 * 5^r5 * 7^r7
    uint r3;
    uint r5;
    uint r7;
    uint inv;    // 0 = forward (e^{-i...}), 1 = inverse (e^{+i...})
    float scale; // 1/sqrt(N) ortho normalization for this pass
    uint pad0;
} p;

shared vec2 fft_buf[2][FFT_T][FFT_N];
shared vec2 fft_tw[FFT_N];

vec2 fft_cmul(vec2 a, vec2 b) {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Run the full 1D transform on the data already staged by the caller in
// fft_buf[0][slot][0..FFT_N). The result lands in fft_buf[nstages & 1][slot].
// All threads of the workgroup must call this (barriers inside).
void fft_exec(uint slot, uint lane, uint tid) {
    const float sgn = (p.inv != 0u) ? 1.0 : -1.0;
    const float two_pi = 6.283185307179586476925286766559;
    const uint wg = gl_WorkGroupSize.x;

    for (uint t = tid; t < FFT_N; t += wg) {
        float ang = sgn * two_pi * float(t) / float(FFT_N);
        fft_tw[t] = vec2(cos(ang), sin(ang));
    }
    barrier();

    uint m = 1u;
    uint l = FFT_N;
    uint src = 0u;
    uint dst = 1u;
    const uint nstages = p.r4 + p.r2 + p.r3 + p.r5 + p.r7;

    for (uint s = 0u; s < nstages; ++s) {
        uint rad;
        if (s < p.r4) {
            rad = 4u;
        } else if (s < p.r4 + p.r2) {
            rad = 2u;
        } else if (s < p.r4 + p.r2 + p.r3) {
            rad = 3u;
        } else if (s < p.r4 + p.r2 + p.r3 + p.r5) {
            rad = 5u;
        } else {
            rad = 7u;
        }
        l /= rad;
        const uint nwork = m * l;
        const uint ostride = m * l; // output stride per k1: m*l = N/rad

        for (uint w = lane; w < nwork; w += FFT_TPT) {
            const uint k = w / l;
            const uint j = w - k * l;
            const uint ib = k * (rad * l) + j;
            const uint twb = j * m;

            if (rad == 4u) {
                vec2 x0 = fft_buf[src][slot][ib];
                vec2 x1 = fft_buf[src][slot][ib + l];
                vec2 x2 = fft_buf[src][slot][ib + 2u * l];
                vec2 x3 = fft_buf[src][slot][ib + 3u * l];
                vec2 t0 = x0 + x2;
                vec2 t1 = x0 - x2;
                vec2 t2 = x1 + x3;
                vec2 t3 = x1 - x3;
                vec2 it3 = vec2(-sgn * t3.y, sgn * t3.x); // W_4 * t3
                vec2 s0 = t0 + t2;
                vec2 s1 = t1 + it3;
                vec2 s2 = t0 - t2;
                vec2 s3 = t1 - it3;
                fft_buf[dst][slot][w] = s0;
                fft_buf[dst][slot][w + ostride] = fft_cmul(s1, fft_tw[twb]);
                fft_buf[dst][slot][w + 2u * ostride] = fft_cmul(s2, fft_tw[2u * twb]);
                fft_buf[dst][slot][w + 3u * ostride] = fft_cmul(s3, fft_tw[3u * twb]);
            } else if (rad == 2u) {
                vec2 x0 = fft_buf[src][slot][ib];
                vec2 x1 = fft_buf[src][slot][ib + l];
                fft_buf[dst][slot][w] = x0 + x1;
                fft_buf[dst][slot][w + ostride] = fft_cmul(x0 - x1, fft_tw[twb]);
            } else if (rad == 3u) {
                vec2 x0 = fft_buf[src][slot][ib];
                vec2 x1 = fft_buf[src][slot][ib + l];
                vec2 x2 = fft_buf[src][slot][ib + 2u * l];
                const vec2 w1 = vec2(-0.5, sgn * 0.86602540378443864676);
                const vec2 w2 = vec2(-0.5, -sgn * 0.86602540378443864676);
                vec2 s0 = x0 + x1 + x2;
                vec2 s1 = x0 + fft_cmul(x1, w1) + fft_cmul(x2, w2);
                vec2 s2 = x0 + fft_cmul(x1, w2) + fft_cmul(x2, w1);
                fft_buf[dst][slot][w] = s0;
                fft_buf[dst][slot][w + ostride] = fft_cmul(s1, fft_tw[twb]);
                fft_buf[dst][slot][w + 2u * ostride] = fft_cmul(s2, fft_tw[2u * twb]);
            } else if (rad == 5u) {
                vec2 x0 = fft_buf[src][slot][ib];
                vec2 x1 = fft_buf[src][slot][ib + l];
                vec2 x2 = fft_buf[src][slot][ib + 2u * l];
                vec2 x3 = fft_buf[src][slot][ib + 3u * l];
                vec2 x4 = fft_buf[src][slot][ib + 4u * l];
                const vec2 w1 = vec2(0.30901699437494742410, sgn * 0.95105651629515357212);
                const vec2 w2 = vec2(-0.80901699437494742410, sgn * 0.58778525229247312917);
                const vec2 w3 = vec2(-0.80901699437494742410, -sgn * 0.58778525229247312917);
                const vec2 w4 = vec2(0.30901699437494742410, -sgn * 0.95105651629515357212);
                vec2 s0 = x0 + x1 + x2 + x3 + x4;
                vec2 s1 = x0 + fft_cmul(x1, w1) + fft_cmul(x2, w2) + fft_cmul(x3, w3) + fft_cmul(x4, w4);
                vec2 s2 = x0 + fft_cmul(x1, w2) + fft_cmul(x2, w4) + fft_cmul(x3, w1) + fft_cmul(x4, w3);
                vec2 s3 = x0 + fft_cmul(x1, w3) + fft_cmul(x2, w1) + fft_cmul(x3, w4) + fft_cmul(x4, w2);
                vec2 s4 = x0 + fft_cmul(x1, w4) + fft_cmul(x2, w3) + fft_cmul(x3, w2) + fft_cmul(x4, w1);
                fft_buf[dst][slot][w] = s0;
                fft_buf[dst][slot][w + ostride] = fft_cmul(s1, fft_tw[twb]);
                fft_buf[dst][slot][w + 2u * ostride] = fft_cmul(s2, fft_tw[2u * twb]);
                fft_buf[dst][slot][w + 3u * ostride] = fft_cmul(s3, fft_tw[3u * twb]);
                fft_buf[dst][slot][w + 4u * ostride] = fft_cmul(s4, fft_tw[4u * twb]);
            } else { // rad == 7
                vec2 x0 = fft_buf[src][slot][ib];
                vec2 x1 = fft_buf[src][slot][ib + l];
                vec2 x2 = fft_buf[src][slot][ib + 2u * l];
                vec2 x3 = fft_buf[src][slot][ib + 3u * l];
                vec2 x4 = fft_buf[src][slot][ib + 4u * l];
                vec2 x5 = fft_buf[src][slot][ib + 5u * l];
                vec2 x6 = fft_buf[src][slot][ib + 6u * l];
                const vec2 w1 = vec2(0.62348980185873353052, sgn * 0.78183148246802980871);
                const vec2 w2 = vec2(-0.22252093395631440429, sgn * 0.97492791218182360702);
                const vec2 w3 = vec2(-0.90096886790241912624, sgn * 0.43388373911755812048);
                const vec2 w4 = vec2(-0.90096886790241912624, -sgn * 0.43388373911755812048);
                const vec2 w5 = vec2(-0.22252093395631440429, -sgn * 0.97492791218182360702);
                const vec2 w6 = vec2(0.62348980185873353052, -sgn * 0.78183148246802980871);
                vec2 s0 = x0 + x1 + x2 + x3 + x4 + x5 + x6;
                vec2 s1 = x0 + fft_cmul(x1, w1) + fft_cmul(x2, w2) + fft_cmul(x3, w3) +
                              fft_cmul(x4, w4) + fft_cmul(x5, w5) + fft_cmul(x6, w6);
                vec2 s2 = x0 + fft_cmul(x1, w2) + fft_cmul(x2, w4) + fft_cmul(x3, w6) +
                              fft_cmul(x4, w1) + fft_cmul(x5, w3) + fft_cmul(x6, w5);
                vec2 s3 = x0 + fft_cmul(x1, w3) + fft_cmul(x2, w6) + fft_cmul(x3, w2) +
                              fft_cmul(x4, w5) + fft_cmul(x5, w1) + fft_cmul(x6, w4);
                vec2 s4 = x0 + fft_cmul(x1, w4) + fft_cmul(x2, w1) + fft_cmul(x3, w5) +
                              fft_cmul(x4, w2) + fft_cmul(x5, w6) + fft_cmul(x6, w3);
                vec2 s5 = x0 + fft_cmul(x1, w5) + fft_cmul(x2, w3) + fft_cmul(x3, w1) +
                              fft_cmul(x4, w6) + fft_cmul(x5, w4) + fft_cmul(x6, w2);
                vec2 s6 = x0 + fft_cmul(x1, w6) + fft_cmul(x2, w5) + fft_cmul(x3, w4) +
                              fft_cmul(x4, w3) + fft_cmul(x5, w2) + fft_cmul(x6, w1);
                fft_buf[dst][slot][w] = s0;
                fft_buf[dst][slot][w + ostride] = fft_cmul(s1, fft_tw[twb]);
                fft_buf[dst][slot][w + 2u * ostride] = fft_cmul(s2, fft_tw[2u * twb]);
                fft_buf[dst][slot][w + 3u * ostride] = fft_cmul(s3, fft_tw[3u * twb]);
                fft_buf[dst][slot][w + 4u * ostride] = fft_cmul(s4, fft_tw[4u * twb]);
                fft_buf[dst][slot][w + 5u * ostride] = fft_cmul(s5, fft_tw[5u * twb]);
                fft_buf[dst][slot][w + 6u * ostride] = fft_cmul(s6, fft_tw[6u * twb]);
            }
        }
        barrier();
        m *= rad;
        uint tmp = src;
        src = dst;
        dst = tmp;
    }
}
