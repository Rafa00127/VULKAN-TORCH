// Warp/subgroup FFT helpers for the power-of-two fast path.
//
// Four-step / Cooley-Tukey decomposition of an N-point complex DFT with
// N = A * B, where B = min(32, N) lanes (lanes are an aligned power-of-two
// group inside a hardware subgroup) and A = N / B values per lane (A <= 4 for
// N <= 128):
//
//   lane p owns input x[A*p + j], j = 0..A-1
//   1) B-point DFT across lanes on each component j (radix-2 DIT via
//      subgroupShuffle; input lanes bit-reversed once with a shuffle)
//   2) multiply component j of lane p by W_N^(j*p)
//   3) A-point DFT across the lane-local components (A = 1/2/4, in registers)
//   output: frequency k = p + B*k1 lives in component k1 of lane p
//
// All stages stay in registers; the only workgroup-wide sync is one barrier
// after the shared twiddle table is filled (plus one for the row kernels'
// shared transpose staging). No shared memory is touched inside the butterflies.
//
// Specialization constants:
//   0 = workgroup size (local_size_x_id)
//   1 = FFT_N   transform length (power of two, 8..128)
//   2 = FFT_B   lanes per transform (min(32, N))
//   3 = FFT_A   complex values per lane (N / B, 1/2/4)
//   4 = FFT_BITS log2(B)
//   5 = FFT_WG  workgroup size (same value as constant 0, for array sizing)

layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 1) const uint FFT_N = 32;
layout(constant_id = 2) const uint FFT_B = 32;
layout(constant_id = 3) const uint FFT_A = 1;
layout(constant_id = 4) const uint FFT_BITS = 5;
layout(constant_id = 5) const uint FFT_WG = 256;

layout(push_constant) uniform parameter {
    uint W;
    uint H;
    uint C;
    uint Wf;
    uint r4;
    uint r2;
    uint r3;
    uint r5;
    uint r7;
    uint inv;
    float scale;
    uint pad0;
} p;

shared vec2 fft_wtw[FFT_N];

const float FFT_TWO_PI = 6.283185307179586476925286766559;

vec2 fft_cmul(vec2 a, vec2 b) {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

uint fft_brev(uint p) {
    uint r = 0u;
    for (uint i = 0u; i < FFT_BITS; ++i) {
        r = (r << 1) | (p & 1u);
        p >>= 1;
    }
    return r;
}

// Fill the per-workgroup twiddle table with W_N^t = exp(sgn * 2*pi*i * t/N).
void fft_fill_twiddles(uint tid, uint wg, float sgn) {
    for (uint t = tid; t < FFT_N; t += wg) {
        float a = sgn * FFT_TWO_PI * float(t) / float(FFT_N);
        fft_wtw[t] = vec2(cos(a), sin(a));
    }
}

// B-point DFT across lanes on one lane-local component (value v). `p` is the
// position inside the B-lane group and `sub_base` is the group's first
// invocation index inside the hardware subgroup. Reads fft_wtw.
vec2 fft_warp_b(vec2 v, uint p, uint sub_base, uint br) {
    // bit-reverse the lane order (DIT expects x[bitrev(p)] at lane p)
    v = subgroupShuffle(v, sub_base + br);
    for (uint len = 2u; len <= FFT_B; len <<= 1u) {
        const uint hlen = len >> 1;
        const uint bit = p & hlen;
        const uint partner = p ^ hlen;
        const uint jj = p & (hlen - 1u);
        vec2 other = subgroupShuffle(v, sub_base + partner);
        vec2 tw = fft_wtw[(FFT_N / len) * jj]; // W_N^((N/len)*jj) = W_len^jj
        vec2 u = (bit == 0u) ? v : other;
        vec2 w = (bit == 0u) ? other : v;
        vec2 wv = fft_cmul(w, tw);
        v = (bit == 0u) ? (u + wv) : (u - wv);
    }
    return v;
}

// Step 2 twiddles + local A-point DFT (A in {1,2,4}) over the lane-local
// components. sgn is the transform direction sign.
struct fft_lane4 {
    vec2 v0;
    vec2 v1;
    vec2 v2;
    vec2 v3;
};

fft_lane4 fft_finish_lane(fft_lane4 x, uint p, float sgn) {
    // step 2: W_N^(j*p)
    if (FFT_A > 1u) {
        x.v1 = fft_cmul(x.v1, fft_wtw[p]);
    }
    if (FFT_A > 2u) {
        x.v2 = fft_cmul(x.v2, fft_wtw[2u * p]);
        x.v3 = fft_cmul(x.v3, fft_wtw[3u * p]);
    }
    // step 3: local A-point DFT (direct radix formulas, natural input order)
    if (FFT_A == 2u) {
        vec2 a0 = x.v0 + x.v1;
        vec2 a1 = x.v0 - x.v1;
        x.v0 = a0;
        x.v1 = a1;
    } else if (FFT_A == 4u) {
        vec2 t0 = x.v0 + x.v2;
        vec2 t1 = x.v0 - x.v2;
        vec2 t2 = x.v1 + x.v3;
        vec2 t3 = fft_cmul(x.v1 - x.v3, vec2(0.0, sgn)); // W_4 = (0, sgn)
        x.v0 = t0 + t2;
        x.v2 = t0 - t2;
        x.v1 = t1 + t3;
        x.v3 = t1 - t3;
    }
    return x;
}
