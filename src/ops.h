#pragma once

#include "tensor.h"

#include <vector>

namespace vt {

// All ops append nodes to the current Graph (see Graph::Scope) and return a
// handle. Nothing is computed until a Tensor is materialized (to_host).

Tensor matmul(const Tensor& a, const Tensor& b);  // a @ b, PyTorch semantics (2D)
// Batched matrix multiply (2D/3D/4D): PT [..., M, K] @ PT [..., K, N] -> PT [..., M, N]
// with ggml broadcasting on leading batch dims. Operands must be unquantized.
Tensor bmm(const Tensor& a, const Tensor& b);
Tensor mul_mat(const Tensor& a, const Tensor& b);  // raw ggml_mul_mat(a, b)

Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);
Tensor scale(const Tensor& a, float s);
Tensor scale_bias(const Tensor& a, float s, float b);  // a*s + b (scalars)

// View / shape ops
Tensor transpose(const Tensor& a);                                   // swap last two dims
Tensor contiguous(const Tensor& a);                                  // materialize a dense copy
Tensor reshape(const Tensor& a, const std::vector<int64_t>& shape);  // PyTorch-order shape
Tensor repeat(const Tensor& a, const std::vector<int64_t>& shape);

// Activations
Tensor gelu(const Tensor& a);
Tensor gelu_erf(const Tensor& a);  // exact erf GELU (matches torch F.gelu / nn.GELU())
Tensor relu(const Tensor& a);
Tensor sigmoid(const Tensor& a);
Tensor exp(const Tensor& a);
Tensor elu(const Tensor& a);
Tensor silu(const Tensor& a);
Tensor tanh(const Tensor& a);
Tensor soft_max(const Tensor& a);
Tensor softplus(const Tensor& a);

// Elementwise math (IndexTTS / BigVGAN)
Tensor sin(const Tensor& a);
Tensor cos(const Tensor& a);
Tensor sqrt(const Tensor& a);
Tensor sqr(const Tensor& a);

// Linear / norms
Tensor linear(const Tensor& x, const Tensor& w);  // x @ w^T, w is [out, in]
Tensor rms_norm(const Tensor& a, float eps);
Tensor layer_norm(const Tensor& a, float eps);
Tensor group_norm(const Tensor& a, int n_groups, float eps);

// Attention masking: a[i, j] = -inf where j > i + n_past
Tensor diag_mask_inf(const Tensor& a, int n_past);

// Reductions / indexing / mixing
Tensor concat(const Tensor& a, const Tensor& b, int64_t pt_dim);
Tensor argmax(const Tensor& a);                    // along last dim -> I32 [.., 1]
Tensor get_rows(const Tensor& a, const Tensor& ids);
Tensor sum_rows(const Tensor& a);                  // sum along last dim
Tensor cast(const Tensor& a, ggml_type type);
Tensor cpy(const Tensor& a, const Tensor& dst);

// Scatter rows: dst[idx[i]] = src[i]. `dst` must be a contiguous-rows view (e.g.
// a layer slice of the KV cache); `src` has ne1 == len(idx). Use instead of cpy
// when the destination row depends on runtime state (n_past), so a captured
// graph stays valid across positions.
Tensor set_rows(const Tensor& dst, const Tensor& src, const Tensor& idx);

// Raw view / permute (ggml ne-space; escape hatch for layout-heavy code).
Tensor view_1d(const Tensor& a, int64_t ne0, size_t offset);
Tensor view_2d(const Tensor& a, int64_t ne0, int64_t ne1, size_t nb1, size_t offset);
Tensor view_3d(const Tensor& a, int64_t ne0, int64_t ne1, int64_t ne2, size_t nb1, size_t nb2,
               size_t offset);
Tensor view_4d(const Tensor& a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, size_t nb1,
               size_t nb2, size_t nb3, size_t offset);
Tensor permute_pt(const Tensor& a, int pt_axis0, int pt_axis1, int pt_axis2, int pt_axis3);

// Attention / rope
Tensor rope(const Tensor& a, const Tensor& pos, int n_dims, int mode, int n_ctx_orig,
            float freq_base, float freq_scale, float ext_factor, float attn_factor,
            float beta_fast, float beta_slow);
// Multi-section RoPE (ggml_rope_multi). `sections` splits the first n_dims/2
// frequencies into 4 groups, each rotated by its own position row of `pos`; that is
// what makes this "multi", and it is why `pos` here is 2D ([n_dims/2 pairs, n_sec])
// instead of the 1D positions `rope` takes. modes:
//   GGML_ROPE_TYPE_MROPE (8)  - sections [t, h, w, 0], Qwen-VL style
//   GGML_ROPE_TYPE_VISION (24) - sections [h, w, 0, 0]... see ggml.h; the vision
//     variant restarts the theta index at each section while MROPE does not.
Tensor rope_multi(const Tensor& a, const Tensor& pos, int n_dims, const int sections[4], int mode,
                  int n_ctx_orig, float freq_base, float freq_scale, float ext_factor,
                  float attn_factor, float beta_fast, float beta_slow);
// q/k/v PT [nh, T, hd] (ggml ne=[hd,T,nh]); result PT [T, nh, hd] (ne=[hd,nh,T]).
// Input and output dim order differ -- matches ggml_flash_attn_ext. mask may be
// undefined.
Tensor flash_attn(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& mask,
                  float scale, float max_bias, float logit_softcap);

// Custom ops from this ggml fork (conv / activations)
// conv1d: DEFAULT native fused GGML_OP_CONV_1D (Vulkan cm1 shader conv1d.comp,
//   or CPU direct loop) in this API's time-major PT [T, Cin] layout.
//   x:[T, Cin], w:[Cout, Cin, K] -> [T_out, Cout]. The old im2col_rafa + mul_mat
//   composition is LEGACY fallback only (CUDA/HIP, non-cm1 Vulkan, VT_VK_NO_CONV1D=1).
Tensor conv1d(const Tensor& x, const Tensor& w, int stride, int pad, int dilation,
              int groups = 1);
// depthwise conv1d (stock ggml_conv_1d_dw, groups == Cin). x: PT [T, C];
//   w: PT [C, 1, K] -> PT [T_out, C] (same layout as conv1d).
Tensor conv1d_dw(const Tensor& x, const Tensor& w, int stride, int pad, int dilation);
// conv2d: routed to the native fused GGML_OP_CONV_2D kernel (ggml_conv_2d_direct,
//   implicit GEMM in conv2d_mm.comp / cm1 coopmat) instead of the old ggml_conv_2d
//   im2col + mul_mat composite. Measured 22/22 shapes faster (1.23-6.81x, 55-62 TFLOPS
//   at large sizes vs 7-37), and no im2col tensor is allocated. a (kernel): PT
//   [OC, IC, KH, KW]; b (data): PT [N, IC, IH, IW] -> PT [N, OC, OH, OW].
Tensor conv2d(const Tensor& a, const Tensor& b, int s0, int s1, int p0, int p1, int d0, int d1);
// Alias of conv2d (which now always uses the fused native kernel). Kept because
// existing callers (ocr_vt, manga_vt, acemusic_vt) name it explicitly.
Tensor conv2d_direct(const Tensor& a, const Tensor& b, int s0, int s1, int p0, int p1, int d0,
                     int d1);
// Legacy name from the im2col era, when the output width had to be split so the
// materialised im2col tensor stayed under the backend's 2 GiB per-buffer limit. conv2d
// is now fused and allocates no im2col, so this is an alias of conv2d and ``n_tiles``
// is ignored. Signature kept for API/ABI compatibility.
Tensor conv2d_tiled(const Tensor& a, const Tensor& b, int s0, int s1, int p0, int p1, int d0,
                    int d1, int n_tiles = 0);
// conv_transpose_1d: DEFAULT native fused polyphase cm1 kernel on Vulkan
//   (conv_transpose_1d.comp, polyphase phases across grid.x), with model weight
//   w_perm [K*OC, IC] (pre-permuted). x:[T, Cin] -> PT [OC, T_out]. The old
//   mul_mat + col2im_1d composition is LEGACY fallback only (CPU/HIP/non-cm1
//   Vulkan / VT_VK_NO_CT1D=1); the hand-written ggml_conv_transpose_1d op is
//   numerically wrong here and is not exposed.
Tensor conv_transpose_1d(const Tensor& x, const Tensor& w_perm, int stride, int oc);
// LEGACY utility: the original 1D im2col shader (im2col_rafa.comp). Not used by
//   the default conv1d route anymore (native GGML_OP_CONV_1D); kept for explicit
//   callers (e.g. Higgs DAC tail single-output conv) and legacy fallback.
Tensor im2col_rafa(const Tensor& x, int K, int s0, int p0, int d0, ggml_type dst_type);
Tensor snake_1d(const Tensor& x, const Tensor& alpha);
// LEGACY utility: scatter [K*OC, T] -> [T_out, OC]; only used by the legacy
//   conv_transpose_1d fallback (CPU/HIP/non-cm1 Vulkan / VT_VK_NO_CT1D=1).
Tensor col2im_1d(const Tensor& col, int s0, int oc, int p0);

// depthwise conv2d (stock ggml_conv_2d_dw, groups == C). a (kernel): PT [C, 1, KH, KW];
//   b (data): PT [N, C, IH, IW] -> PT [N, C, OH, OW].
Tensor conv2d_dw(const Tensor& a, const Tensor& b, int s0, int s1, int p0, int p1, int d0, int d1);
// conv_transpose_2d (no padding, single stride).
//   a (kernel): PT [IC, OC, KH, KW]; b (data): PT [N, IC, IH, IW] -> PT [N, OC, OH, OW].
//   On Vulkan cm1 GPUs the backend transparently lowers GGML_OP_CONV_TRANSPOSE_2D to
//   the polyphase kernels (conv_transpose_2d.comp general, conv_transpose_2d_ks.comp
//   when KH==KW==stride): phase decomposition removes the s^2 masked-out MACs of the
//   stock output-space implicit GEMM; measured 28/28 shapes faster (geomean 2.3x,
//   OCR DB-head conv_final 0.64 -> 0.032 ms). Other backends keep ggml's stock code.
Tensor conv_transpose_2d(const Tensor& a, const Tensor& b, int stride);
// 2D pooling. op: 0 = max, 1 = avg. a: PT [N, C, IH, IW] -> PT [N, C, OH, OW].
Tensor pool_2d(const Tensor& a, int op, int k0, int k1, int s0, int s1, float p0, float p1);
// nearest/lanczos upscale by an integer factor (stock ggml_upscale, mode: 0 nearest, 1 bilinear).
Tensor upsample(const Tensor& a, int scale_factor, int mode);
// zero-pad the END of each ggml dim (ne0=W, ne1=H, ...); p0 pads W, p1 pads H.
Tensor pad(const Tensor& a, int p0, int p1, int p2, int p3);
// Asymmetric zero/circular pad on both sides of each ggml dim (ne0..ne3).
// Native on Vulkan GPU (e.g. causal Conv1d left-padding on time dim).
Tensor pad_ext(const Tensor& a, int lp0, int rp0, int lp1, int rp1,
               int lp2 = 0, int rp2 = 0, int lp3 = 0, int rp3 = 0, bool circular = false);
// 1D reflection pad along ggml ne0 (left p0, right p1).
Tensor pad_reflect_1d(const Tensor& a, int p0, int p1);
// 2D reflection pad along ggml ne0 (W: lp0, rp0) and ne1 (H: lp1, rp1), single GPU dispatch.
Tensor pad_reflect_2d(const Tensor& a, int lp0, int rp0, int lp1, int rp1);
// elementwise clamp  min(a, max) -> [min_v, max_v].
Tensor clamp(const Tensor& a, float min_v, float max_v);

// Existing ggml ops exposed for Qwen3.5 / GDN / ACE Music
Tensor gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v,
                       const Tensor& g, const Tensor& beta, const Tensor& state);
Tensor l2_norm(const Tensor& a, float eps = 1e-6f);
Tensor swiglu(const Tensor& a);
Tensor swiglu_split(const Tensor& a, const Tensor& b);

// Fused custom Vulkan/CPU ops for ACE Music / Qwen3.5 / Qwen-Image 2.1
Tensor snake_beta(const Tensor& x, const Tensor& alpha, const Tensor& inv_beta);
Tensor d2s_crop_add(const Tensor& h, const Tensor& shortcut, const Tensor& bias,
                    int st, int sf, int t0, int f0);
Tensor rms_norm_gated(const Tensor& x, const Tensor& weight, const Tensor& z, float eps = 1e-6f);
Tensor rms_norm_rope_pe(const Tensor& x, const Tensor& weight, const Tensor& pe,
                        float eps = 1e-6f, bool transpose_nh = false, bool out_f16 = false);
Tensor adaln_mod(const Tensor& x, const Tensor& scale_prefix, const Tensor& scale_target,
                 int prefix_len = 0, float eps = 1e-6f);
Tensor gated_residual(const Tensor& x, const Tensor& y, const Tensor& gate_prefix,
                      const Tensor& gate_target, int prefix_len = 0);
Tensor rms_norm_nchw(const Tensor& x, const Tensor& gamma, float eps = 1e-12f, bool silu = false);
// Dynamic per-row symmetric INT8 quantization (optional ConvRot Regular-Hadamard-256 when rot_size=256).
// x: F32/F16 PT [..., N, K] -> I8 PT [..., N, K+16] (packed codes + fp32 row scale at offset K).
Tensor quantize_row_i8(const Tensor& x, int rot_size = 0);
// Fused SwiGLU(gate_up) + dynamic per-row INT8 quantize (+ optional ConvRot H256).
// x: F32/F16 PT [..., N, 2*K] -> I8 PT [..., N, K+16].
Tensor swiglu_quantize_row_i8(const Tensor& x, int rot_size = 0);
// Fused AdaLN-Mod + dynamic per-row INT8 quantize (+ optional ConvRot H256).
// x: F32/F16 PT [..., N, K], scale_prefix/scale_target: F32 [K] -> I8 PT [..., N, K+16].
Tensor adaln_mod_quantize_row_i8(const Tensor& x, const Tensor& scale_prefix,
                                 const Tensor& scale_target, int prefix_len = 0,
                                 float eps = 1e-6f, int rot_size = 0);
// Native SINT8 x SINT8 -> SINT32 Cooperative Matrix GEMM with fused scale & optional bias epilogue.
// x_q: I8 PT [..., N, K] (with x_scale) or packed [..., N, K+16] (with empty x_scale)
// w_q: I8 PT [M, K], w_scale: F32 [M] or [1], bias: optional F32 [M].
// Returns F32 or F16 PT [..., N, M].
Tensor mul_mat_i8(const Tensor& w_q, const Tensor& x_q, const Tensor& w_scale,
                  const Tensor* x_scale = nullptr, const Tensor* bias = nullptr,
                  bool out_f16 = false);
// Convenience W8A8 linear: quantize_row_i8(x, rot_size) -> mul_mat_i8(w_q, x_packed, w_scale, nullptr, bias).
Tensor int8_linear(const Tensor& x, const Tensor& w_q, const Tensor& w_scale,
                   const Tensor* bias = nullptr, int rot_size = 0, bool out_f16 = false);

// 2D real FFT pair (ortho rfft2 / irfft2). r2c: PT [C,H,W] -> PT [2C,Wf,H]
// ([all Re | all Im], spatial axes swapped); c2r: inverse back to [C,H,W].
// Transform lengths must be 7-smooth (factors 2,3,5,7) and <= GGML_FFT_MAX_N.
Tensor fft_r2c_2d(const Tensor& a);
Tensor fft_c2r_2d(const Tensor& a);

// MoE routing & indirect expert ops (ggml-vulkan fuses MUL_MAT_ID+ADD_ID+MUL
// and SOFTMAX/SIGMOID+ARGSORT+VIEW into topk_moe automatically).
// mul_mat_id: as [n_experts, out, in], b [n_tokens, n_used_or_1, in],
//   ids I32 [n_tokens, n_used] -> [n_tokens, n_used, out].
Tensor mul_mat_id(const Tensor& as, const Tensor& b, const Tensor& ids);
// add_id: a [n_tokens, n_used, out], b [n_experts, out], ids I32 [n_tokens, n_used].
Tensor add_id(const Tensor& a, const Tensor& b, const Tensor& ids);
// argsort along last dim -> I32 indices. order: 0 = ASC, 1 = DESC.
Tensor argsort(const Tensor& a, int order = 0);
// top-k via argsort(DESC) + view (triggers ggml-vulkan topk_moe fusion).
Tensor argsort_top_k(const Tensor& a, int k);
// native GGML_OP_TOP_K along last dim -> I32 indices (unordered).
Tensor top_k(const Tensor& a, int k);
// DeepSeek-V3 / Ling-V3 group-limited MoE top-k selection -> I32 indices [..., top_k].
Tensor moe_group_topk(const Tensor& scores, int top_k, int n_group, int topk_group, int group_topk_n = 2);

}  // namespace vt
