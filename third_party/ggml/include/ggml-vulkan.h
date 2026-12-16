#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_VK_NAME "Vulkan"
#define GGML_VK_MAX_DEVICES 16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_vk_init(size_t dev_num);

GGML_BACKEND_API bool ggml_backend_is_vk(ggml_backend_t backend);
// 1 when the fused 2D conv (GGML_OP_CONV_2D) runs on matrix cores on this backend.
// A capability, not a policy: callers use it to pick between the fused conv and the
// im2col one (the fused path only wins where this is 1). Also reachable through
// ggml_backend_vk_reg()'s get_proc_address, for backends loaded dynamically.
GGML_BACKEND_API int  ggml_backend_vk_conv_coopmat_available(ggml_backend_t backend);
// 1 when GGML_OP_CONV_TRANSPOSE_1D accepts the pre-permuted w_perm layout
// (op_params[3] == 1) on this backend (native polyphase coopmat kernel).
GGML_BACKEND_API int  ggml_backend_vk_conv_transpose_1d_available(ggml_backend_t backend);
GGML_BACKEND_API int  ggml_backend_vk_get_device_count(void);
GGML_BACKEND_API void ggml_backend_vk_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_vk_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_buffer_type(size_t dev_num);
// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_host_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_vk_reg(void);

#ifdef  __cplusplus
}
#endif
