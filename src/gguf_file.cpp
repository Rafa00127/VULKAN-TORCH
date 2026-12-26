#include "gguf_file.h"

#include "ggml.h"
#include "gguf.h"

#include "memory.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace vt {

GgufFile::GgufFile(const std::string& path, Device dev, size_t arena_bytes)
    : path_(path), dev_(dev) {
    gguf_init_params gp = {true /*no_alloc*/, &meta_};
    gguf_ = gguf_init_from_file(path.c_str(), gp);
    if (gguf_ == nullptr || meta_ == nullptr) {
        throw std::runtime_error("GgufFile: failed to open " + path);
    }
    data_offset_ = gguf_get_data_offset(gguf_);

    // Sum actual tensor storage (with 16-byte alignment padding per tensor) so
    // small models allocate an exact-fit buffer instead of wasting a 1 GiB arena
    // when callers pass a large chunk cap.
    size_t total_needed = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gguf_);
    for (int64_t i = 0; i < n_tensors; ++i) {
        ggml_tensor* t = ggml_get_tensor(meta_, gguf_get_tensor_name(gguf_, i));
        if (t != nullptr) {
            const size_t aligned = (ggml_nbytes(t) + 15) & ~size_t(15);
            total_needed += aligned + 16;
        }
    }

    // Chunk arenas so no single Vulkan buffer exceeds the device limit.
    const size_t max_alloc = ggml_backend_get_max_size(dev.backend());
    size_t cap = arena_bytes;
    if (max_alloc > 0 && max_alloc < cap) cap = max_alloc;
    if (total_needed > 0 && total_needed < cap) cap = total_needed;
    arena_cap_ = cap;
}

GgufFile::~GgufFile() {
    if (gguf_ != nullptr) gguf_free(gguf_);
    if (meta_ != nullptr) ggml_free(meta_);
}

ggml_tensor* GgufFile::find(const std::string& name) const {
    return ggml_get_tensor(meta_, name.c_str());
}

std::vector<std::string> GgufFile::names() const {
    std::vector<std::string> out;
    const int64_t n = gguf_get_n_tensors(gguf_);
    out.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) out.emplace_back(gguf_get_tensor_name(gguf_, i));
    return out;
}

bool GgufFile::has(const std::string& name) const { return find(name) != nullptr; }

int GgufFile::count() const { return static_cast<int>(gguf_get_n_tensors(gguf_)); }

const char* GgufFile::name_at(int i) const { return gguf_get_tensor_name(gguf_, i); }

std::vector<int64_t> GgufFile::shape(const std::string& name) const {
    ggml_tensor* t = find(name);
    if (t == nullptr) throw std::runtime_error("GgufFile: no tensor " + name);
    const int nd = ggml_n_dims(t);
    std::vector<int64_t> s;
    s.reserve(nd);
    for (int i = nd - 1; i >= 0; --i) s.push_back(t->ne[i]);
    return s;
}

std::string GgufFile::type_name(const std::string& name) const {
    ggml_tensor* t = find(name);
    if (t == nullptr) throw std::runtime_error("GgufFile: no tensor " + name);
    return ggml_type_name(t->type);
}

size_t GgufFile::nbytes(const std::string& name) const {
    ggml_tensor* t = find(name);
    if (t == nullptr) throw std::runtime_error("GgufFile: no tensor " + name);
    return ggml_nbytes(t);
}

Tensor GgufFile::tensor(const std::string& name) {
    ggml_tensor* t = find(name);
    if (t == nullptr) throw std::runtime_error("GgufFile: no tensor " + name);

    const size_t bytes = ggml_nbytes(t);
    const size_t need = bytes + 16;
    if (mems_.empty() || mems_.back()->remaining() < need) {
        mems_.push_back(std::make_shared<Memory>(dev_, std::max(arena_cap_, need)));
    }
    std::vector<int64_t> pt_shape = shape(name);
    Tensor out = mems_.back()->tensor(pt_shape, t->type, nullptr, 0);

    const int64_t id = gguf_find_tensor(gguf_, name.c_str());
    const size_t offset = data_offset_ + gguf_get_tensor_offset(gguf_, id);

    // std::ifstream's narrow-path ctor uses the ANSI codepage on Windows, so a
    // UTF-8 path (e.g. a Chinese-named model dir) fails to open here even though
    // gguf_init_from_file (via ggml_fopen) already opened it. u8path gives the
    // wide path the CRT needs.
    std::ifstream in(std::filesystem::u8path(path_), std::ios::binary);
    if (!in) throw std::runtime_error("GgufFile: cannot reopen " + path_);
    in.seekg(static_cast<std::streamoff>(offset));

    constexpr size_t CHUNK = 1u << 20;  // 1 MiB
    std::vector<char> buf(std::min(CHUNK, bytes));
    for (size_t off = 0; off < bytes; off += buf.size()) {
        const size_t n = std::min(buf.size(), bytes - off);
        in.read(buf.data(), static_cast<std::streamsize>(n));
        if (static_cast<size_t>(in.gcount()) != n) {
            throw std::runtime_error("GgufFile: short read for " + name);
        }
        ggml_backend_tensor_set(out.raw(), buf.data(), off, n);
    }
    return out;
}

Tensor GgufFile::tensor_as(const std::string& name, ggml_type target_type) {
    ggml_tensor* t = find(name);
    if (t == nullptr) throw std::runtime_error("GgufFile: no tensor " + name);
    if (t->type == target_type) return tensor(name);

    const bool src_ok = (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32);
    const bool dst_ok = (target_type == GGML_TYPE_F32 || target_type == GGML_TYPE_F16);
    if (!src_ok || !dst_ok) {
        throw std::runtime_error("GgufFile::tensor_as: unsupported conversion for " + name +
                                 " (" + ggml_type_name(t->type) + " -> " + ggml_type_name(target_type) + ")");
    }

    const int64_t ne = ggml_nelements(t);
    const size_t src_bytes = ggml_nbytes(t);
    const size_t dst_bytes = static_cast<size_t>(ne) * ggml_type_size(target_type);
    const size_t need = dst_bytes + 16;
    if (mems_.empty() || mems_.back()->remaining() < need) {
        mems_.push_back(std::make_shared<Memory>(dev_, std::max(arena_cap_, need)));
    }
    Tensor out = mems_.back()->tensor(shape(name), target_type, nullptr, 0);

    const int64_t id = gguf_find_tensor(gguf_, name.c_str());
    const size_t offset = data_offset_ + gguf_get_tensor_offset(gguf_, id);

    std::ifstream in(std::filesystem::u8path(path_), std::ios::binary);
    if (!in) throw std::runtime_error("GgufFile: cannot reopen " + path_);
    in.seekg(static_cast<std::streamoff>(offset));

    std::vector<uint8_t> raw(src_bytes);
    in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(src_bytes));
    if (static_cast<size_t>(in.gcount()) != src_bytes) {
        throw std::runtime_error("GgufFile: short read for " + name);
    }

    std::vector<float> tmp_f32;
    const float* f32_ptr = nullptr;
    if (t->type == GGML_TYPE_F32) {
        f32_ptr = reinterpret_cast<const float*>(raw.data());
    } else if (t->type == GGML_TYPE_BF16) {
        tmp_f32.resize(static_cast<size_t>(ne));
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(raw.data()), tmp_f32.data(), ne);
        f32_ptr = tmp_f32.data();
    } else {
        tmp_f32.resize(static_cast<size_t>(ne));
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()), tmp_f32.data(), ne);
        f32_ptr = tmp_f32.data();
    }

    if (target_type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(out.raw(), f32_ptr, 0, dst_bytes);
    } else {
        std::vector<ggml_fp16_t> dst_f16(static_cast<size_t>(ne));
        ggml_fp32_to_fp16_row(f32_ptr, dst_f16.data(), ne);
        ggml_backend_tensor_set(out.raw(), dst_f16.data(), 0, dst_bytes);
    }
    return out;
}

Tensor GgufFile::concat_rows(const std::vector<std::string>& names) {
    if (names.empty()) throw std::runtime_error("GgufFile::concat_rows: empty list");
    ggml_tensor* first = find(names[0]);
    if (first == nullptr) throw std::runtime_error("GgufFile::concat_rows: no tensor " + names[0]);
    const ggml_type type = first->type;
    const int64_t ne0 = first->ne[0];
    int64_t total_rows = 0;
    size_t total_bytes = 0;
    for (const auto& name : names) {
        ggml_tensor* t = find(name);
        if (t == nullptr) throw std::runtime_error("GgufFile::concat_rows: no tensor " + name);
        if (t->type != type || t->ne[0] != ne0 || ggml_n_dims(t) != 2) {
            throw std::runtime_error("GgufFile::concat_rows: shape/type mismatch at " + name);
        }
        total_rows += t->ne[1];
        total_bytes += ggml_nbytes(t);
    }

    const size_t need = total_bytes + 16;
    if (mems_.empty() || mems_.back()->remaining() < need) {
        mems_.push_back(std::make_shared<Memory>(dev_, std::max(arena_cap_, need)));
    }
    Tensor out = mems_.back()->tensor({total_rows, ne0}, type, nullptr, 0);

    std::ifstream in(std::filesystem::u8path(path_), std::ios::binary);
    if (!in) throw std::runtime_error("GgufFile::concat_rows: cannot reopen " + path_);

    constexpr size_t CHUNK = 1u << 20;
    std::vector<char> buf(std::min(CHUNK, total_bytes));
    size_t dst_off = 0;
    for (const auto& name : names) {
        ggml_tensor* t = find(name);
        const size_t bytes = ggml_nbytes(t);
        const int64_t id = gguf_find_tensor(gguf_, name.c_str());
        const size_t offset = data_offset_ + gguf_get_tensor_offset(gguf_, id);
        in.seekg(static_cast<std::streamoff>(offset));
        for (size_t off = 0; off < bytes; off += buf.size()) {
            const size_t n = std::min(buf.size(), bytes - off);
            in.read(buf.data(), static_cast<std::streamsize>(n));
            if (static_cast<size_t>(in.gcount()) != n) {
                throw std::runtime_error("GgufFile::concat_rows: short read for " + name);
            }
            ggml_backend_tensor_set(out.raw(), buf.data(), dst_off + off, n);
        }
        dst_off += bytes;
    }
    return out;
}

}  // namespace vt
