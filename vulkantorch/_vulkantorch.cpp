#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gguf_file.h"
#include "graph.h"
#include "memory.h"
#include "ops.h"
#include "runtime.h"
#include "tensor.h"

namespace py = pybind11;
using namespace vt;

static void check_c_contiguous(const py::buffer_info& info, const char* who) {
    py::ssize_t expected = info.itemsize;
    for (py::ssize_t i = info.ndim - 1; i >= 0; --i) {
        if (info.shape[i] > 1 && info.strides[i] != expected) {
            throw std::runtime_error(std::string(who) + ": buffer must be C-contiguous");
        }
        expected *= info.shape[i];
    }
}

PYBIND11_MODULE(_vulkantorch, m) {
    m.doc() = "vulkantorch: a minimal PyTorch-style tensor library on ggml-vulkan";

    // Device capability, probed once through a throwaway backend. Lives outside
    // Runtime so a caller can ask before it owns a device (the conv router does).
    // The ggml Vulkan device itself is cached, so this does not re-init the GPU.
    m.def("conv_coopmat_available", [] {
        static const bool available = [] {
            ggml_backend_load_all();
            ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (dev == nullptr) return false;
            ggml_backend_t backend = ggml_backend_dev_init(dev, "queue=0");
            if (backend == nullptr) return false;
            const bool ok = Device(backend, "probe").conv_coopmat();
            ggml_backend_free(backend);
            return ok;
        }();
        return available;
    }, "True when the GPU backend runs the fused conv2d (conv2d_direct) on matrix "
       "cores. Only then does routing a convolution to it beat conv2d/conv2d_tiled; "
       "a device-specific fact, not a routing policy.");

    py::class_<Device>(m, "Device")
        .def("name", [](const Device& d) { return d.name(); })
        .def("conv_coopmat", &Device::conv_coopmat,
             "True when the backend runs the fused conv2d on matrix cores. Only on such "
             "a device does routing a convolution to conv2d_direct beat conv2d/conv2d_tiled.")
        .def("queue_index", &Device::queue_index,
             "Hardware compute queue index assigned to this backend (-1 if unknown/CPU).")
        .def("queue_count", &Device::queue_count,
             "Total hardware compute queues allocated on this physical device.")
        .def("__repr__", [](const Device& d) { return "Device(" + d.name() + ")"; });

    py::class_<Event>(m, "Event")
        .def("defined", &Event::defined)
        .def("synchronize", [](const Event& e) {
            py::gil_scoped_release release;
            e.synchronize();
        }, "Wait on the CPU until GPU work recorded before this event has finished.");

    py::class_<PinnedBuffer>(m, "PinnedBuffer", py::buffer_protocol())
        .def_buffer([](PinnedBuffer& pb) -> py::buffer_info {
            return py::buffer_info(
                pb.data(),
                sizeof(uint8_t),
                py::format_descriptor<uint8_t>::format(),
                1,
                {static_cast<py::ssize_t>(pb.size())},
                {sizeof(uint8_t)});
        })
        .def_property_readonly("nbytes", &PinnedBuffer::size)
        .def_property_readonly("is_pinned", &PinnedBuffer::is_pinned)
        .def("__len__", &PinnedBuffer::size);

    py::class_<Stream>(m, "Stream")
        .def("name", &Stream::name)
        .def("gpu", &Stream::gpu)
        .def("cpu", &Stream::cpu)
        .def("queue_index", &Stream::queue_index)
        .def("queue_count", &Stream::queue_count)
        .def("graph_cache_hits", &Stream::graph_cache_hits)
        .def("graph_cache_captures", &Stream::graph_cache_captures)
        .def("synchronize", [](const Stream& s) {
            py::gil_scoped_release release;
            s.synchronize();
        })
        .def("create_event", &Stream::create_event)
        .def("alloc_pinned", [](const Stream& s, size_t bytes) {
            py::gil_scoped_release release;
            return s.alloc_pinned(bytes);
        }, py::arg("nbytes"))
        .def("record_event", [](const Stream& s, Event& ev) {
            py::gil_scoped_release release;
            s.record_event(ev);
        }, py::arg("event"))
        .def("wait_event", [](const Stream& s, Event& ev) {
            py::gil_scoped_release release;
            s.wait_event(ev);
        }, py::arg("event"))
        .def("copy_tensor", [](const Stream& s, const Tensor& src, const Tensor& dst) {
            py::gil_scoped_release release;
            s.copy_tensor(src, dst);
        }, py::arg("src"), py::arg("dst"))
        .def("copy_tensor_bytes",
             [](const Stream& s, const Tensor& src, size_t src_offset,
                const Tensor& dst, size_t dst_offset, size_t nbytes) {
                 py::gil_scoped_release release;
                 s.copy_tensor_bytes(src, src_offset, dst, dst_offset, nbytes);
             },
             py::arg("src"), py::arg("src_offset"), py::arg("dst"), py::arg("dst_offset"),
             py::arg("nbytes"))
        .def("__repr__", [](const Stream& s) {
            return "Stream(" + std::string(s.name()) + ", queue=" +
                   std::to_string(s.queue_index()) + "/" + std::to_string(s.queue_count()) + ")";
        });

    py::class_<Runtime>(m, "Runtime")
        .def(py::init<int>(), py::arg("queue_index") = -1)
        .def("name", &Runtime::name)
        .def("gpu", &Runtime::gpu)
        .def("cpu", &Runtime::cpu)
        .def("create_stream",
             [](const Runtime& rt, int queue_index) {
                 py::gil_scoped_release release;
                 return rt.create_stream(queue_index);
             },
             py::arg("queue_index") = -1,
             "Spawn an independent execution stream on the same physical GPU. "
             "Streams share device-resident read-only weights with zero duplication.")
        .def("queue_index", &Runtime::queue_index)
        .def("queue_count", &Runtime::queue_count)
        .def("graph_cache_hits", &Runtime::graph_cache_hits)
        .def("graph_cache_captures", &Runtime::graph_cache_captures)
        .def("synchronize", [](const Runtime& rt) {
            py::gil_scoped_release release;
            rt.synchronize();
        })
        .def("create_event", &Runtime::create_event)
        .def("alloc_pinned", [](const Runtime& rt, size_t bytes) {
            py::gil_scoped_release release;
            return rt.alloc_pinned(bytes);
        }, py::arg("nbytes"))
        .def("record_event", [](const Runtime& rt, Event& ev) {
            py::gil_scoped_release release;
            rt.record_event(ev);
        }, py::arg("event"))
        .def("wait_event", [](const Runtime& rt, Event& ev) {
            py::gil_scoped_release release;
            rt.wait_event(ev);
        }, py::arg("event"))
        .def("copy_tensor", [](const Runtime& rt, const Tensor& src, const Tensor& dst) {
            py::gil_scoped_release release;
            rt.copy_tensor(src, dst);
        }, py::arg("src"), py::arg("dst"))
        .def("copy_tensor_bytes",
             [](const Runtime& rt, const Tensor& src, size_t src_offset,
                const Tensor& dst, size_t dst_offset, size_t nbytes) {
                 py::gil_scoped_release release;
                 rt.copy_tensor_bytes(src, src_offset, dst, dst_offset, nbytes);
             },
             py::arg("src"), py::arg("src_offset"), py::arg("dst"), py::arg("dst_offset"),
             py::arg("nbytes"));

    py::class_<Tensor>(m, "Tensor")
        .def_property_readonly("shape", &Tensor::shape)
        .def_property_readonly("numel", &Tensor::numel)
        .def_property_readonly("dim", &Tensor::dim)
        // A plain int, the same one vt.F32 / vt.F16 / vt.I32 are, so it compares
        // directly. Unlike the rest of the torch-style surface (vulkantorch/methods.py)
        // this cannot be monkeypatched from Python: nothing bound exposes the ggml type.
        .def_property_readonly(
            "dtype", [](const Tensor& t) { return static_cast<int>(t.dtype()); },
            "ggml type of this tensor (compare against vt.F32 / vt.F16 / vt.I32).")
        // GPU waits return to Python with the GIL released: a synchronous readback
        // (and compute_if_needed) can block for as long as the graph runs, and a GUI
        // thread that waits on the GIL would freeze for that whole time.
        .def("to_host", [](const Tensor& t) {
            std::vector<float> out;
            {
                py::gil_scoped_release release;
                out = t.to_host();
            }
            return out;
        })
        .def("to_bytes", [](const Tensor& t) {
            std::string out;
            {
                py::gil_scoped_release release;
                out = t.to_host_bytes();
            }
            return py::bytes(out);
        })
        .def("read_into", [](const Tensor& t, py::buffer dst) {
            py::buffer_info info = dst.request(/*writable=*/true);
            check_c_contiguous(info, "Tensor.read_into");
            const size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
            py::gil_scoped_release release;
            t.to_host_bytes_into(info.ptr, nbytes);
        }, py::arg("dst"), "Copy tensor bytes directly into a writable C-contiguous buffer (NumPy/PinnedBuffer).")
        .def("mark_output", &Tensor::mark_output)
        .def("backend_name", &Tensor::backend_name)
        .def("__repr__", &Tensor::repr);

    py::class_<Graph>(m, "Graph")
        .def(py::init<Runtime&, size_t>(), py::arg("runtime"), py::arg("max_nodes") = 16384)
        .def(py::init<Runtime&, Device, size_t>(), py::arg("runtime"), py::arg("device"),
             py::arg("max_nodes") = 16384)
        .def(py::init<Stream&, size_t>(), py::arg("stream"), py::arg("max_nodes") = 16384)
        .def(py::init<Stream&, Device, size_t>(), py::arg("stream"), py::arg("device"),
             py::arg("max_nodes") = 16384)
        .def("enter", &Graph::enter)
        .def("exit", &Graph::exit)
        .def("input", py::overload_cast<const std::vector<int64_t>&>(&Graph::input),
             py::arg("shape"))
        .def("input",
             py::overload_cast<const std::vector<int64_t>&, const std::vector<float>&>(
                 &Graph::input),
             py::arg("shape"), py::arg("data"))
        .def(
            "input",
            [](Graph& g, const std::vector<int64_t>& shape, py::buffer b) {
                py::buffer_info info = b.request();
                check_c_contiguous(info, "Graph.input");
                const size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
                return g.input(shape, info.ptr, nbytes);
            },
            py::arg("shape"), py::arg("data_bytes"))
        .def(
            "input_i32",
            [](Graph& g, const std::vector<int64_t>& shape, py::buffer b) {
                py::buffer_info info = b.request();
                check_c_contiguous(info, "Graph.input_i32");
                const size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
                return g.input_i32(shape, info.ptr, nbytes);
            },
            py::arg("shape"), py::arg("data_bytes"))
        .def("input_f16", py::overload_cast<const std::vector<int64_t>&>(&Graph::input_f16),
             py::arg("shape"))
        .def(
            "input_f16",
            [](Graph& g, const std::vector<int64_t>& shape, py::buffer b) {
                py::buffer_info info = b.request();
                check_c_contiguous(info, "Graph.input_f16");
                const size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
                return g.input_f16(shape, info.ptr, nbytes);
            },
            py::arg("shape"), py::arg("data_bytes"))
        // graph-cache replay: update a captured input, then compute()
        // compute() is one-shot; replaying a scheduler-allocated graph changes the result,
        // so use alloc_static() once after capture, then compute_static() every replay.
        .def("compute", [](Graph& g) {
            py::gil_scoped_release release;   // blocks until the GPU finishes
            g.compute();
        })
        .def("set_matmul_f32acc", &Graph::set_matmul_f32acc, py::arg("on"),
             "Use f32 accumulation for F16-weight compute (GGML_PREC_F32 on every\n"
             "MUL_MAT and FLASH_ATTN_EXT node): the Vulkan backend then runs the coopmat\n"
             "f32acc pipelines instead of the default f16acc ones, removing the\n"
             "f16-accumulator rounding error in the encoder. Small-m matmuls (matvec\n"
             "shaders, e.g. single-token decode) already accumulate in float and are\n"
             "unaffected. Set before compute()/alloc_static().")
        .def("alloc_static", [](Graph& g) {
            py::gil_scoped_release release;
            g.alloc_static();
        })
        .def("compute_static", [](Graph& g) {
            py::gil_scoped_release release;   // blocks until the GPU finishes
            g.compute_static();
        })
        .def("submit_static", [](Graph& g) {
            py::gil_scoped_release release;   // async submit; synchronize/Event before reading
            g.submit_static();
        }, "Asynchronously enqueue a static graph without blocking for GPU completion.")
        .def(
            "set_input",
            [](Graph& g, const Tensor& t, py::buffer b) {
                py::buffer_info info = b.request();
                check_c_contiguous(info, "Graph.set_input");
                const size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
                g.set_input(t.raw(), info.ptr, nbytes);
            },
            py::arg("tensor"), py::arg("data_bytes"))
        .def(
            "upload_input",
            [](Graph& g, const Tensor& t, py::buffer b) {
                py::buffer_info info = b.request();
                check_c_contiguous(info, "Graph.upload_input");
                const size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
                py::gil_scoped_release release;
                g.upload_input(t.raw(), info.ptr, nbytes);
            },
            py::arg("tensor"), py::arg("data"),
            "Directly upload a C-contiguous buffer (NumPy/PinnedBuffer/bytes) into an "
            "allocated input tensor without staging a host copy.")
        .def(
            "read_async",
            [](Graph& g, const Tensor& t, py::buffer dst) {
                py::buffer_info info = dst.request(/*writable=*/true);
                check_c_contiguous(info, "Graph.read_async");
                const size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
                py::gil_scoped_release release;
                g.read_async(t.raw(), info.ptr, nbytes);
            },
            py::arg("tensor"), py::arg("dst"),
            "Enqueue an async D2H copy into a writable buffer (zero-copy DMA with PinnedBuffer).");

    py::class_<Memory, std::shared_ptr<Memory>>(m, "Memory")
        .def(py::init([](Device dev, size_t bytes) {
                 py::gil_scoped_release release;   // Vulkan buffer allocation
                 return std::make_shared<Memory>(dev, bytes);
             }),
             py::arg("device"), py::arg("bytes"))
        .def("device", &Memory::device)
        .def("tensor",
             [](Memory& mem, const std::vector<int64_t>& shape) {
                 py::gil_scoped_release release;
                 return mem.tensor(shape);
             },
             py::arg("shape"))
        .def(
            "tensor",
            [](Memory& mem, const std::vector<int64_t>& shape, py::bytes b) {
                const std::string s = b;
                py::gil_scoped_release release;
                return mem.tensor(shape, s.data(), s.size());
            },
            py::arg("shape"), py::arg("data_bytes"))
        .def(
            "tensor",
            [](Memory& mem, const std::vector<int64_t>& shape, int dtype, py::bytes b) {
                const std::string s = b;
                py::gil_scoped_release release;
                return mem.tensor(shape, static_cast<ggml_type>(dtype), s.data(), s.size());
            },
            py::arg("shape"), py::arg("dtype"), py::arg("data_bytes"));

    py::class_<GgufFile>(m, "GgufFile")
        .def(py::init([](const std::string& path, Device dev, size_t arena_bytes) {
                 py::gil_scoped_release release;   // parses the GGUF header from disk
                 return std::make_unique<GgufFile>(path, dev, arena_bytes);
             }),
             py::arg("path"), py::arg("device"), py::arg("arena_bytes"))
        .def("names", &GgufFile::names)
        .def("has", &GgufFile::has, py::arg("name"))
        .def("shape", &GgufFile::shape, py::arg("name"))
        .def("type_name", &GgufFile::type_name, py::arg("name"))
        .def("nbytes", &GgufFile::nbytes, py::arg("name"))
        .def("tensor",
             [](GgufFile& f, const std::string& name, py::object dtype) {
                 if (dtype.is_none()) {
                     py::gil_scoped_release release;
                     return f.tensor(name);
                 }
                 const ggml_type target = static_cast<ggml_type>(dtype.cast<int>());
                 py::gil_scoped_release release;
                 return f.tensor_as(name, target);
             },
             py::arg("name"), py::arg("dtype") = py::none())
        .def("concat_rows",
             [](GgufFile& f, const std::vector<std::string>& names) {
                 py::gil_scoped_release release;
                 return f.concat_rows(names);
             },
             py::arg("names"));

    m.attr("F32") = static_cast<int>(GGML_TYPE_F32);
    m.attr("F16") = static_cast<int>(GGML_TYPE_F16);
    m.attr("BF16") = static_cast<int>(GGML_TYPE_BF16);
    m.attr("I8") = static_cast<int>(GGML_TYPE_I8);

    m.def("matmul", &matmul, py::arg("a"), py::arg("b"));
    m.def("bmm", &bmm, py::arg("a"), py::arg("b"));
    m.def("mul_mat", &mul_mat, py::arg("a"), py::arg("b"));
    m.def("add", &add, py::arg("a"), py::arg("b"));
    m.def("sub", &sub, py::arg("a"), py::arg("b"));
    m.def("mul", &mul, py::arg("a"), py::arg("b"));
    m.def("div", &vt::div, py::arg("a"), py::arg("b"));
    m.def("scale", &scale, py::arg("a"), py::arg("s"));
    m.def("scale_bias", &scale_bias, py::arg("a"), py::arg("s"), py::arg("b"));
    m.def("transpose", &transpose, py::arg("a"));
    m.def("contiguous", &contiguous, py::arg("a"));
    m.def("reshape", &reshape, py::arg("a"), py::arg("shape"));
    m.def("repeat", &repeat, py::arg("a"), py::arg("shape"));
    m.def("gelu", &gelu, py::arg("a"));
    m.def("gelu_erf", &gelu_erf, py::arg("a"));
    m.def("relu", &relu, py::arg("a"));
    m.def("sigmoid", &sigmoid, py::arg("a"));
    m.def("exp", &vt::exp, py::arg("a"));
    m.def("elu", &elu, py::arg("a"));
    m.def("silu", &silu, py::arg("a"));
    m.def("tanh", &vt::tanh, py::arg("a"));
    m.def("soft_max", &soft_max, py::arg("a"));
    m.def("softplus", &vt::softplus, py::arg("a"));
    m.def("sin", &vt::sin, py::arg("a"));
    m.def("cos", &vt::cos, py::arg("a"));
    m.def("sqrt", &vt::sqrt, py::arg("a"));
    m.def("sqr", &vt::sqr, py::arg("a"));
    m.def("linear", &linear, py::arg("x"), py::arg("w"));
    m.def("rms_norm", &rms_norm, py::arg("a"), py::arg("eps"));
    m.def("layer_norm", &layer_norm, py::arg("a"), py::arg("eps"));
    m.def("group_norm", &group_norm, py::arg("a"), py::arg("n_groups"), py::arg("eps"));
    m.def("diag_mask_inf", &diag_mask_inf, py::arg("a"), py::arg("n_past"));
    m.def("concat", &concat, py::arg("a"), py::arg("b"), py::arg("dim"));
    m.def("argmax", &argmax, py::arg("a"));
    m.def("get_rows", &get_rows, py::arg("a"), py::arg("ids"));
    m.def("sum_rows", &sum_rows, py::arg("a"));
    m.def("cast", [](const Tensor& a, int t) { return cast(a, static_cast<ggml_type>(t)); },
          py::arg("a"), py::arg("type"));
    m.def("cpy", &cpy, py::arg("a"), py::arg("dst"));
    m.def("set_rows", &set_rows, py::arg("dst"), py::arg("src"), py::arg("idx"));
    m.def("view_1d", &view_1d, py::arg("a"), py::arg("ne0"), py::arg("offset"));
    m.def("view_2d", &view_2d, py::arg("a"), py::arg("ne0"), py::arg("ne1"), py::arg("nb1"),
          py::arg("offset"));
    m.def("view_3d", &view_3d, py::arg("a"), py::arg("ne0"), py::arg("ne1"), py::arg("ne2"),
          py::arg("nb1"), py::arg("nb2"), py::arg("offset"));
    m.def("view_4d", &view_4d, py::arg("a"), py::arg("ne0"), py::arg("ne1"), py::arg("ne2"),
          py::arg("ne3"), py::arg("nb1"), py::arg("nb2"), py::arg("nb3"), py::arg("offset"));
    m.def("permute_pt", &permute_pt, py::arg("a"), py::arg("p0"), py::arg("p1"), py::arg("p2"),
          py::arg("p3"));
    m.def("rope", &rope, py::arg("a"), py::arg("pos"), py::arg("n_dims"), py::arg("mode"),
          py::arg("n_ctx_orig"), py::arg("freq_base"), py::arg("freq_scale"), py::arg("ext_factor"),
          py::arg("attn_factor"), py::arg("beta_fast"), py::arg("beta_slow"));
    m.def(
        "rope_multi",
        [](const Tensor& a, py::object pos, int n_dims, const std::vector<int>& sections, int mode,
           int n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor,
           float beta_fast, float beta_slow) {
            if (sections.size() != 4)
                throw std::runtime_error("rope_multi: sections must have exactly 4 entries");
            const int sec[4] = {sections[0], sections[1], sections[2], sections[3]};
            Tensor p;
            if (!pos.is_none()) p = pos.cast<Tensor>();
            return rope_multi(a, p, n_dims, sec, mode, n_ctx_orig, freq_base, freq_scale,
                              ext_factor, attn_factor, beta_fast, beta_slow);
        },
        py::arg("a"), py::arg("pos"), py::arg("n_dims"), py::arg("sections"), py::arg("mode"),
        py::arg("n_ctx_orig"), py::arg("freq_base"), py::arg("freq_scale") = 1.0f,
        py::arg("ext_factor") = 0.0f, py::arg("attn_factor") = 1.0f, py::arg("beta_fast") = 32.0f,
        py::arg("beta_slow") = 1.0f,
        "Multi-section RoPE (ggml_rope_multi). `sections` is a 4-element list partitioning the "
        "first n_dims/2 frequencies; mode 8 = MROPE, 24 = VISION.");
    m.def(
        "flash_attn",
        [](const Tensor& q, const Tensor& k, const Tensor& v, py::object mask, float scale,
           float max_bias, float logit_softcap) {
            Tensor m;
            if (!mask.is_none()) m = mask.cast<Tensor>();
            return flash_attn(q, k, v, m, scale, max_bias, logit_softcap);
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("mask") = py::none(),
        py::arg("scale"), py::arg("max_bias") = 0.0f, py::arg("logit_softcap") = 0.0f);
    m.def("conv1d", &conv1d, py::arg("x"), py::arg("w"), py::arg("stride") = 1, py::arg("pad") = 0,
          py::arg("dilation") = 1, py::arg("groups") = 1);
    m.def("conv1d_dw", &conv1d_dw, py::arg("x"), py::arg("w"), py::arg("stride") = 1,
          py::arg("pad") = 0, py::arg("dilation") = 1);
    m.def("conv2d", &conv2d, py::arg("a"), py::arg("b"), py::arg("s0") = 1, py::arg("s1") = 1,
          py::arg("p0") = 0, py::arg("p1") = 0, py::arg("d0") = 1, py::arg("d1") = 1);
    m.def("conv2d_direct", &conv2d_direct, py::arg("a"), py::arg("b"), py::arg("s0") = 1,
          py::arg("s1") = 1, py::arg("p0") = 0, py::arg("p1") = 0, py::arg("d0") = 1,
          py::arg("d1") = 1);
    m.def("conv2d_tiled", &conv2d_tiled, py::arg("a"), py::arg("b"), py::arg("s0") = 1,
          py::arg("s1") = 1, py::arg("p0") = 0, py::arg("p1") = 0, py::arg("d0") = 1,
          py::arg("d1") = 1, py::arg("n_tiles") = 0);
    m.def("conv2d_dw", &conv2d_dw, py::arg("a"), py::arg("b"), py::arg("s0") = 1,
          py::arg("s1") = 1, py::arg("p0") = 0, py::arg("p1") = 0, py::arg("d0") = 1,
          py::arg("d1") = 1);
    m.def("conv_transpose_2d", &conv_transpose_2d, py::arg("a"), py::arg("b"), py::arg("stride"));
    m.def("pool_2d", &pool_2d, py::arg("a"), py::arg("op"), py::arg("k0"), py::arg("k1"),
          py::arg("s0"), py::arg("s1"), py::arg("p0") = 0.0f, py::arg("p1") = 0.0f);
    m.def("upsample", &upsample, py::arg("a"), py::arg("scale_factor"), py::arg("mode") = 0);
    m.def("pad", &pad, py::arg("a"), py::arg("p0"), py::arg("p1"), py::arg("p2") = 0,
          py::arg("p3") = 0);
    m.def("pad_ext", &pad_ext, py::arg("a"), py::arg("lp0"), py::arg("rp0"), py::arg("lp1"),
          py::arg("rp1"), py::arg("lp2") = 0, py::arg("rp2") = 0, py::arg("lp3") = 0,
          py::arg("rp3") = 0, py::arg("circular") = false);
    m.def("pad_reflect_1d", &pad_reflect_1d, py::arg("a"), py::arg("p0"), py::arg("p1"));
    m.def("pad_reflect_2d", &pad_reflect_2d, py::arg("a"), py::arg("lp0"), py::arg("rp0"),
          py::arg("lp1"), py::arg("rp1"));
    m.def("clamp", &clamp, py::arg("a"), py::arg("min_v"), py::arg("max_v"));
    m.def("conv_transpose_1d", &conv_transpose_1d, py::arg("x"), py::arg("w_perm"),
          py::arg("stride"), py::arg("oc"));
    m.def("col2im_1d", &col2im_1d, py::arg("col"), py::arg("s0"), py::arg("oc"), py::arg("p0"));
    m.def("snake_1d", &snake_1d, py::arg("x"), py::arg("alpha"));
    m.def("im2col_rafa", [](const Tensor& x, int K, int s0, int p0, int d0) {
        return im2col_rafa(x, K, s0, p0, d0, GGML_TYPE_F32);
    }, py::arg("x"), py::arg("K"), py::arg("s0"), py::arg("p0"), py::arg("d0"));
    m.def("gated_delta_net", &gated_delta_net, py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("g"), py::arg("beta"), py::arg("state"));
    m.def("l2_norm", &l2_norm, py::arg("a"), py::arg("eps") = 1e-6f);
    m.def("swiglu", &swiglu, py::arg("a"));
    m.def("swiglu_split", &swiglu_split, py::arg("a"), py::arg("b"));
    m.def("snake_beta", &snake_beta, py::arg("x"), py::arg("alpha"), py::arg("inv_beta"));
    m.def("d2s_crop_add", &d2s_crop_add, py::arg("h"), py::arg("shortcut"), py::arg("bias"),
          py::arg("st"), py::arg("sf"), py::arg("t0"), py::arg("f0"));
    m.def("rms_norm_gated", &rms_norm_gated, py::arg("x"), py::arg("weight"), py::arg("z"),
          py::arg("eps") = 1e-6f);
    m.def("rms_norm_rope_pe", &rms_norm_rope_pe, py::arg("x"), py::arg("weight"), py::arg("pe"),
          py::arg("eps") = 1e-6f, py::arg("transpose_nh") = false, py::arg("out_f16") = false);
    m.def("adaln_mod", &adaln_mod, py::arg("x"), py::arg("scale_prefix"), py::arg("scale_target"),
          py::arg("prefix_len") = 0, py::arg("eps") = 1e-6f);
    m.def("gated_residual", &gated_residual, py::arg("x"), py::arg("y"), py::arg("gate_prefix"),
          py::arg("gate_target"), py::arg("prefix_len") = 0);
    m.def("rms_norm_nchw", &rms_norm_nchw, py::arg("x"), py::arg("gamma"),
          py::arg("eps") = 1e-12f, py::arg("silu") = false);
    m.def("quantize_row_i8", &quantize_row_i8, py::arg("x"), py::arg("rot_size") = 0,
          "Dynamic per-row symmetric INT8 quantize (rot_size=256 enables ConvRot Regular-Hadamard-256). "
          "Returns packed I8 [..., N, K+16] with fp32 row scale at offset K.");
    m.def("swiglu_quantize_row_i8", &swiglu_quantize_row_i8, py::arg("x"), py::arg("rot_size") = 0,
          "Fused SwiGLU(gate_up) + dynamic per-row INT8 quantize (+ optional ConvRot H256). "
          "x: F32/F16 [..., N, 2*K] -> packed I8 [..., N, K+16].");
    m.def("adaln_mod_quantize_row_i8", &adaln_mod_quantize_row_i8,
          py::arg("x"), py::arg("scale_prefix"), py::arg("scale_target"),
          py::arg("prefix_len") = 0, py::arg("eps") = 1e-6f, py::arg("rot_size") = 0,
          "Fused AdaLN-Mod + dynamic per-row INT8 quantize (+ optional ConvRot H256).");
    m.def(
        "int8_gemm",
        [](const Tensor& x_q, const Tensor& w_q, const Tensor& w_scale,
           py::object x_scale_obj, py::object bias_obj, bool out_f16) {
            const Tensor* xs = x_scale_obj.is_none() ? nullptr : &x_scale_obj.cast<const Tensor&>();
            const Tensor* b  = bias_obj.is_none()    ? nullptr : &bias_obj.cast<const Tensor&>();
            return mul_mat_i8(w_q, x_q, w_scale, xs, b, out_f16);
        },
        py::arg("x_q"), py::arg("w_q"), py::arg("w_scale"),
        py::arg("x_scale") = py::none(), py::arg("bias") = py::none(),
        py::arg("out_f16") = false,
        "Native SINT8 x SINT8 -> SINT32 Cooperative Matrix GEMM with fused scale & optional bias.");
    m.def(
        "int8_linear",
        [](const Tensor& x, const Tensor& w_q, const Tensor& w_scale,
           py::object bias_obj, int rot_size, bool out_f16) {
            const Tensor* b = bias_obj.is_none() ? nullptr : &bias_obj.cast<const Tensor&>();
            return int8_linear(x, w_q, w_scale, b, rot_size, out_f16);
        },
        py::arg("x"), py::arg("w_q"), py::arg("w_scale"),
        py::arg("bias") = py::none(), py::arg("rot_size") = 0, py::arg("out_f16") = false,
        "Fused W8A8 INT8 linear: quantize_row_i8(x, rot_size) -> int8_gemm.");
    m.def("fft_r2c_2d", &fft_r2c_2d, py::arg("a"),
          "2D real FFT (ortho rfft2): PT [C,H,W] -> PT [2C,Wf,H] block [Re|Im]");
    m.def("fft_c2r_2d", &fft_c2r_2d, py::arg("a"),
          "2D inverse real FFT (ortho irfft2): PT [2C,Wf,H] -> PT [C,H,W]");
    m.def("mul_mat_id", &mul_mat_id, py::arg("weights"), py::arg("b"), py::arg("ids"));
    m.def("add_id", &add_id, py::arg("a"), py::arg("b"), py::arg("ids"));
    m.def("argsort", &argsort, py::arg("a"), py::arg("order") = 0);
    m.def("argsort_top_k", &argsort_top_k, py::arg("a"), py::arg("k"));
    m.def("top_k", &top_k, py::arg("a"), py::arg("k"));
    m.def("moe_group_topk", &moe_group_topk, py::arg("scores"), py::arg("top_k"),
          py::arg("n_group"), py::arg("topk_group"), py::arg("group_topk_n") = 2);
}
