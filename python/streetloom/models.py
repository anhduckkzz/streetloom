"""Networks in the formats that they are shipped in: run them on what the simulator sees, and write your own in them.

    from streetloom import models
    net = models.load("detector.onnx")                          # or .engine, .xml, .ts, .pt2, or any function
    env = streetloom.make(cameras="front", width=640, height=640, device="cuda")
    answer = net(models.pictures(env.reset(seed=0)["rgb"][:, 0]))   # (n, 3, h, w) in [0, 1]; what goes in as a tensor comes out as one, on the same device

    models.export(my_network, "mine.onnx", example)             # example: a tensor, or the shape of one
    streetloom.make(neural="mine.onnx")                         # a network that repaints pictures

  .onnx     ONNX Runtime: on the GPU with onnxruntime-gpu, on the CPU with onnxruntime
  .engine   TensorRT, for the NVIDIA GPU it was made on
  .xml      OpenVINO, for processors and graphics of Intel (the weights are in the .bin next to it)
  .ts       TorchScript      .pt2   torch.export
The packages are only needed for the formats that you use. Files .ts, .pt2 and .engine can hold code: load only those you trust.
"""
import os
import numpy as np

FORMATS = {".onnx": "ONNX Runtime", ".engine": "TensorRT", ".xml": "OpenVINO", ".ts": "TorchScript", ".pt2": "torch.export"}
def kind(path):
    """The ending of a file that `load` can read, or None."""
    e = os.path.splitext(str(path))[1].lower(); return e if e in FORMATS else None
def _need(name, package):
    import importlib
    try: return importlib.import_module(name)
    except ImportError as e: raise ImportError(f"this needs {package} (pip install {package})") from e
def _torch(a): return hasattr(a, "detach")
def _back(outs, like):
    """Results as `like` was: an array, or a tensor on its device. One result alone comes without a list."""
    if _torch(like):
        import torch; outs = [(o if _torch(o) else torch.from_numpy(np.array(o))).to(like.device) for o in outs]
    else: outs = [o.detach().cpu().numpy() if _torch(o) else np.asarray(o) for o in outs]
    return outs[0] if len(outs) == 1 else outs

def pictures(rgb, mean=None, std=None):
    """Pictures (n, h, w, 3) uint8 as most networks want them: (n, 3, h, w), in [0, 1], or shifted by `mean` and `std` (three numbers each)."""
    if _torch(rgb):
        import torch; x = rgb.permute(0, 3, 1, 2).to(torch.float32) / 255
        return x if mean is None else (x - torch.tensor(mean, device=x.device)[:, None, None]) / torch.tensor(std, device=x.device)[:, None, None]
    x = np.asarray(rgb).transpose(0, 3, 1, 2).astype(np.float32) / 255
    return x if mean is None else ((x - np.array(mean)[:, None, None]) / np.array(std)[:, None, None]).astype(np.float32)

class _Onnx:
    def __init__(self, path, device):
        ort = _need("onnxruntime", "onnxruntime-gpu" if device == "cuda" else "onnxruntime"); have = ort.get_available_providers()
        if device == "cuda":
            try: import torch  # noqa: F401  its CUDA libraries are the ones that ONNX Runtime then finds
            except ImportError: pass
        want = [p for p in (["CUDAExecutionProvider"] if device == "cuda" else []) + ["CPUExecutionProvider"] if p in have]; self.net = ort.InferenceSession(path, providers=want); self.ort = ort; self.device = "cuda" if "CUDAExecutionProvider" in self.net.get_providers() else "cpu"
        if device == "cuda" and self.device == "cpu": import warnings; warnings.warn(f"ONNX Runtime {ort.__version__} runs {os.path.basename(path)} on the CPU, which is slow: " + ("its CUDA libraries were not found. Import torch with the same CUDA version first, or install a version of onnxruntime-gpu for your CUDA: 1.23 is for CUDA 12, newer ones may need 13" if "CUDAExecutionProvider" in have else "install onnxruntime-gpu instead of onnxruntime"))
        self.inputs = [i.name for i in self.net.get_inputs()]; self.outputs = [o.name for o in self.net.get_outputs()]; self.shapes = [i.shape for i in self.net.get_inputs()]; self.kinds = [self._kind(i.type) for i in self.net.get_inputs()]; self._out = [(self._kind(o.type), o.shape) for o in self.net.get_outputs()]
    def _kind(self, t): return {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64, "tensor(uint8)": np.uint8, "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_}.get(t, np.float32)
    def __call__(self, *a):
        if self.device == "cuda" and all(_torch(x) and x.is_cuda for x in a) and all(isinstance(n, int) for _, s in self._out for n in s): return self._there(a)
        return self.net.run(None, {n: (x.detach().cpu().numpy() if _torch(x) else np.asarray(x)).astype(k, copy=False) for n, x, k in zip(self.inputs, a, self.kinds)})
    def _there(self, a):
        """Without leaving the GPU."""
        import torch
        b = self.net.io_binding(); kind = lambda k: getattr(torch, {"bool_": "bool"}.get(k.__name__, k.__name__)); a = [x.detach().to(kind(k)).contiguous() for x, k in zip(a, self.kinds)]; out = [torch.empty(s, dtype=kind(k), device=a[0].device) for k, s in self._out]; torch.cuda.synchronize(a[0].device)
        for n, x, k in zip(self.inputs, a, self.kinds): b.bind_input(n, "cuda", x.device.index or 0, k, tuple(x.shape), x.data_ptr())
        for n, x, (k, _) in zip(self.outputs, out, self._out): b.bind_output(n, "cuda", x.device.index or 0, k, tuple(x.shape), x.data_ptr())
        self.net.run_with_iobinding(b); return out

class _TensorRT:
    def __init__(self, path, device):
        import torch
        trt = _need("tensorrt", "tensorrt")
        if device != "cuda": raise ValueError("a TensorRT engine runs on an NVIDIA GPU only")
        torch.cuda.init(); torch.zeros(1, device="cuda"); self.torch, self.trt = torch, trt; self.log = trt.Logger(trt.Logger.ERROR); self.runtime = trt.Runtime(self.log)
        with open(path, "rb") as f: self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None: raise ValueError(f"TensorRT cannot read {path}: an engine only fits the GPU and the version it was made with")
        self.context = self.engine.create_execution_context(); e = self.engine; names = [e.get_tensor_name(i) for i in range(e.num_io_tensors)]; self.inputs = [n for n in names if e.get_tensor_mode(n) == trt.TensorIOMode.INPUT]; self.outputs = [n for n in names if n not in self.inputs]; self.shapes = [list(e.get_tensor_shape(n)) for n in self.inputs]; self.device = "cuda"
    def _kind(self, n):
        t, d = self.torch, self.trt.DataType; k = self.engine.get_tensor_dtype(n)
        for a, b in (("FLOAT", t.float32), ("HALF", t.float16), ("INT32", t.int32), ("INT64", t.int64), ("UINT8", t.uint8), ("INT8", t.int8), ("BOOL", t.bool)):
            if hasattr(d, a) and k == getattr(d, a): return b
        raise TypeError(f"{n}: a type that is not supported, {k}")
    def __call__(self, *a):
        t = self.torch; a = [(x if _torch(x) else t.from_numpy(np.array(x))).detach().to("cuda", self._kind(n)).contiguous() for n, x in zip(self.inputs, a)]
        for n, x, s in zip(self.inputs, a, self.shapes):
            if len(s) != x.dim() or any(u >= 0 and u != v for u, v in zip(s, x.shape)): raise ValueError(f"{n}: the engine was made for {tuple(s)}, not {tuple(x.shape)}")
            if -1 in s: self.context.set_input_shape(n, tuple(x.shape))
            self.context.set_tensor_address(n, x.data_ptr())
        out = [t.empty(tuple(self.context.get_tensor_shape(n)), dtype=self._kind(n), device="cuda") for n in self.outputs]
        for n, x in zip(self.outputs, out): self.context.set_tensor_address(n, x.data_ptr())
        s = t.cuda.current_stream()
        if not self.context.execute_async_v3(s.cuda_stream): raise RuntimeError("TensorRT could not run the engine")
        s.synchronize(); return out

class _OpenVino:
    def __init__(self, path, device):
        ov = _need("openvino", "openvino"); self.net = ov.Core().compile_model(path, {"cuda": "AUTO", "cpu": "CPU"}.get(device, device)); self.inputs = [i.get_any_name() if i.get_names() else str(n) for n, i in enumerate(self.net.inputs)]; self.outputs = [str(n) for n in range(len(self.net.outputs))]; self.device = "cpu"
        self.shapes = [[d.get_length() if d.is_static else None for d in i.get_partial_shape()] for i in self.net.inputs]; self.kinds = [i.get_element_type().to_dtype() for i in self.net.inputs]
    def __call__(self, *a): r = self.net([(x.detach().cpu().numpy() if _torch(x) else np.asarray(x)).astype(k, copy=False) for x, k in zip(a, self.kinds)]); return [r[i] for i in range(len(self.net.outputs))]

class _TorchFile:
    def __init__(self, path, device):
        torch = _need("torch", "torch"); self.torch = torch; self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        if path.endswith(".pt2"):
            from torch.export.passes import move_to_device_pass
            self.net = move_to_device_pass(torch.export.load(path), self.device).module()
        else: self.net = torch.jit.load(path, map_location=self.device).eval()
        p = next((q for q in self.net.parameters() if q.is_floating_point()), None); self.kind = p.dtype if p is not None else torch.float32; self.inputs = self.outputs = self.shapes = None
    def __call__(self, *a):
        t = self.torch; a = [x if _torch(x) else t.from_numpy(np.array(x)) for x in a]
        with t.inference_mode(): r = self.net(*(x.to(self.device, self.kind) if x.is_floating_point() else x.to(self.device) for x in a))
        return list(r.values()) if isinstance(r, dict) else list(r) if isinstance(r, (tuple, list)) else [r]

class Model:
    """What `load` gives. Call it with arrays or tensors, one for each of `inputs`; numbers are brought to the precision of the network. `device`: where it really runs."""
    def __init__(self, path, device="cuda"):
        path = os.fspath(path); k = kind(path)
        if k is None: raise ValueError(f"{path}: unknown format; choose from {', '.join(FORMATS)}")
        if not os.path.isfile(path): raise FileNotFoundError(path)
        self.path, self.format = path, FORMATS[k]; self._run = {".onnx": _Onnx, ".engine": _TensorRT, ".xml": _OpenVino}.get(k, _TorchFile)(path, device); self.device, self.inputs, self.outputs, self.shapes = self._run.device, self._run.inputs, self._run.outputs, self._run.shapes
    def __call__(self, *inputs):
        if self.inputs is not None and len(inputs) != len(self.inputs): raise TypeError(f"the network takes {len(self.inputs)} inputs ({', '.join(self.inputs)}), not {len(inputs)}")
        return _back(self._run(*inputs), inputs[0])
    def __repr__(self): return f"<{self.format} network {os.path.basename(self.path)} on {self.device}>"
def load(path, device="cuda"):
    """A network from a file, see FORMATS. `device`: "cuda" (falls back to the CPU where the format allows it; `device` of the result tells), "cpu", or for OpenVINO the name of a device, such as "GPU" or "NPU"."""
    return Model(path, device)

def _onnx(net, x, path, names, opset, dynamic):
    import inspect, torch
    more = dict(dynamo=False) if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}; axes = {n: {0: "batch"} for n in ("input", *names)} if dynamic else None
    torch.onnx.export(net, (x,), path, input_names=["input"], output_names=list(names), opset_version=opset, dynamic_axes=axes, **more)
def export(net, path, example, half=False, dynamic=False, opset=17, outputs=None):
    """Writes a PyTorch network with one input as `path`; the ending chooses the format, see FORMATS. `example`: a tensor, or its shape. `half`: 16 bit numbers, for GPUs. `dynamic`: any number of pictures at a time, else that of the
    example. `outputs`: names. An .engine is made by TensorRT for this GPU, which takes a minute or two; .engine and .xml can also be made from an .onnx file given as `net`."""
    import tempfile; path = os.fspath(path); k = kind(path)
    if k is None: raise ValueError(f"{path}: unknown format; choose from {', '.join(FORMATS)}")
    if isinstance(net, (str, os.PathLike)):
        if kind(net) != ".onnx" or k not in (".engine", ".xml"): raise ValueError("a file can only be turned from .onnx into .engine or .xml")
        return (_engine if k == ".engine" else _xml)(os.fspath(net), path, half, None if example is None else tuple(getattr(example, "shape", example)))
    if k in (".onnx", ".engine", ".xml"): _need("onnx", "onnx")
    if k == ".engine": _need("tensorrt", "tensorrt")
    if k == ".xml": _need("openvino", "openvino")
    import torch
    was = next(net.parameters(), torch.zeros(1)); device, dtype = was.device, was.dtype; x = example if _torch(example) else torch.rand(tuple(example)); x = x.detach().to(device); mode = net.training; net.eval()
    try:
        if half and k != ".xml": net.half(); x = x.half()          # OpenVINO stores 16 bits itself
        with torch.no_grad():
            r = net(x); n = 1 if _torch(r) else len(r); names = outputs or (["output"] if n == 1 else [f"output{i}" for i in range(n)])
            if len(names) != n: raise ValueError(f"the network has {n} outputs, not {len(names)}")
            if k == ".ts": torch.jit.trace(net, x, check_trace=False).save(path)
            elif k == ".pt2": torch.export.save(torch.export.export(net, (x,), dynamic_shapes=({0: torch.export.Dim("batch", min=1)},) if dynamic else None), path)
            elif k == ".onnx": _onnx(net, x, path, names, opset, dynamic)
            else:
                with tempfile.TemporaryDirectory() as d: f = os.path.join(d, "net.onnx"); _onnx(net, x, f, names, opset, dynamic); (_engine if k == ".engine" else _xml)(f, path, half, tuple(x.shape))
    finally: net.to(dtype); net.train(mode)
    return path
def _xml(source, path, half, shape):
    ov = _need("openvino", "openvino"); m = ov.convert_model(source); ov.save_model(m, path, compress_to_fp16=bool(half)); return path
def _engine(source, path, half, shape):
    trt = _need("tensorrt", "tensorrt"); log = trt.Logger(trt.Logger.ERROR); b = trt.Builder(log); flags = trt.NetworkDefinitionCreationFlag; net = b.create_network(1 << int(flags.STRONGLY_TYPED) if hasattr(flags, "STRONGLY_TYPED") else 0); parser = trt.OnnxParser(net, log)
    if not parser.parse_from_file(os.path.abspath(source)): raise ValueError(f"TensorRT cannot read {source}: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    c = b.create_builder_config()
    for i in range(net.num_inputs):
        t = net.get_input(i); s = tuple(t.shape)
        if -1 in s:
            if shape is None or len(shape) != len(s) or net.num_inputs > 1: raise ValueError("this network leaves sizes open: give `example`, the largest shape")
            q = trt.OptimizationProfile() if hasattr(trt, "OptimizationProfile") else b.create_optimization_profile(); q.set_shape(t.name, tuple(1 if u < 0 and j == 0 else v for j, (u, v) in enumerate(zip(s, shape))), shape, shape); c.add_optimization_profile(q)
    e = b.build_serialized_network(net, c)
    if e is None: raise RuntimeError("TensorRT could not build the engine")
    with open(path, "wb") as f: f.write(bytes(e))
    return path
