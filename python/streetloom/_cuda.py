"""Opens the simulator's GPU buffers in CUDA, so torch reads them in place: no copy, no trip through main memory."""
import ctypes as C, os, sys

class _Win(C.Structure): _fields_ = [("handle", C.c_void_p), ("name", C.c_void_p)]
class _Handle(C.Union): _fields_ = [("fd", C.c_int), ("win32", _Win)]
class _MemDesc(C.Structure): _fields_ = [("type", C.c_int), ("handle", _Handle), ("size", C.c_ulonglong), ("flags", C.c_uint), ("reserved", C.c_uint * 16)]
class _BufDesc(C.Structure): _fields_ = [("offset", C.c_ulonglong), ("size", C.c_ulonglong), ("flags", C.c_uint), ("reserved", C.c_uint * 16)]
class _Array:
    def __init__(self, ptr, shape, kind): self.__cuda_array_interface__ = {"shape": tuple(shape), "typestr": kind, "data": (ptr, False), "version": 3, "strides": None}

def _uuid(cu, i):
    dev, id_ = C.c_int(), (C.c_ubyte * 16)(); f = getattr(cu, "cuDeviceGetUuid_v2", None) or cu.cuDeviceGetUuid; return bytes(id_) if cu.cuDeviceGet(C.byref(dev), i) == 0 and f(C.byref(id_), dev) == 0 else None
def _driver(): return C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
def card(device):
    """The UUID of the card to draw with, or None where there is nothing to choose. `device`: "cuda", "cuda:1" or "cpu", which goes by CUDA_VISIBLE_DEVICES."""
    if device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in ("", "-1"): return None
    i = int(device[5:] or 0) if device != "cpu" else 0
    if device != "cpu":
        try: import torch
        except ImportError: return None                                      # the importer says what is missing
        if not torch.cuda.is_available(): return None
        if device == "cuda": i = torch.cuda.current_device()
        elif i >= torch.cuda.device_count(): raise ValueError(f"there is no {device}: torch sees {torch.cuda.device_count()} card(s)")
    try: cu = _driver(); return _uuid(cu, i) if cu.cuInit(0) == 0 else None
    except OSError: return None
class Importer:
    def __init__(self, uuid):
        import torch
        if not torch.cuda.is_available(): raise RuntimeError("this torch build has no CUDA; use device='cpu' or install a CUDA build of torch")
        self.torch = torch; torch.cuda.init(); self.cu = _driver(); self.open = []
        for i in range(torch.cuda.device_count()):
            if _uuid(self.cu, i) == uuid: self.index = i; break
        else: raise RuntimeError("the GPU that renders is not visible to torch")
        self.device = torch.device("cuda", self.index); torch.zeros(1, device=self.device)
    def _ok(self, code, what):
        if code: raise RuntimeError(f"CUDA could not {what} (error {code})")
    def tensor(self, handle, allocation, size, shape, kind):
        d = _MemDesc(size=allocation); ext, ptr = C.c_void_p(), C.c_ulonglong()
        if os.name == "nt": d.type, d.handle.win32.handle = 2, handle
        else: d.type, d.handle.fd = 1, handle
        with self.torch.cuda.device(self.device):
            self._ok(self.cu.cuImportExternalMemory(C.byref(ext), C.byref(d)), "open the simulator's memory"); self._ok(self.cu.cuExternalMemoryGetMappedBuffer(C.byref(ptr), ext, C.byref(_BufDesc(size=size))), "map the simulator's memory")
            if os.name == "nt": C.windll.kernel32.CloseHandle(C.c_void_p(handle))
            self.open.append((ext, ptr)); return self.torch.as_tensor(_Array(ptr.value, shape, kind), device=self.device)
    def wait(self): self.torch.cuda.synchronize(self.device)
    def close(self):
        if self.open and self.torch.cuda:                                    # gone when Python itself shuts down, and the driver tidies up then
            self.wait()
            with self.torch.cuda.device(self.device):
                for ext, ptr in self.open: self.cu.cuMemFree_v2(ptr); self.cu.cuDestroyExternalMemory(ext)
            self.open = []
