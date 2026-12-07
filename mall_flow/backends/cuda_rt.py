"""通过 ctypes 绑定宿主 libcudart，避免在 Jetson 运行镜像中引入 torch / pycuda"""
from __future__ import annotations

import ctypes

MEMCPY_HOST_TO_DEVICE = 1
MEMCPY_DEVICE_TO_HOST = 2
_STREAM_NON_BLOCKING = 0x01
_HOST_ALLOC_DEFAULT = 0x00

_CANDIDATES = (
    "libcudart.so",
    "libcudart.so.12",
    "libcudart.so.11.0",
    "/usr/local/cuda/lib64/libcudart.so",
)

_LIB = None


def ensure_cuda():
    global _LIB
    if _LIB is not None:
        return _LIB
    errors = []
    for name in _CANDIDATES:
        try:
            lib = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            lib.cudaMemcpyAsync.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
            ]
            lib.cudaMemcpyAsync.restype = ctypes.c_int
            lib.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
            lib.cudaStreamCreateWithFlags.restype = ctypes.c_int
            lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
            lib.cudaHostAlloc.restype = ctypes.c_int
            lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
            lib.cudaFreeHost.restype = ctypes.c_int
            lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
            lib.cudaStreamSynchronize.restype = ctypes.c_int
            lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
            lib.cudaStreamDestroy.restype = ctypes.c_int
            lib.cudaGetErrorString.argtypes = [ctypes.c_int]
            lib.cudaGetErrorString.restype = ctypes.c_char_p
            _LIB = lib
            return lib
        except OSError as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("libcudart not found; tried:\n  " + "\n  ".join(errors))


def _check(code: int, what: str) -> None:
    if code != 0:
        lib = ensure_cuda()
        msg = lib.cudaGetErrorString(code)
        text = msg.decode() if msg else "unknown error"
        raise RuntimeError(f"{what} failed: cudaError {code} ({text})")


def malloc(nbytes: int) -> ctypes.c_void_p:
    lib = ensure_cuda()
    ptr = ctypes.c_void_p()
    _check(lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cudaMalloc")
    return ptr


def free(ptr) -> None:
    if ptr:
        lib = ensure_cuda()
        _check(lib.cudaFree(ptr), "cudaFree")


def stream_create() -> ctypes.c_void_p:
    lib = ensure_cuda()
    stream = ctypes.c_void_p()
    _check(lib.cudaStreamCreateWithFlags(ctypes.byref(stream), _STREAM_NON_BLOCKING), "cudaStreamCreateWithFlags")
    return stream


def stream_destroy(stream) -> None:
    if stream:
        lib = ensure_cuda()
        _check(lib.cudaStreamDestroy(stream), "cudaStreamDestroy")


def stream_synchronize(stream) -> None:
    lib = ensure_cuda()
    _check(lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")


def host_alloc(nbytes: int) -> ctypes.c_void_p:
    lib = ensure_cuda()
    ptr = ctypes.c_void_p()
    _check(lib.cudaHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(0)), "cudaHostAlloc")
    return ptr


def free_host(ptr) -> None:
    if ptr:
        lib = ensure_cuda()
        _check(lib.cudaFreeHost(ptr), "cudaFreeHost")


def memcpy_async(dst, src, nbytes: int, kind: int, stream) -> None:
    lib = ensure_cuda()
    _check(lib.cudaMemcpyAsync(dst, src, ctypes.c_size_t(nbytes), kind, stream), "cudaMemcpyAsync")
