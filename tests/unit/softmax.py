import ctypes
import numpy as np
import torch
import platform

_EXT = {"Darwin": ".dylib", "Linux": ".so", "Windows": ".dll"}
lib = ctypes.CDLL(f"build/libkernels{_EXT[platform.system()]}")

lib.kernel_softmax_cpu_f32_forward.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    ctypes.c_uint32
]

lib.kernel_softmax_cpu_f32_forward.restype = None

num_test = 1000
length = np.random.randint(1, 512)

passed = 0
for _ in range(num_test):
    a = np.random.rand(length).astype(np.float32)
    c = np.empty_like(a).astype(np.float32)

    lib.kernel_softmax_cpu_f32_forward(a, c, 1, len(a))
    x = torch.tensor(a)
    res = torch.softmax(x, dim = 0)
    try:
        assert (np.allclose(c, res, rtol=1e-5, atol=1e-6))
        passed +=1
    except AssertionError:
        pass

if passed == num_test:
    print(f"\033[92m[PASS]\033[0m kernel_softmax_cpu_f32_forward ({passed}/{num_test} tests passed)")
else:
    print(f"\033[91m[FAIL]\033[0m kernel_softmax_cpu_f32_forward ({passed}/{num_test} tests passed)")
    