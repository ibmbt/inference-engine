import ctypes
import numpy as np
import torch
import torch.nn.functional as F
import platform

_EXT = {"Darwin": ".dylib", "Linux": ".so", "Windows": ".dll"}
lib = ctypes.CDLL(f"build/libkernels{_EXT[platform.system()]}")

lib.kernel_attention_cpu_f32_forward.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float32, flags="F_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, flags="F_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, flags="F_CONTIGUOUS"),
    ctypes.c_uint32,
    ctypes.c_uint32,
    np.ctypeslib.ndpointer(dtype=np.float32, flags="F_CONTIGUOUS"),
    ctypes.c_bool
]

lib.kernel_attention_cpu_f32_forward.restype = None

num_test = 1000

passed = 0
for _ in range(num_test):
    L = np.random.randint(1, 64)
    D = np.random.randint(1, 64)
    Q_np = np.asfortranarray(np.random.randn(L, D)).astype(np.float32)
    K_np = np.asfortranarray(np.random.randn(L, D)).astype(np.float32)
    V_np = np.asfortranarray(np.random.randn(L, D)).astype(np.float32)
    Q = torch.from_numpy(Q_np).unsqueeze(0).unsqueeze(0)
    K = torch.from_numpy(K_np).unsqueeze(0).unsqueeze(0)
    V = torch.from_numpy(V_np).unsqueeze(0).unsqueeze(0)

    res = F.scaled_dot_product_attention(
        Q, K, V,
        is_causal=True,
        dropout_p=0.0,
    )
    res = np.asfortranarray(res.squeeze(0).squeeze(0).numpy())
    out = np.empty((L, D), dtype=np.float32, order="F")
    
    lib.kernel_attention_cpu_f32_forward(
        Q_np, K_np, V_np,
        L, D, out, True,
    )
    try:
        assert (np.allclose(out, res, rtol=1e-5, atol=1e-6))
        passed += 1
    except AssertionError:
        pass

if passed == num_test:
    print(f"\033[92m[PASS]\033[0m kernel_attention_cpu_f32_forward w/ Masking ({passed}/{num_test} tests passed)")
else:
    print(f"\033[91m[FAIL]\033[0m kernel_attention_cpu_f32_forward w/ Masking ({passed}/{num_test} tests passed)")


passed = 0
for _ in range(num_test):
    L = np.random.randint(1, 64)
    D = np.random.randint(1, 64)
    Q_np = np.asfortranarray(np.random.randn(L, D).astype(np.float32))
    K_np = np.asfortranarray(np.random.randn(L, D).astype(np.float32))
    V_np = np.asfortranarray(np.random.randn(L, D).astype(np.float32))
    Q = torch.from_numpy(Q_np).unsqueeze(0).unsqueeze(0)
    K = torch.from_numpy(K_np).unsqueeze(0).unsqueeze(0)
    V = torch.from_numpy(V_np).unsqueeze(0).unsqueeze(0)

    res = F.scaled_dot_product_attention(
        Q, K, V,
        is_causal=False,
        dropout_p=0.0,
    )
    res = np.asfortranarray(res.squeeze(0).squeeze(0).numpy())
    out = np.empty((L, D), dtype=np.float32, order="F")
    
    lib.kernel_attention_cpu_f32_forward(
        Q_np, K_np, V_np,
        L, D, out, False,
    )
    try:
        assert (np.allclose(out, res, rtol=1e-5, atol=1e-6))
        passed += 1
    except AssertionError:
        pass

if passed == num_test:
    print(f"\033[92m[PASS]\033[0m kernel_attention_cpu_f32_forward w/o Masking ({passed}/{num_test} tests passed)")
else:
    print(f"\033[91m[FAIL]\033[0m kernel_attention_cpu_f32_forward w/o Masking ({passed}/{num_test} tests passed)")