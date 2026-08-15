import ctypes
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import platform

_EXT = {"Darwin": ".dylib", "Linux": ".so", "Windows": ".dll"}
lib = ctypes.CDLL(f"build/libkernels{_EXT[platform.system()]}")

lib.kernel_multiattention_cpu_f32_forward.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
    ctypes.c_bool,
]

lib.kernel_multiattention_cpu_f32_forward.restype = None

torch.set_grad_enabled(False)

num_tests = 1000

L = 3
D = 8
NUM_HEADS = 2

passed = 0
for test in range(num_tests):
    X_np = np.random.randn(L, D).astype(np.float32)

    W_Q_np = np.random.randn(D, D).astype(np.float32)
    W_K_np = np.random.randn(D, D).astype(np.float32)
    W_V_np = np.random.randn(D, D).astype(np.float32) 
    W_O_np = np.random.randn(D, D).astype(np.float32) 
    
    X = torch.from_numpy(X_np).unsqueeze(0)
    mha = nn.MultiheadAttention(
        embed_dim=D,
        num_heads=NUM_HEADS,
        bias=False,
        batch_first=True,
        dtype=torch.float32,
    )

    mha.in_proj_weight.copy_(
        torch.from_numpy(
            np.vstack((
                W_Q_np.T,
                W_K_np.T,
                W_V_np.T,
            ))
        )
    )

    mha.out_proj.weight.copy_(
        torch.from_numpy(W_O_np.T)
    )

    mask = nn.Transformer.generate_square_subsequent_mask(
        L,
        dtype=torch.float32,
    )

    res, _ = mha(
        X, X, X,
        attn_mask=mask,
        need_weights=False,
    )
    res = np.array(res.squeeze(0).numpy())

    out = np.empty((L, D), dtype=np.float32, order="C")

    lib.kernel_multiattention_cpu_f32_forward(
        W_Q_np, W_K_np, W_V_np, X_np,
        L, D, NUM_HEADS, NUM_HEADS,
        W_O_np, out, True,
    )

    try:
        np.testing.assert_allclose(out, res, rtol=1e-3, atol=1e-4)
        passed += 1
    except AssertionError as e:
        pass

if passed == num_tests:
    print(f"\033[92m[PASS]\033[0m Masked MHA ({passed}/{num_tests} tests passed)")
else:
    print(f"\033[91m[FAIL]\033[0m Masked MHA ({passed}/{num_tests} tests passed)")


passed = 0
for test in range(num_tests):
    X_np = np.random.randn(L, D).astype(np.float32)

    W_Q_np = np.random.randn(D, D).astype(np.float32)
    W_K_np = np.random.randn(D, D).astype(np.float32)
    W_V_np = np.random.randn(D, D).astype(np.float32) 
    W_O_np = np.random.randn(D, D).astype(np.float32) 
    
    X = torch.from_numpy(X_np).unsqueeze(0)

    mha = nn.MultiheadAttention(
        embed_dim=D,
        num_heads=NUM_HEADS,
        bias=False,
        batch_first=True,
        dtype=torch.float32,
    )

    mha.in_proj_weight.copy_(
        torch.from_numpy(
            np.vstack((
                W_Q_np.T,
                W_K_np.T,
                W_V_np.T,
            ))
        )
    )

    mha.out_proj.weight.copy_(
        torch.from_numpy(W_O_np.T)
    )

    res, _ = mha(
        X, X, X,
        attn_mask=None,
        need_weights=False,
    )

    res = np.array(res.squeeze(0).numpy())
    out = np.empty((L, D), dtype=np.float32, order="C")

    lib.kernel_multiattention_cpu_f32_forward(
        W_Q_np, W_K_np, W_V_np, X_np,
        L, D, NUM_HEADS, NUM_HEADS,
        W_O_np, out, False,
    )

    try:
        np.testing.assert_allclose(out, res, rtol=1e-3, atol=1e-4)
        passed += 1
    except AssertionError as e:
        pass

if passed == num_tests:
    print(f"\033[92m[PASS]\033[0m Without Mask MHA ({passed}/{num_tests} tests passed)")
else:
    print(f"\033[91m[FAIL]\033[0m Without Mask MHA ({passed}/{num_tests} tests passed)")


B = 1  
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = D // NUM_Q_HEADS

passed = 0
for _ in range(num_tests):
    X_np = np.random.randn(L, D).astype(np.float32)
    W_Q_np = np.random.randn(D, D).astype(np.float32)
    W_K_np = np.random.randn(D, NUM_KV_HEADS * HEAD_DIM).astype(np.float32)
    W_V_np = np.random.randn(D, NUM_KV_HEADS * HEAD_DIM).astype(np.float32)
    W_O_np = np.random.randn(D, D).astype(np.float32)

    X = torch.from_numpy(X_np).unsqueeze(0)
    W_Q = torch.from_numpy(W_Q_np)
    W_K = torch.from_numpy(W_K_np)
    W_V = torch.from_numpy(W_V_np)
    W_O = torch.from_numpy(W_O_np)

    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V
    Q = Q.view(B, L, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2)
    K = K.view(B, L, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    V = V.view(B, L, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)

    attn = F.scaled_dot_product_attention(
        query=Q,
        key=K,
        value=V,
        enable_gqa=True,
        is_causal=False,
    )

    attn = attn.transpose(1, 2).reshape(B, L, D)

    res = attn @ W_O
    res = res.squeeze(0).numpy()
    out = np.empty((L, D), dtype=np.float32, order="C")
    
    lib.kernel_multiattention_cpu_f32_forward(
        W_Q_np, W_K_np, W_V_np, X_np,
        L, D, NUM_Q_HEADS, NUM_KV_HEADS,
        W_O_np, out, False,
    )

    try:
        np.testing.assert_allclose(out, res, rtol=1e-3, atol=1e-4)
        passed += 1
    except AssertionError as e:
        pass

if passed == num_tests:
    print(f"\033[92m[PASS]\033[0m Without Mask GQA ({passed}/{num_tests} tests passed)")
else:
    print(f"\033[91m[FAIL]\033[0m Without Mask GQA ({passed}/{num_tests} tests passed)")

passed = 0
for _ in range(num_tests):
    X_np = np.random.randn(L, D).astype(np.float32)
    W_Q_np = np.random.randn(D, D).astype(np.float32)
    W_K_np = np.random.randn(D, NUM_KV_HEADS * HEAD_DIM).astype(np.float32)
    W_V_np = np.random.randn(D, NUM_KV_HEADS * HEAD_DIM).astype(np.float32)
    W_O_np = np.random.randn(D, D).astype(np.float32)

    X = torch.from_numpy(X_np).unsqueeze(0)
    W_Q = torch.from_numpy(W_Q_np)
    W_K = torch.from_numpy(W_K_np)
    W_V = torch.from_numpy(W_V_np)
    W_O = torch.from_numpy(W_O_np)

    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V
    Q = Q.view(B, L, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2)
    K = K.view(B, L, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    V = V.view(B, L, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)

    attn = F.scaled_dot_product_attention(
        query=Q,
        key=K,
        value=V,
        enable_gqa=True,
        is_causal=True,
    )

    attn = attn.transpose(1, 2).reshape(B, L, D)

    res = attn @ W_O
    res = res.squeeze(0).numpy()
    out = np.empty((L, D), dtype=np.float32, order="C")
    
    lib.kernel_multiattention_cpu_f32_forward(
        W_Q_np, W_K_np, W_V_np, X_np,
        L, D, NUM_Q_HEADS, NUM_KV_HEADS,
        W_O_np, out, True,
    )

    try:
        np.testing.assert_allclose(out, res, rtol=1e-3, atol=1e-4)
        passed += 1
    except AssertionError as e:
        pass

if passed == num_tests:
    print(f"\033[92m[PASS]\033[0m Masked GQA ({passed}/{num_tests} tests passed)")
else:
    print(f"\033[91m[FAIL]\033[0m Masked GQA ({passed}/{num_tests} tests passed)")