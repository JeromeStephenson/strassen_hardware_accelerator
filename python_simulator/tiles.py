import numpy as np
import torch
from .bitops import pack_tiles, BN
from .exact_mm import tile_mm, exact_mm


def c32(v): return (v + 31) // 32 * 32


def tile_stats(M, K, Nn):
    Mt, Kt, Nt = c32(M) // 32, c32(K) // 32, c32(Nn) // 32
    T = Mt * Nt * Kt
    return dict(tiles=T, cycles=8 * T + 25, mults=25088 * T,
                prepost_adds=1760 * T, naive_mults=32768 * T)


def tiled_mm(A, B, engine='strassen', want_shard=False, name=''):
    """A[M,K] @ B[K,N] via the 32x32 MXU tiling + K-tile flag accumulation."""
    M, K = A.shape; Nn = B.shape[1]
    Mp, Kp, Np = c32(M), c32(K), c32(Nn)
    Ap = torch.zeros(Mp, Kp, dtype=torch.int16); Ap[:M, :K] = A.to(torch.int16)
    Bp = torch.zeros(Kp, Np, dtype=torch.int16); Bp[:K, :Nn] = B.to(torch.int16)
    Mt, Kt, Nt = Mp // 32, Kp // 32, Np // 32
    At = Ap.reshape(Mt, 32, Kt, 32).permute(0, 2, 1, 3).reshape(-1, 32, 32)
    Bt = Bp.reshape(Kt, 32, Nt, 32).permute(0, 2, 1, 3).reshape(-1, 32, 32)
    order = [(m * Kt + kt, kt * Nt + n) for m in range(Mt) for n in range(Nt) for kt in range(Kt)]
    Ai = At[[i for i, _ in order]].to(torch.int64)
    Bi = Bt[[j for _, j in order]].to(torch.int64)
    Ci = tile_mm(Ai, Bi, engine)
    Cg = Ci.reshape(Mt, Nt, Kt, 32, 32).sum(2)
    C = Cg.permute(0, 2, 1, 3).reshape(Mp, Np)[:M, :Nn].contiguous()
    shard = None
    if want_shard:
        T = Mt * Nt * Kt
        ar = pack_tiles(Ai.numpy()).astype('<i2').tobytes()
        br = pack_tiles(Bi.numpy()).astype('<i2').tobytes()
        ai = np.zeros((T, BN), np.uint8); bi = np.zeros((T, BN), np.uint8)
        gid = np.zeros(T, np.int32); g = 0
        for t, (m, n, kt) in enumerate((m, n, kt) for m in range(Mt)
                                       for n in range(Nt) for kt in range(Kt)):
            for i in range(BN):
                f = 1 | (2 if i == 0 else 0) | (4 if kt == 0 else 0) | (8 if kt == Kt - 1 else 0)
                ai[t, i] = f; bi[t, i] = f
            gid[t] = m * Nt + n
        shard = dict(a_rows=np.frombuffer(ar, np.uint8).reshape(T, BN, 256),
                     b_rows=np.frombuffer(br, np.uint8).reshape(T, BN, 256),
                     a_info=ai, b_info=bi, group_id=gid,
                     expected=Cg.reshape(Mt * Nt, 32, 32).numpy().astype(np.int64),
                     n_groups=np.int64(Mt * Nt), name=np.array(name))
    return C, shard, tile_stats(M, K, Nn)
