"""
Provably bit-exact integer GEMM engines.

Certificate (int16 inputs, RTL widths 16/17/18/48/50/52):
  |T,S| <= 2^17 ; |leaf partial| <= 2^37 ; |sub C| <= 2^39 ; |C| <= 2^41.
  No two's-complement wrap ever activates => Strassen == direct integer matmul.
  f64 mantissa 53 > 41  => f64 GEMM exact.
  f32split: A=256*Ah+Al, K-chunk<=64 => every partial sum < 2^24 => SGEMM exact.
"""
import torch
from .bitops import wrap

torch.backends.cuda.matmul.allow_tf32 = False      # TF32 would break exactness
torch.backends.cudnn.allow_tf32 = False


def _f64(A, B):
    return (A.double() @ B.double()).to(torch.int64)


def _i64(A, B):
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)


def _f32split(A, B, kc=64):
    Ah = (A >> 8).float(); Al = (A & 255).float()
    Bh = (B >> 8).float(); Bl = (B & 255).float()
    acc = torch.zeros(A.shape[0], B.shape[1], dtype=torch.int64, device=A.device)
    for k0 in range(0, A.shape[1], kc):
        ah, al = Ah[:, k0:k0 + kc], Al[:, k0:k0 + kc]
        bh, bl = Bh[k0:k0 + kc], Bl[k0:k0 + kc]
        hh = (ah @ bh).to(torch.int64); hl = (ah @ bl).to(torch.int64)
        lh = (al @ bh).to(torch.int64); ll = (al @ bl).to(torch.int64)
        acc += (hh << 16) + ((hl + lh) << 8) + ll
    return acc


def pick_engine(device):
    return 'f32split' if str(device).startswith('cuda') else 'f64'


def exact_mm(A, B, engine='auto', rows=65536):
    """A[M,K], B[K,N] int16-range integers -> int64[M,N], bit-exact."""
    if engine == 'auto':
        engine = pick_engine(A.device)
    out = []
    for s in range(0, A.shape[0], rows):
        a = A[s:s + rows]
        out.append({'f64': _f64, 'i64': _i64, 'f32split': _f32split}[engine](a, B))
    return torch.cat(out, 0)


# ---------------- RTL-width Strassen (verification engine) ----------------
def _quad(X):
    n = X.shape[-1] // 2
    return X[..., :n, :n], X[..., :n, n:], X[..., n:, :n], X[..., n:, n:]


def _pre(A, B, MW, strict):
    A11, A12, A21, A22 = _quad(A); B11, B12, B21, B22 = _quad(B)
    w = (lambda x: wrap(x, MW)) if strict else (lambda x: x)
    T = torch.stack([w(A11 + A22), w(A21 + A22), A11, A22, w(A11 + A12), w(A21 - A11), w(A12 - A22)])
    S = torch.stack([w(B11 + B22), B11, w(B12 - B22), w(B21 - B11), B22, w(B11 + B12), w(B21 + B22)])
    return T, S


def _post(Q, CW, strict):
    q1, q2, q3, q4, q5, q6, q7 = (Q[i] for i in range(7))
    w = (lambda x: wrap(x, CW)) if strict else (lambda x: x)
    c11 = w(w(q1 + q4) + w(q7 - q5)); c12 = w(q3 + q5)
    c21 = w(q2 + q4);                 c22 = w(w(q1 - q2) + w(q3 + q6))
    return torch.cat([torch.cat([c11, c12], -1), torch.cat([c21, c22], -1)], -2)


def strassen32(A, B, strict=True):
    T1, S1 = _pre(A, B, 17, strict)
    T2, S2 = _pre(T1, S1, 18, strict)
    Tn = A.shape[0]
    if strict:
        p = torch.zeros_like(T2)
        for k in range(8):
            p = wrap(p + T2[..., :, k:k + 1] * S2[..., k:k + 1, :], 48)
        Q = p
    else:
        Q = (T2.unsqueeze(-1) * S2.unsqueeze(-3)).sum(-2)
    return _post(_post(Q, 50, strict), 52, strict)


def tile_mm(A, B, engine='strassen'):
    """A,B [T,32,32] -> [T,32,32] int64, bit-exact."""
    if engine == 'strassen':
        return strassen32(A, B, strict=True)
    if engine == 'strassen_fast':
        return strassen32(A, B, strict=False)
    if engine == 'i64':
        return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)
    if engine == 'f32split':
        Ah = (A >> 8).float(); Al = (A & 255).float()
        Bh = (B >> 8).float(); Bl = (B & 255).float()
        hh = (Ah @ Bh).to(torch.int64); hl = (Ah @ Bl).to(torch.int64)
        lh = (Al @ Bh).to(torch.int64); ll = (Al @ Bl).to(torch.int64)
        return (hh << 16) + ((hl + lh) << 8) + ll
    return (A.double() @ B.double()).to(torch.int64)
