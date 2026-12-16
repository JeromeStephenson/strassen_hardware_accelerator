"""Fixed-width two's complement + exact RTL packing (idx2rc, {Q22,Q21,Q12,Q11})."""
import numpy as np

N, BN, R, E, DW, OW = 32, 8, 2, 128, 16, 52      # E = 4*TOP_G*BLOCK_N


def _idx2rc(e, i):
    rem, rr, cc = e, 0, 0
    for l in range(R):
        ch = (1 << (2 * (R - 1 - l))) * BN
        bl = BN << (R - 1 - l)
        q, rem = divmod(rem, ch)
        rr += (q >> 1) * bl
        cc += (q & 1) * bl
    return rr + i, cc + rem


RIDX = np.zeros((BN, E), np.int64)
CIDX = np.zeros((BN, E), np.int64)
for _i in range(BN):
    for _e in range(E):
        RIDX[_i, _e], CIDX[_i, _e] = _idx2rc(_e, _i)


def wrap(x, bits):
    """Exact SV truncation to `bits` two's-complement bits (int64 arrays)."""
    m = 1 << bits
    return ((x + (m >> 1)) & (m - 1)) - (m >> 1)


def pack_tile(M):                       # [32,32] -> [8,128]
    return M[RIDX, CIDX]


def unpack_rows(rows):                  # [8,128] -> [32,32]
    out = np.zeros((N, N), np.int64)
    out[RIDX, CIDX] = rows
    return out


def pack_tiles(M):                      # [T,32,32] -> [T,8,128]
    return M[:, RIDX, CIDX]


def row_bytes(rows):                    # [8,128] int16-range -> [8,256] uint8
    return np.ascontiguousarray(rows.astype('<i2')).view(np.uint8).reshape(BN, E * 2)


def bytes_row(b):                       # 256 bytes -> 128 int64
    return np.frombuffer(b, dtype='<i2').astype(np.int64)


def int_to_row(v):                      # 2048-bit vector -> 128 int64
    return np.frombuffer(int(v).to_bytes(E * 2, 'little'), '<i2').astype(np.int64)


def pack_c(row128):                     # 128 int64 -> 6656-bit c_row bit pattern
    u = np.asarray(row128, np.int64) & ((1 << OW) - 1)
    bits = ((u[:, None] >> np.arange(OW)) & 1).astype(np.uint8)
    return int.from_bytes(np.packbits(bits.ravel(), bitorder='little').tobytes(), 'little')


def unpack_c(v):                        # 6656-bit -> 128 sign-extended int64
    b = int(v).to_bytes(E * OW // 8, 'little')
    bits = np.unpackbits(np.frombuffer(b, np.uint8), bitorder='little').reshape(E, OW)
    val = bits.astype(np.int64) @ (1 << np.arange(OW, dtype=np.int64))
    return np.where(val >= 1 << (OW - 1), val - (1 << OW), val)
