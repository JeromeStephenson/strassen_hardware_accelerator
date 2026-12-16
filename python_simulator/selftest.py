"""
Standalone proof that the register-level model reproduces RTL behaviour.

Checks performed on every run
  * per-row data      : c_row == (A[t] @ B[t])[RIDX[i], CIDX[i]]   (all 128 elems)
  * flags             : c_info == a_info presented at acceptance    (tb_smm_ktile)
  * gap-safety        : c_valid==0  =>  c_info==0                   (info_pipe gating)
  * emergent latency  : fc[t] - fa[t] == 15   (holds WITH gaps: fixed-latency pipe)
  * bank rotation     : active_bank at first A of tile t == t % 3
  * K-accumulation    : first_tile_k overwrite / else accumulate    (pairs, K=64)
  * DONE -> IDLE      : no spurious c_valid, inflight drained
gap == 0 additionally
  * emergent period   : fa[t] - fa[t-1] == 8
  * done cycle        : cycles_for_tiles(nt) == 8*nt + 26
nt >= 4 additionally
  * bank-reuse        : bank-0 tracking fills to 8, is invalidated, refills to 8
"""
import numpy as np
from .bitops import pack_tile, RIDX, CIDX
from .rtl_model import (SmmMxuFlagsRTL, AccumMem, IDLE,
                        cycles_for_tiles, unpack_vec)

LAT_EXP, PER_EXP = 15, 8


def _row(buf, i):
    return int.from_bytes(buf[i * 256:(i + 1) * 256], 'little')


def _flags(seen):
    """tb_smm_ktile pattern: tile-level first/last_tile_k over pairs (K=64)."""
    return (1 | (2 if seen % 8 == 0 else 0) |
            (4 if seen % 16 < 8 else 0) | (8 if seen % 16 >= 8 else 0))


def _step(m, ap, bp, a_seen, b_seen, tot, gap=0.0, rng=None):
    """One cycle: present (optionally gapped), step, return outputs."""
    av, bv = a_seen < tot, b_seen < tot
    ag = av and gap > 0.0 and rng.random() < gap
    bg = bv and gap > 0.0 and rng.random() < gap
    ai = _flags(a_seen) if (av and not ag) else 0
    bi = _flags(b_seen) if (bv and not bg) else 0
    # presenter HOLDS the data while valid is dropped (matches SV presenters)
    ar = _row(ap[a_seen // 8], a_seen % 8) if av else 0
    br = _row(bp[b_seen // 8], b_seen % 8) if bv else 0
    return m.step(ai, ar, bi, br), ai


def run(nt=6, gap=0.0, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    m = SmmMxuFlagsRTL(check_protocol=True)
    A = rng.integers(-32768, 32767, (nt, 32, 32), dtype=np.int64)
    B = rng.integers(-32768, 32767, (nt, 32, 32), dtype=np.int64)
    G = np.matmul(A, B)                                   # per-tile golden, exact int64
    ap = [np.ascontiguousarray(pack_tile(a).astype('<i2')).tobytes() for a in A]
    bp = [np.ascontiguousarray(pack_tile(b).astype('<i2')).tobytes() for b in B]

    tot = nt * 8
    a_seen = b_seen = c_seen = 0
    fa, fc, banks, a_hist = {}, {}, [], {}
    hist0 = []                                            # bank-0 per-fill occupancy
    acc = AccumMem()
    done_at = None
    limit = int((8 * nt + 60) / max(1e-6, 1.0 - gap) * 4) + 2000   # FIX 6

    while done_at is None:
        assert m.cycle < limit, f"timeout after {limit} cycles (nt={nt}, gap={gap})"
        hist0.append(m.written_count(bank=0))             # PRE-edge
        o, ai = _step(m, ap, bp, a_seen, b_seen, tot, gap, rng)
        cyc = o['cycle']                                  # FIX 1: pre-increment index

        if o['pre_a_valid']:
            a_hist[a_seen] = ai                           # FIX 3: record presented flags
            if a_seen % 8 == 0:
                fa[a_seen // 8] = cyc
                banks.append(o['active_bank'])
            a_seen += 1
        if o['pre_b_valid']:
            b_seen += 1

        if o['c_valid']:
            t, i = c_seen // 8, c_seen % 8
            if i == 0:
                fc[t] = cyc
            # FIX 3: flags must be the ones presented 15 cycles earlier
            assert o['c_info'] == a_hist[c_seen], \
                f"flag mismatch row {c_seen}: c_info={o['c_info']:07b} " \
                f"exp={a_hist[c_seen]:07b}"
            got = unpack_vec(o['c_row'], m.OUT_W, 128)
            # FIX 5: per-row golden (catches stale-bank reads immediately)
            exp = G[t][RIDX[i], CIDX[i]]
            assert np.array_equal(got, exp), \
                f"data mismatch tile {t} row {i}: " \
                f"{int(np.count_nonzero(got != exp))}/128 elements"
            acc.push(got, o['c_info'])
            c_seen += 1
        else:
            # FIX 4: info_pipe[0] <= a_accept ? a_info : 0  -> gap-safe
            assert o['c_info'] == 0, f"c_info={o['c_info']} while c_valid=0 @cycle {cyc}"

        if o['done']:
            done_at = cyc
            assert m.internals()['inflight'] == 0, "DONE with non-zero inflight"

    assert c_seen == tot, (c_seen, tot)

    # DONE -> IDLE, no spurious output
    o, _ = _step(m, ap, bp, tot, tot, tot)
    assert o['state'] == IDLE and not o['c_valid'] and not o['busy'] and o['c_info'] == 0

    # latency is fixed-latency pipeline -> holds even WITH gaps
    for t in range(nt):
        assert fc[t] - fa[t] == LAT_EXP, f"emergent latency {fc[t]-fa[t]} != {LAT_EXP} (tile {t})"
    # bank rotation is structural -> holds even WITH gaps
    assert banks == [i % 3 for i in range(nt)], banks

    if gap == 0.0:
        for t in range(1, nt):
            assert fa[t] - fa[t - 1] == PER_EXP, f"emergent period {fa[t]-fa[t-1]} != {PER_EXP}"
        assert done_at == cycles_for_tiles(nt), (done_at, cycles_for_tiles(nt))  # FIX 2

    for p in range(nt // 2):
        gold = G[2 * p] + G[2 * p + 1]
        assert np.array_equal(acc.finals[p], gold), f"K-accum mismatch pair {p}"

    reuse = False
    if nt >= 4:                                           # FIX 7: bank-0 is reused
        seen8 = dropped = False
        for w in hist0:
            if w == 8:
                if dropped: reuse = True
                seen8 = True
            elif seen8:
                dropped = True
        assert reuse, "bank-0 tracking never invalidated on reuse (fix 9 regressed)"

    if verbose:
        extra = (f"period={PER_EXP} done=8T+26={done_at}" if gap == 0.0
                 else "period/done not asserted (gapped)")
        print(f"[selftest] nt={nt} gap={gap:.2f}: lat={LAT_EXP} {extra} "
              f"banks={banks} rows={c_seen} pairs={nt//2} "
              f"reuse={'yes' if reuse else 'n/a'} data+flags bit-exact  OK")
    return dict(latency=LAT_EXP, done=done_at, banks=banks, rows=c_seen,
                pairs=nt // 2, reuse=reuse)


# --------------------------------------------------------------------------
# targeted regressions
# --------------------------------------------------------------------------
def test_first_a_precedes_last_b_write(seed=0, verbose=True):
    """Pins the FALSE-rejection bug: A is legally accepted before all 8 leaf B rows land.

    RTL: ST_LOAD_B dwells one cycle at b_cnt==BLOCK_N, so the first A is accepted
    at cycle 10 while leaf B row 7 only becomes readable at cycle 11.
    """
    rng = np.random.default_rng(seed)
    B = rng.integers(-32768, 32767, (1, 32, 32), dtype=np.int64)
    bp = [np.ascontiguousarray(pack_tile(B[0]).astype('<i2')).tobytes()]
    ap = [bytes(256 * 8)]                                  # A data irrelevant here
    m = SmmMxuFlagsRTL(check_protocol=True)
    a_seen = b_seen = 0
    first = None
    for _ in range(60):
        w = m.written_count()                              # PRE-edge, representative leaf
        o, _ = _step(m, ap, bp, a_seen, b_seen, 8)
        if o['pre_b_valid']:
            b_seen += 1
        if o['pre_a_valid']:
            if first is None:
                first = (o['cycle'], w)
            a_seen += 1
    assert first is not None, "no A accepted"
    assert first[1] < 8, f"expected a partially-loaded bank at first A, got {first}"
    if verbose:
        print(f"[regress] first A @cycle {first[0]} with {first[1]}/8 leaf B rows "
              f"written -> legal; read-stage X-check passed  OK")
    return first


def test_checker_fires(seed=7, verbose=True):
    """Negative control: the read-stage checker must actually fire."""
    rng = np.random.default_rng(seed)
    A = rng.integers(-32768, 32767, (2, 32, 32), dtype=np.int64)
    B = rng.integers(-32768, 32767, (2, 32, 32), dtype=np.int64)
    ap = [np.ascontiguousarray(pack_tile(a).astype('<i2')).tobytes() for a in A]
    bp = [np.ascontiguousarray(pack_tile(b).astype('<i2')).tobytes() for b in B]
    m = SmmMxuFlagsRTL(check_protocol=True)
    a_seen = b_seen = 0
    fired = False
    for _ in range(400):
        if bool(m.leaves.v[0, 0, 0]):                      # stage-0 read imminent
            m.leaves.written[0, 0, :, :] = False           # inject the hazard
            try:
                _step(m, ap, bp, a_seen, b_seen, 16)
            except AssertionError as e:
                fired = 'bank' in str(e).lower()
            break
        o, _ = _step(m, ap, bp, a_seen, b_seen, 16)
        a_seen += o['pre_a_valid']
        b_seen += o['pre_b_valid']
    assert fired, "protocol checker did not fire on an injected hazard"
    if verbose:
        print("[regress] checker fires on injected unwritten/stale bank read  OK")


if __name__ == "__main__":
    run(6, 0.0, 0)
    run(8, 0.35, 1)
    run(4, 0.6, 2)
    run(9, 0.25, 3)          # odd nt: leftover partial group is ignored
    run(12, 0.0, 4)          # 4 full bank rotations
    test_first_a_precedes_last_b_write()
    test_checker_fires()
    print("ALL SELFTESTS PASS")
