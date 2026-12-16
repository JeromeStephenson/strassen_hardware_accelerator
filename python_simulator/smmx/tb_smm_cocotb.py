import os, json
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly
from smmx.rtl_model import SmmMxuFlagsRTL, AccumMem, IDLE, SNAME
from smmx.bitops import unpack_c
from smmx.shards import iter_disk_shards, iter_live_shards

GAP = float(os.environ.get('GAP_PCT', '0.25'))
SEED = int(os.environ.get('SEED', '1234'))
CHECK_INTERNALS = os.environ.get('CHECK_INTERNALS', '0') == '1'


async def start_and_reset(dut, model):
    cocotb.start_soon(Clock(dut.clk, 10, units='ns').start())
    dut.rst_n.value = 0
    for s in ('a_info', 'b_info', 'a_row', 'b_row'):
        getattr(dut, s).value = 0
    model.reset()
    for _ in range(4):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def cycle(dut, model, ai, ar, bi, br, rng, stats):
    await FallingEdge(dut.clk)
    dut.a_info.value = ai; dut.a_row.value = ar
    dut.b_info.value = bi; dut.b_row.value = br
    exp = model.step(a_info=ai, a_row=ar, b_info=bi, b_row=br)
    await ReadOnly()
    for sig in ('a_ready', 'b_ready', 'busy', 'done', 'c_valid', 'c_info'):
        got = int(getattr(dut, sig).value)
        assert got == int(exp[sig]), f'{sig}: RTL={got} model={int(exp[sig])} @cyc{exp["cycle"]}'
    if exp['c_valid']:
        got = int(dut.c_row.value)
        assert got == exp['c_row'], f'c_row mismatch @cyc{exp["cycle"]}'
        stats['rows'] += 1
    if CHECK_INTERNALS:
        for k, v in model.internals().items():
            try:
                h = dut.u_core._id(k, extended=False)
            except Exception:
                continue
            want = int(v) if np.isscalar(v) else None
            if want is not None:
                assert int(h.value) == want, f'internal {k} mismatch'
    return exp


async def drain(dut, model, rng, stats, limit=4096):
    """FIX: fully drain pipeline to DONE then IDLE before the next shard."""
    seen_done = False
    for _ in range(limit):
        e = await cycle(dut, model, 0, 0, 0, 0, rng, stats)
        if e['done']:
            seen_done = True
        if seen_done and model.state == IDLE and not e['busy']:
            for _ in range(2):
                await cycle(dut, model, 0, 0, 0, 0, rng, stats)
            assert int(dut.busy.value) == 0
            return
    raise AssertionError('drain timeout: DUT never reached DONE/IDLE')


def shard_source():
    mode = os.environ.get('SHARD_MODE', 'disk')
    if mode == 'disk':
        return iter_disk_shards(os.environ['SHARD_MANIFEST'])
    return iter_live_shards(os.environ['CKPT'], int(os.environ.get('IMAGES', '8')),
                            os.environ.get('DEVICE', 'cpu'),
                            layers=set(os.environ['LAYERS'].split(',')) if os.environ.get('LAYERS') else None)


@cocotb.test()
async def test_replay_network(dut):
    """RTL == register-level model on every pin, every cycle; real ResNet-18 tiles."""
    model = SmmMxuFlagsRTL()
    await start_and_reset(dut, model)
    rng = np.random.default_rng(SEED)
    stats = dict(rows=0); tiles = groups = shards = 0
    burst_a = burst_b = 0

    for sh in shard_source():
        shards += 1
        T = int(sh['a_rows'].shape[0])
        n_groups = int(sh['n_groups'])
        acc = AccumMem()
        g_local = 0                                   # FIX: per-shard group index
        a_seen = b_seen = c_seen = 0
        while c_seen < T * 8:
            av, bv = a_seen < T * 8, b_seen < T * 8
            if burst_a == 0 and rng.random() < GAP: burst_a = int(rng.integers(1, 6))
            if burst_b == 0 and rng.random() < GAP: burst_b = int(rng.integers(1, 6))
            ga, gb = burst_a > 0, burst_b > 0
            burst_a = max(0, burst_a - 1); burst_b = max(0, burst_b - 1)
            ai = int(sh['a_info'][a_seen // 8, a_seen % 8]) if (av and not ga) else 0
            bi = int(sh['b_info'][b_seen // 8, b_seen % 8]) if (bv and not gb) else 0
            ar = int.from_bytes(sh['a_rows'][a_seen // 8, a_seen % 8].tobytes(), 'little') if av else 0
            br = int.from_bytes(sh['b_rows'][b_seen // 8, b_seen % 8].tobytes(), 'little') if bv else 0
            e = await cycle(dut, model, ai, ar, bi, br, rng, stats)
            if e['pre_a_valid']: a_seen += 1
            if e['pre_b_valid']: b_seen += 1
            if e['c_valid']:
                acc.push(unpack_c(int(dut.c_row.value)), int(dut.c_info.value))
                c_seen += 1
                if c_seen % 8 == 0 and (int(sh['a_info'][c_seen // 8 - 1, 7]) & 8):
                    exp = sh['expected'][g_local]      # FIX: local indexing
                    assert np.array_equal(acc.finals[g_local], exp), \
                        f'accum mismatch shard {shards} group {g_local} ({sh["name"]})'
                    g_local += 1
        assert g_local == n_groups, (g_local, n_groups)
        tiles += T; groups += g_local
        await drain(dut, model, rng, stats)            # FIX: drain between shards

    res = dict(shards=shards, tiles=tiles, c_rows_compared=stats['rows'],
               groups=groups, mismatches=0, gap_pct=GAP, seed=SEED)
    out = os.environ.get('RESULTS_JSON', 'results.json')
    json.dump(res, open(out, 'w'), indent=1)
    dut._log.info(f'PASS: {tiles} tiles / {stats["rows"]} c-rows / {groups} accumulated groups '
                  f'bit-exact RTL==register-model, gaps={GAP}')


@cocotb.test()
async def test_random_gaps_latency_period(dut):
    """Random tiles, heavy gaps, then a gap-free burst: check emergent lat/period/banks."""
    from smmx.bitops import pack_tile
    model = SmmMxuFlagsRTL()
    await start_and_reset(dut, model)
    rng = np.random.default_rng(SEED + 7)
    NT = 12
    A = rng.integers(-32768, 32767, (NT, 32, 32), dtype=np.int64)
    B = rng.integers(-32768, 32767, (NT, 32, 32), dtype=np.int64)
    ap = [np.ascontiguousarray(pack_tile(a).astype('<i2')).tobytes() for a in A]
    bp = [np.ascontiguousarray(pack_tile(b).astype('<i2')).tobytes() for b in B]
    stats = dict(rows=0); a_seen = b_seen = c_seen = 0; fa, fc, banks = {}, {}, []
    acc = AccumMem()
    while True:
        av, bv = a_seen < NT * 8, b_seen < NT * 8
        gapless = a_seen >= NT * 8 // 2
        ga = av and not gapless and rng.random() < 0.4
        gb = bv and not gapless and rng.random() < 0.4
        def info(s): return 1 | (2 if s % 8 == 0 else 0) | (4 if s % 16 < 8 else 0) | (8 if s % 16 >= 8 else 0)
        ai = info(a_seen) if (av and not ga) else 0
        bi = info(b_seen) if (bv and not gb) else 0
        ar = int.from_bytes(ap[a_seen // 8][a_seen % 8 * 256:(a_seen % 8 + 1) * 256], 'little') if av else 0
        br = int.from_bytes(bp[b_seen // 8][b_seen % 8 * 256:(b_seen % 8 + 1) * 256], 'little') if bv else 0
        e = await cycle(dut, model, ai, ar, bi, br, rng, stats)
        if e['pre_a_valid']:
            if a_seen % 8 == 0: fa[a_seen // 8] = e['cycle']; banks.append(e['active_bank'])
            a_seen += 1
        if e['pre_b_valid']: b_seen += 1
        if e['c_valid']:
            if c_seen % 8 == 0: fc[c_seen // 8] = e['cycle']
            acc.push(unpack_c(int(dut.c_row.value)), int(dut.c_info.value)); c_seen += 1
        if e['done'] and c_seen == NT * 8: break
    for t in range(NT):
        assert fc[t] - fa[t] == 15, f'latency {fc[t]-fa[t]}'
    for t in range(NT // 2 + 1, NT):
        assert fa[t] - fa[t - 1] == 8, f'period {fa[t]-fa[t-1]}'
    assert banks == [i % 3 for i in range(NT)]
    for p in range(NT // 2):
        assert np.array_equal(acc.finals[p], A[2*p] @ B[2*p] + A[2*p+1] @ B[2*p+1])
    dut._log.info('PASS: emergent latency=15, period=8, bank roll 0/1/2, gap-safe flags, K-accum exact')
