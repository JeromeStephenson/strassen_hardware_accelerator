"""
Register-level cycle-accurate simulator of smm_mxu_flags
  smm_mxu_flags -> smm2_top_dbuf -> 7x smm1_core_dbuf -> 49x mm_ws_systolic_dbuf

RULES
  * One Python state element per RTL register. The 49 leaves are stored as a
    batched array (each array element IS one RTL flop vector); nothing is
    functionally short-circuited.
  * Two-phase NBA semantics: comb() reads ONLY current registers and captures
    all inter-module signals; seq() computes next values from those captures;
    commit() swaps. `b` has no reset in RTL and is updated in place AFTER its
    reads were captured in comb() (exactly the RTL read-old/write-new behaviour).
  * Every register write is truncated to its declared SV width; every packed
    input vector is bit-sliced to its declared element width.
  * Latency (15) and period (8) are NOT hard-coded; they emerge and are asserted.

CHANGELOG (fixes)
  1. LeafArray.comb: bk is (L,Q,X+1) -- 3-D. Index with three slices then two
     newaxes. The old `bk[:, :, :X, :, None]` over-indexed a 3-D array.
  2. Protocol check moved to the READ stage: stage k of leaf (l,q) reads
     b[bk[k]][k][j] only when v_skew[k]==1. Checking at A-acceptance was a
     FALSE rejection. Corrected trace (start asserted at cycle 0):
         B row k accepted        @ cycle 1+k          (k=0..7 -> cycles 1..8)
         top_pre.s_valid         @ cycle 2+k
         sub_pre.s_valid=load_en @ cycle 3+k
         leaf b row k readable   @ cycle 4+k          (row 7 readable @ cycle 11)
         b_cnt==8 dwell          @ cycle 9            (b_ready=0, one dead cycle)
         state=COMPUTE, 1st A    @ cycle 10           (only 7/8 leaf rows written)
         leaf a_valid            @ cycle 12
         stage k reads b         @ cycle 13+k         (row k needed since 4+k)
         -> 9 cycles of margin on tile 0, 8 cycles in steady state.
     In 4-state SV, 0*X = X, so an unwritten read during a BUBBLE does inject X
     into p[k+1]; but v_skew advances in lockstep with p, so that X reaches p[X]
     exactly when v_skew[X]==0 -> never observable. Hence the check MUST be
     valid-gated at the read stage, not an unconditional "bank loaded" assert.
  3. check_protocol is passed down to LeafArray.
  4. internals() returns a PRE-EDGE snapshot captured in comb(), so it is
     cycle-aligned with a cocotb ReadOnly sample of the DUT.
  5. Width generality: output packed at OUT_W=ACC_W+4 (not a literal 52) and
     input bit-sliced at DATA_W (not a literal 16). Cached shift tables.
  6. CNT_W / ROW_IDX_W derived exactly as $clog2(BLOCK_N)+1 / $clog2(BLOCK_N).
  7. AccumMem parameterised (N, BN) + new_tile_k alignment check + returns the
     completed group matrix (per-shard LOCAL group indexing).
  8. cycles_for_tiles() corrected to BN*T + BN + INFO_LAT + 3 (= 8T+26).
  9. THREE-BANK REUSE TRACKING (critical). `written` was per-bank-forever: once
     set it was never cleared, so after the first pass through banks 0/1/2 the
     checker was permanently permissive. RTL `b` has NO reset, so a reused bank
     physically holds the PREVIOUS tile's data until overwritten -> a premature
     read is SILENT DATA CORRUPTION, not X.
     Fix: `written` is now per-FILL. Leaf row 0 of a bank starts a new fill
     generation: written[l,:,:,bank] = False first, then row 0 is set.
       - `ever`    : ever written since reset -> distinguishes X vs STALE.
       - `fill_next`: checker-only sequential-fill guard (rows arrive 0..7).
     Invalidation MUST be at the FIRST LEAF WRITE, not at B acceptance:
         tile m last read       = last_A_accept(m)+10  <= r_m+10
         bank reuse first write = first_B_accept(m+3)+3 >= r_m+12   (margin>=2)
         clear at acceptance    = r_m+9+1 = r_m+10 -> FALSE fire on tile m k=7
     This holds under arbitrary gaps: B for tile m+3 can only load during tile
     m+2's COMPUTE, which is gated behind tile m+1's roll.
"""
import numpy as np
from .bitops import wrap, int_to_row, pack_c, BN, E   # pack_c/BN/E kept for back-compat

IDLE, LOAD_B, COMPUTE, DONE = 0, 1, 2, 3
SNAME = {IDLE: 'IDLE', LOAD_B: 'LOAD_B', COMPUTE: 'COMPUTE', DONE: 'DONE'}
I64 = np.int64

__all__ = ['StrassenPre', 'StrassenPost', 'LeafArray', 'SmmMxuFlagsRTL',
           'AccumMem', 'pack_vec', 'unpack_vec', 'cycles_for_tiles',
           'IDLE', 'LOAD_B', 'COMPUTE', 'DONE', 'SNAME']


def _z(*s): return np.zeros(s, dtype=I64)
def _u(*s): return np.zeros(s, dtype=np.uint8)


# --------------------------------------------------------------------------
# generic LSB-first packed-vector helpers (cached shift tables)
# --------------------------------------------------------------------------
_WTS = {}


def _wts(w):
    t = _WTS.get(w)
    if t is None:
        t = (1 << np.arange(w, dtype=I64))
        _WTS[w] = t
    return t


def pack_vec(vals, w):
    """n signed values of width w -> one unsigned int (element 0 at bits [0,w))."""
    u = np.asarray(vals, dtype=I64).reshape(-1) & ((1 << w) - 1)
    bits = ((u[:, None] >> np.arange(w)) & 1).astype(np.uint8)
    nbytes = (u.size * w + 7) // 8
    return int.from_bytes(np.packbits(bits.ravel(), bitorder='little').tobytes()[:nbytes],
                          'little')


def unpack_vec(v, w, n):
    """unsigned int -> n sign-extended int64 elements of width w."""
    nbytes = (n * w + 7) // 8
    bits = np.unpackbits(np.frombuffer(v.to_bytes(nbytes, 'little'), dtype=np.uint8),
                         bitorder='little')[:n * w].reshape(n, w)
    vals = bits.astype(I64) @ _wts(w)
    return np.where(vals >= (1 << (w - 1)), vals - (1 << w), vals)


def cycles_for_tiles(T, block_n=8, info_lat=15):
    """start-cycle -> done-cycle for T back-to-back tiles, B presented from start.

    Derivation (smm2_top_dbuf FSM, no gaps):
      cycle 0            : IDLE, start=1
      cycles 1..BN       : LOAD_B accepts BN B rows
      cycle  BN+1        : b_cnt==BN dwell (b_ready=0), state_next=COMPUTE
      cycle  BN+2        : COMPUTE, first A accepted
      cycle  BN+2+BN*T-1 : last A accepted
      +info_lat          : last c_valid
      +2                 : inflight->0 edge, then state=DONE
      => BN*T + BN + info_lat + 3      (BN=8, lat=15 -> 8T+26)
    """
    return block_n * T + block_n + info_lat + 3


# --------------------------------------------------------------------------
# strassen_pre.sv : regs t1..t7, s1..s7, t_valid, s_valid  (1 pipeline stage)
# --------------------------------------------------------------------------
class StrassenPre:
    def __init__(self, M, W, MW, batch=()):
        self.M, self.W, self.MW = M, W, MW
        self.t, self.nt = _z(*(batch + (7, M))), _z(*(batch + (7, M)))
        self.s, self.ns = _z(*(batch + (7, M))), _z(*(batch + (7, M)))
        self.tv, self.ntv = _u(*batch), _u(*batch)
        self.sv, self.nsv = _u(*batch), _u(*batch)

    def seq(self, av, bv, aq, bq):
        av, bv = np.asarray(av), np.asarray(bv)
        aq = np.where(av[..., None, None].astype(bool), aq, 0)   # valid gating
        bq = np.where(bv[..., None, None].astype(bool), bq, 0)
        aq = wrap(aq, self.W)                                    # $signed(a_row[i*W +: W])
        bq = wrap(bq, self.W)
        a11, a12, a21, a22 = (aq[..., i, :] for i in range(4))
        b11, b12, b21, b22 = (bq[..., i, :] for i in range(4))
        t, s, W = self.nt, self.ns, self.MW                      # sext W->MW then trunc MW
        t[..., 0, :] = wrap(a11 + a22, W); t[..., 1, :] = wrap(a21 + a22, W)
        t[..., 2, :] = a11;                t[..., 3, :] = a22
        t[..., 4, :] = wrap(a11 + a12, W); t[..., 5, :] = wrap(a21 - a11, W)
        t[..., 6, :] = wrap(a12 - a22, W)
        s[..., 0, :] = wrap(b11 + b22, W); s[..., 1, :] = b11
        s[..., 2, :] = wrap(b12 - b22, W); s[..., 3, :] = wrap(b21 - b11, W)
        s[..., 4, :] = b22;                s[..., 5, :] = wrap(b11 + b12, W)
        s[..., 6, :] = wrap(b21 + b22, W)
        self.ntv[...] = av; self.nsv[...] = bv

    def commit(self):
        self.t, self.nt = self.nt, self.t; self.s, self.ns = self.ns, self.s
        self.tv, self.ntv = self.ntv, self.tv; self.sv, self.nsv = self.nsv, self.sv

    def reset(self):
        for a in (self.t, self.nt, self.s, self.ns, self.tv, self.ntv, self.sv, self.nsv):
            a[...] = 0


# --------------------------------------------------------------------------
# strassen_post.sv : stage1 regs (6 terms) + stage2 regs (4 quadrants) + valids
#   c12_b / c21_b are constant-zero registers -> folded as "+0" (identity).
# --------------------------------------------------------------------------
class StrassenPost:
    def __init__(self, M, QW, CW, batch=()):
        self.M, self.QW, self.CW = M, QW, CW
        self.a, self.na = _z(*(batch + (6, M))), _z(*(batch + (6, M)))
        self.c, self.nc = _z(*(batch + (4, M))), _z(*(batch + (4, M)))
        self.sv, self.nsv = _u(*batch), _u(*batch)
        self.ov, self.nov = _u(*batch), _u(*batch)

    def seq(self, iv, q):
        iv = np.asarray(iv)
        q = np.where(iv[..., None, None].astype(bool), q, 0)
        q = wrap(q, self.QW)                                     # $signed(qN[i*QW +: QW])
        q1, q2, q3, q4, q5, q6, q7 = (q[..., i, :] for i in range(7))
        a, c, old, C = self.na, self.nc, self.a, self.CW
        a[..., 0, :] = wrap(q1 + q4, C)   # c11_a
        a[..., 1, :] = wrap(q7 - q5, C)   # c11_b
        a[..., 2, :] = wrap(q3 + q5, C)   # c12_a  (c12_b = 0)
        a[..., 3, :] = wrap(q2 + q4, C)   # c21_a  (c21_b = 0)
        a[..., 4, :] = wrap(q1 - q2, C)   # c22_a
        a[..., 5, :] = wrap(q3 + q6, C)   # c22_b
        c[..., 0, :] = wrap(old[..., 0, :] + old[..., 1, :], C)
        c[..., 1, :] = old[..., 2, :]
        c[..., 2, :] = old[..., 3, :]
        c[..., 3, :] = wrap(old[..., 4, :] + old[..., 5, :], C)
        self.nsv[...] = iv
        self.nov[...] = self.sv

    def commit(self):
        self.a, self.na = self.na, self.a; self.c, self.nc = self.nc, self.c
        self.sv, self.nsv = self.nsv, self.sv; self.ov, self.nov = self.nov, self.ov

    def reset(self):
        for x in (self.a, self.na, self.c, self.nc, self.sv, self.nsv, self.ov, self.nov):
            x[...] = 0


# --------------------------------------------------------------------------
# 49 x mm_ws_systolic_dbuf.sv : b[3][X][Y], sr[k][d], v_skew, bk, p[X+1][Y]
# --------------------------------------------------------------------------
class LeafArray:
    def __init__(self, L=7, Q=7, X=8, Y=8, AW=18, BW=18, ACC=48, check_protocol=True):
        self.L, self.Q, self.X, self.Y = L, Q, X, Y
        self.AW, self.BW, self.ACC = AW, BW, ACC
        self.check_protocol = check_protocol
        self.dbg_cycle = -1
        self.b = _z(L, Q, X, 3, Y)          # RTL b[bank][k][j], stored [l,q,k,bank,j]
        # ---- FIX 9: per-FILL validity, not per-bank-forever ----
        self.written = np.zeros((L, Q, X, 3), bool)   # valid for the CURRENT fill
        self.ever = np.zeros((L, Q, X, 3), bool)      # ever written -> X vs STALE
        self.fill_next = np.zeros((L, 3), np.int8)    # checker-only: next expected row
        self.sr, self.nsr = _z(L, Q, X, X), _z(L, Q, X, X)
        self.v, self.nv = _u(L, Q, X + 1), _u(L, Q, X + 1)
        self.bk, self.nbk = _u(L, Q, X + 1), _u(L, Q, X + 1)   # (L,Q,X+1) : 3-D
        self.p, self.np = _z(L, Q, X + 1, Y), _z(L, Q, X + 1, Y)
        self.kk = np.arange(X)
        self.mask = np.tril(np.ones((X, X), bool))    # only d<=k exists in RTL

    def comb(self):
        X, Y = self.X, self.Y
        al = self.sr[:, :, self.kk, self.kk]                     # a_aligned[k] = sr[k][k]
        self.a_gated = np.where(self.v[:, :, :X].astype(bool), al, 0)

        # ---- FIX 1: bk is 3-D -> three slices, then two newaxes ----
        banks = self.bk[:, :, :X].astype(np.intp)                # (L,Q,X)
        idx = np.broadcast_to(banks[:, :, :, None, None], (self.L, self.Q, X, 1, Y))
        self.bsel = np.take_along_axis(self.b, idx, axis=3)[:, :, :, 0, :]  # b[bk[k]][k][j]

        # ---- FIX 2 + 9: check at the READ stage against CURRENT-FILL validity ----
        # equivalent to: for l,q,k: if v[l,q,k]: assert written[l,q,k,bk[l,q,k]]
        if self.check_protocol:
            w = np.take_along_axis(self.written, banks[:, :, :, None], axis=3)[..., 0]
            bad = self.v[:, :, :X].astype(bool) & ~w
            if bad.any():
                l, q, k = (int(t) for t in np.argwhere(bad)[0])
                bnk = int(banks[l, q, k])
                kind = ("STALE bank reuse (row holds a PREVIOUS tile's data)"
                        if self.ever[l, q, k, bnk] else
                        "UNWRITTEN bank (RTL would read X)")
                raise AssertionError(
                    f"{kind} @cycle {self.dbg_cycle}: subcore={l} leaf={q} k={k} "
                    f"bank={bnk} (v_skew[{k}]=1 but row {k} not loaded in this fill)")

        self.cvalid = self.v[:, :, X].astype(bool)               # c_valid = v_skew[X]

    def seq(self, av, a_in, a_bank, load_en, load_row, b_bank, s_in):
        X = self.X
        a_in = wrap(a_in, self.AW)                                 # $signed(a_row[k*A_W +: A_W])
        sr = self.nsr
        sr[:, :, :, 0] = np.where(av[:, :, None], a_in, 0)         # sr[0] <= valid?a_in:0
        sr[:, :, :, 1:] = self.sr[:, :, :, 0:X - 1]                # shift (OLD buffer)
        sr[:] = np.where(self.mask, sr, 0)                         # d>k does not exist
        v = self.nv;  v[:, :, 0] = av;               v[:, :, 1:] = self.v[:, :, :X]
        bk = self.nbk; bk[:, :, 0] = a_bank[:, None]; bk[:, :, 1:] = self.bk[:, :, :X]
        p = self.np
        p[:, :, 0, :] = 0                                          # p[0][j] <= 0
        p[:, :, 1:, :] = wrap(self.p[:, :, 0:X, :] +
                              self.a_gated[:, :, :, None] * self.bsel, self.ACC)
        if np.any(load_en):                                        # b write: in place, post-read
            s_w = wrap(s_in, self.BW)                              # $signed(b_row[j*B_W +: B_W])
            for l in range(self.L):
                if load_en[l]:
                    k = int(load_row[l])
                    # ---- FIX 9: row 0 starts a NEW FILL generation for this bank ----
                    if k == 0:
                        self.written[l, :, :, b_bank] = False
                    elif self.check_protocol and k != int(self.fill_next[l, b_bank]):
                        raise AssertionError(
                            f"Out-of-order B fill @cycle {self.dbg_cycle}: subcore={l} "
                            f"bank={b_bank} row={k} expected={int(self.fill_next[l, b_bank])}")
                    self.fill_next[l, b_bank] = k + 1
                    self.b[l, :, k, b_bank, :] = s_w[l]
                    self.written[l, :, k, b_bank] = True
                    self.ever[l, :, k, b_bank] = True

    def commit(self):
        self.sr, self.nsr = self.nsr, self.sr
        self.v, self.nv = self.nv, self.v
        self.bk, self.nbk = self.nbk, self.bk
        self.p, self.np = self.np, self.p

    def reset(self):
        for x in (self.sr, self.nsr, self.v, self.nv, self.bk, self.nbk, self.p, self.np):
            x[...] = 0
        # b itself intentionally NOT reset (matches RTL). Tracking is cleared
        # conservatively: the next LOAD_B refills bank 0 before any read.
        self.written[...] = False
        self.ever[...] = False
        self.fill_next[...] = 0


# --------------------------------------------------------------------------
# smm2_top_dbuf.sv + smm_mxu_flags.sv
# --------------------------------------------------------------------------
class SmmMxuFlagsRTL:
    def __init__(self, DATA_W=16, ACC_W=48, BLOCK_N=8, TOP_G=4, INFO_LAT=15, IW=7,
                 check_protocol=True, capture_vectors=False):
        self.BN, self.M, self.INFO_LAT, self.IW = BLOCK_N, TOP_G * BLOCK_N, INFO_LAT, IW
        self.DATA_W, self.ACC_W = DATA_W, ACC_W
        self.SUB_OUT_W, self.OUT_W = ACC_W + 2, ACC_W + 4          # 50 / 52
        self.N = self.M                                            # TOP_N = 32
        self.check_protocol = check_protocol
        self.capture_vectors = capture_vectors
        clog2_bn = (BLOCK_N - 1).bit_length() if BLOCK_N > 1 else 0
        self.CNT_W = clog2_bn + 1
        self.ROW_IDX_W = max(clog2_bn, 1)
        self.CNT_MASK = (1 << self.CNT_W) - 1
        self.ROW_MASK = (1 << self.ROW_IDX_W) - 1
        self.IW_MASK = (1 << IW) - 1
        self.top_pre = StrassenPre(self.M, DATA_W, DATA_W + 1)               # G=4
        self.sub_pre = StrassenPre(BLOCK_N, DATA_W + 1, DATA_W + 2, batch=(7,))
        self.leaves = LeafArray(7, 7, BLOCK_N, BLOCK_N, DATA_W + 2, DATA_W + 2, ACC_W,
                                check_protocol=check_protocol)               # FIX 3
        self.sub_post = StrassenPost(BLOCK_N, ACC_W, self.SUB_OUT_W, batch=(7,))
        self.top_post = StrassenPost(self.M, self.SUB_OUT_W, self.OUT_W)
        self.load_row_d, self.tag_d = _z(7), _z(7)
        self.info_pipe = _u(INFO_LAT)
        self.reset()

    # ---------------- reset ----------------
    def reset(self):
        self.state = IDLE
        self.b_cnt = self.a_cnt = self.inflight = 0
        self.compute_bank = self.top_load_row_d = 0
        self.tag_d1 = self.wb_d1 = self.wb_d2 = 0
        self.load_row_d[...] = 0; self.tag_d[...] = 0; self.info_pipe[...] = 0
        self.top_pre.reset(); self.sub_pre.reset()
        self.sub_post.reset(); self.top_post.reset(); self.leaves.reset()
        self.cycle = 0
        self._snap = {}
        self._vec = {}

    @property
    def state_name(self): return SNAME[self.state]

    def written_count(self, l=0, q=0, bank=None):
        """PRE-EDGE count of rows valid for the CURRENT fill of `bank`."""
        if bank is None: bank = self.compute_bank
        return int(self.leaves.written[l, q, :, bank].sum())

    def bank_status(self, bank=None, l=0, q=0):
        """Debug: per-fill occupancy of a bank (proves reuse invalidation)."""
        if bank is None: bank = self.compute_bank
        w = self.leaves.written[l, q, :, bank]
        return dict(bank=int(bank), rows_written=int(w.sum()),
                    rows=[int(i) for i in np.nonzero(w)[0]],
                    next_row=int(self.leaves.fill_next[l, bank]))

    # ---------------- packed port helpers (width-general) ----------------
    def _unpack_in(self, v):
        if self.DATA_W == 16:                       # fast path: contiguous LE int16
            return int_to_row(v).reshape(4, self.M)
        return unpack_vec(v, self.DATA_W, 4 * self.M).reshape(4, self.M)

    def _pack_out(self):
        return pack_vec(self.c_elems.reshape(-1), self.OUT_W)

    # ---------------- combinational (reads CURRENT regs only) ----------------
    def _comb(self, a_info, b_info):
        BN, st = self.BN, self.state
        self.leaves.dbg_cycle = self.cycle
        self.busy = st in (LOAD_B, COMPUTE)
        self.done = (st == DONE)
        self.start = bool(b_info & 1) and not self.busy and not self.done
        self.b_ready = (st in (LOAD_B, COMPUTE)) and (self.b_cnt < BN)
        self.a_ready = (st == COMPUTE) and (self.a_cnt < BN)
        self.pav = self.a_ready and bool(a_info & 1)
        self.pbv = self.b_ready and bool(b_info & 1)
        self.wb_acc = self.compute_bank if st == LOAD_B else (self.compute_bank + 1) % 3
        a_last = self.pav and self.a_cnt == BN - 1
        b_full = (self.b_cnt == BN) or (self.pbv and self.b_cnt == BN - 1)
        self.roll = (st == COMPUTE) and ((a_last and b_full) or
                                         (self.a_cnt == BN and self.b_cnt == BN))
        self.leaves.comb()
        self.sig_t_sub = self.sub_pre.t.copy()                       # leaf a_row
        self.sig_s_sub = self.sub_pre.s.copy()                       # leaf b_row
        self.sig_leaf_q = self.leaves.p[:, :, self.BN, :].copy()     # q1..q7 of each subcore
        self.sig_core_c = self.sub_post.c.reshape(7, 4 * self.BN).copy()
        self.q_valid_sub = self.leaves.cvalid.all(axis=1)
        self.core_c_valid = self.sub_post.ov.astype(bool)
        self.q_valid_top = bool(self.core_c_valid.all())
        self.c_valid = bool(self.top_post.ov) and (st == COMPUTE)
        self.c_info = int(self.info_pipe[self.INFO_LAT - 1])
        self.c_elems = self.top_post.c                               # (4,32) C11,C12,C21,C22

        # ---- FIX 4: PRE-EDGE snapshot, cycle-aligned with a DUT ReadOnly sample ----
        self._snap = dict(state=st, b_cnt=self.b_cnt, a_cnt=self.a_cnt,
                          inflight=self.inflight, compute_bank=self.compute_bank,
                          tag_d1=self.tag_d1, wb_d1=self.wb_d1, wb_d2=self.wb_d2,
                          top_load_row_d=self.top_load_row_d,
                          top_t_valid=int(self.top_pre.tv), top_s_valid=int(self.top_pre.sv),
                          q_valid=self.q_valid_top, c_valid_post=bool(self.top_post.ov),
                          wb_acc=self.wb_acc, roll=self.roll, start=self.start,
                          busy=self.busy, done=self.done, cycle=self.cycle)
        if self.capture_vectors:
            self._vec = dict(top_t=self.top_pre.t.copy(), top_s=self.top_pre.s.copy(),
                             core_c=self.sig_core_c, leaf_q=self.sig_leaf_q,
                             c_top=self.top_post.c.copy(),
                             info_pipe=self.info_pipe.copy())

    # ---------------- sequential (exact RHS, then commit) ----------------
    def _seq(self, a_info, a_row, b_info, b_row):
        BN, RM, CM = self.BN, self.ROW_MASK, self.CNT_MASK
        aq = self._unpack_in(a_row) if self.pav else np.zeros((4, self.M), I64)
        bq = self._unpack_in(b_row) if self.pbv else np.zeros((4, self.M), I64)
        self.top_pre.seq(self.pav, self.pbv, aq, bq)

        tv, sv = int(self.top_pre.tv), int(self.top_pre.sv)          # OLD regs
        self.sub_pre.seq(np.full(7, tv, dtype=np.uint8), np.full(7, sv, dtype=np.uint8),
                         self.top_pre.t.reshape(7, 4, BN),
                         self.top_pre.s.reshape(7, 4, BN))

        n_load_row = self.load_row_d.copy()
        if sv:
            n_load_row[:] = self.top_load_row_d
        n_tag = np.full(7, self.tag_d1, dtype=I64)                   # tag_d <= a_bank_tag

        # FIX 2: the old acceptance-time assertion was a FALSE rejection and is GONE.
        # FIX 9: bank-reuse invalidation lives in LeafArray.seq (row-0 generation).

        self.leaves.seq(av=self.sub_pre.tv.astype(bool)[:, None], a_in=self.sig_t_sub,
                        a_bank=self.tag_d, load_en=self.sub_pre.sv.astype(bool),
                        load_row=self.load_row_d, b_bank=self.wb_d2, s_in=self.sig_s_sub)
        self.sub_post.seq(self.q_valid_sub, self.sig_leaf_q)
        self.top_post.seq(self.q_valid_top, self.sig_core_c)

        st, bc, ac, cb, inf = self.state, self.b_cnt, self.a_cnt, self.compute_bank, self.inflight
        ns, nbc, nac, ncb, ninf = st, bc, ac, cb, inf
        if st == IDLE and self.start:                                ns = LOAD_B
        elif st == LOAD_B and bc == BN:                              ns = COMPUTE
        elif st == COMPUTE and ac == BN and bc == 0 and inf == 0:    ns = DONE
        elif st == DONE:                                             ns = IDLE
        if st == IDLE:
            if self.start: nbc = nac = ninf = 0
        elif st == LOAD_B:
            nbc = 0 if bc == BN else ((bc + 1) & CM if self.pbv else bc)
        elif st == COMPUTE:
            if self.roll: ncb, nac, nbc = (cb + 1) % 3, 0, 0
            else:
                nbc = (bc + 1) & CM if self.pbv else bc
                nac = (ac + 1) & CM if self.pav else ac
        if self.pav and not self.c_valid:    ninf = (inf + 1) & 0xFF
        elif self.c_valid and not self.pav:  ninf = (inf - 1) & 0xFF
        n_tlr = (bc & RM) if self.pbv else self.top_load_row_d
        n_tag_d1, n_wb_d1, n_wb_d2 = cb, self.wb_acc, self.wb_d1

        self.info_pipe[1:] = self.info_pipe[:-1].copy()
        self.info_pipe[0] = (a_info & self.IW_MASK) if self.pav else 0

        self.state, self.b_cnt, self.a_cnt = ns, nbc, nac
        self.compute_bank, self.inflight = ncb, ninf
        self.top_load_row_d, self.tag_d1 = n_tlr, n_tag_d1
        self.wb_d1, self.wb_d2 = n_wb_d1, n_wb_d2
        self.load_row_d, self.tag_d = n_load_row, n_tag
        self.top_pre.commit(); self.sub_pre.commit()
        self.sub_post.commit(); self.top_post.commit(); self.leaves.commit()

    # ---------------- one clock ----------------
    def step(self, a_info=0, a_row=0, b_info=0, b_row=0):
        self._comb(a_info, b_info)
        out = dict(a_ready=self.a_ready, b_ready=self.b_ready, c_valid=self.c_valid,
                   c_info=self.c_info, busy=self.busy, done=self.done,
                   active_bank=self.compute_bank, pre_a_valid=self.pav,
                   pre_b_valid=self.pbv, cycle=self.cycle, state=self.state,
                   c_row=self._pack_out() if self.c_valid else None)
        self._seq(a_info, a_row, b_info, b_row)
        self.cycle += 1
        return out

    # ---------------- optional RTL internal comparison ----------------
    def internals(self, vectors=None):
        """PRE-EDGE register snapshot (aligned with the DUT sample of the same cycle)."""
        d = dict(self._snap)
        if vectors is None: vectors = self.capture_vectors
        if vectors:
            if not self._vec:
                raise RuntimeError("construct with capture_vectors=True to compare vectors")
            v = self._vec
            tw = self.DATA_W + 1
            for i in range(7):
                d[f'top_t{i+1}'] = pack_vec(v['top_t'][i], tw)
                d[f'top_s{i+1}'] = pack_vec(v['top_s'][i], tw)
            for j, nm in enumerate(('c11_top', 'c12_top', 'c21_top', 'c22_top')):
                d[nm] = pack_vec(v['c_top'][j], self.OUT_W)
            for l in range(7):
                d[f'core_c{l}'] = pack_vec(v['core_c'][l], self.SUB_OUT_W)
        return d


class AccumMem:
    """tb_smm_ktile mock accum_mem: first_tile_k -> overwrite, else accumulate.

    push() returns the completed group matrix on the last row of a last_tile_k
    tile, else None -> use a LOCAL per-shard counter.
    """
    def __init__(self, N=32, block_n=8, check_align=True):
        from .bitops import RIDX, CIDX
        self.N, self.BN, self.check_align = N, block_n, check_align
        self.R, self.C = RIDX, CIDX
        self.Cd = np.zeros((N, N), I64); self.row = 0; self.finals = []

    def reset(self):
        """Call between shards (per-shard group indexing)."""
        self.Cd[...] = 0; self.row = 0; self.finals = []

    def push(self, row128, info):
        i = self.row
        if self.check_align and (info & 0b0010):        # new_tile_k must land on row 0
            assert i == 0, f"new_tile_k at row {i} (stream misaligned)"
        if info & 0b0100: self.Cd[self.R[i], self.C[i]] = row128   # first_tile_k
        else:             self.Cd[self.R[i], self.C[i]] += row128
        self.row = (self.row + 1) % self.BN
        if (info & 0b1000) and i == self.BN - 1:                   # last_tile_k, last row
            g = self.Cd.copy(); self.finals.append(g); return g
        return None


# --------------------------------------------------------------------------
# smoke tests: timing EMERGES; bank-reuse tracking is exercised and live
# --------------------------------------------------------------------------
if __name__ == "__main__":
    from .bitops import pack_tile, RIDX, CIDX
    rng = np.random.default_rng(0)
    T = 8                                     # banks 0,1,2,0,1,2,0,1 -> reuse exercised
    A = rng.integers(-32768, 32767, (T, 32, 32), dtype=I64)
    B = rng.integers(-32768, 32767, (T, 32, 32), dtype=I64)
    ap = [np.ascontiguousarray(pack_tile(A[t]).astype('<i2')).tobytes() for t in range(T)]
    bp = [np.ascontiguousarray(pack_tile(B[t]).astype('<i2')).tobytes() for t in range(T)]
    ri = lambda buf, i: int.from_bytes(buf[i * 256:(i + 1) * 256], 'little')

    def drive(m, a_seen, b_seen):
        av, bv = a_seen < T * 8, b_seen < T * 8
        return m.step(a_info=1 if av else 0,
                      a_row=ri(ap[a_seen // 8], a_seen % 8) if av else 0,
                      b_info=1 if bv else 0,
                      b_row=ri(bp[b_seen // 8], b_seen % 8) if bv else 0)

    m = SmmMxuFlagsRTL(check_protocol=True)
    a_seen = b_seen = c_seen = 0
    fa, fc, banks, hist0 = {}, {}, [], []
    done_at = None
    while done_at is None and m.cycle < 10000:
        hist0.append(m.written_count(bank=0))            # PRE-edge occupancy of bank 0
        o = drive(m, a_seen, b_seen)
        if o['pre_a_valid']:
            if a_seen % 8 == 0:
                fa[a_seen // 8] = o['cycle']; banks.append(o['active_bank'])
            a_seen += 1
        if o['pre_b_valid']:
            b_seen += 1
        if o['c_valid']:
            t = c_seen // 8
            if c_seen % 8 == 0:
                fc[t] = o['cycle']
            got = unpack_vec(o['c_row'], m.OUT_W, 128)
            exp = (A[t] @ B[t])[RIDX[c_seen % 8], CIDX[c_seen % 8]]
            assert np.array_equal(got, exp), f"data mismatch tile {t} row {c_seen % 8}"
            c_seen += 1
        if o['done']:
            done_at = o['cycle']

    lat = {fc[t] - fa[t] for t in range(T)}
    per = {fa[t] - fa[t - 1] for t in range(1, T)}
    assert lat == {15}, lat
    assert per == {8}, per
    assert done_at == cycles_for_tiles(T), (done_at, cycles_for_tiles(T))

    # FIX 9 proof: bank 0 fills to 8, is INVALIDATED on reuse, then refills to 8.
    seen8 = dropped = refilled = False
    for w in hist0:
        if w == 8:
            if dropped: refilled = True
            seen8 = True
        elif seen8:
            dropped = True
    assert seen8 and dropped and refilled, "bank-0 tracking never cleared on reuse"

    # negative control: the checker must actually FIRE on an injected hazard
    m2 = SmmMxuFlagsRTL(check_protocol=True)
    a2 = b2 = 0; fired = False
    for _ in range(200):
        if bool(m2.leaves.v[0, 0, 0]):                   # a stage-0 read is imminent
            m2.leaves.written[0, 0, :, :] = False         # inject stale/unwritten hazard
            try:
                drive(m2, a2, b2)
            except AssertionError:
                fired = True
            break
        o = drive(m2, a2, b2)
        a2 += o['pre_a_valid']; b2 += o['pre_b_valid']
    assert fired, "protocol checker did not fire on an injected hazard"

    print(f"[smoke] emergent latency={lat} period={per} done={done_at} (=8T+26) "
          f"banks={banks}")
    print(f"[smoke] {T} tiles bit-exact; bank-0 reuse invalidate+refill observed; "
          f"checker fires on injected hazard  OK")
