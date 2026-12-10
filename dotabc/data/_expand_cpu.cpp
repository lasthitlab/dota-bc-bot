// Fast OpenMP C++17 Track-Delta expander for WholeStream (bit-for-bit parity with dotabc.data.streams.expand).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

struct TablePtrs {
    const int32_t* cnt;   // [nb, 5]: tracks, runs, rows, events, d8
    const int32_t* tk;    // [Tc, nkeys]
    const int32_t* tn;    // [Tc]
    const int32_t* rs;    // [Rc]
    const int32_t* rl;    // [Rc]
    const int32_t* base;  // [Tc, C]
    const uint8_t* mode;  // [Tc, C]
    const int32_t* ev;    // [Ec, 3]
    const int8_t*  d8;    // [Dc]
    int32_t C;
    int32_t nkeys;
};

struct ExpandCfg {
    int32_t n;       // number of crops
    int32_t T;       // L + 1 (e.g. 257); outputs slice [1..T-1] -> L = T - 1
    int32_t nb;      // number of blocks
    int32_t world;   // 0=lane, 1=world
    int32_t MAXU;
    int32_t NF;
    int32_t NG;
    int32_t NGROUND;
    int32_t NSPOT;
    int32_t NTYPE;
    int32_t NSLOT;
    int32_t NA;
    int32_t KMOD;
    int32_t THEM_R;
    int32_t RUNE_ENT;
    int32_t att0, att1, att2;
    int32_t n_beh;        // bits.shape[2]
    int32_t n_ab_bits;    // bits.shape[1]
    int32_t n_keep;       // keep.shape[0]
    int32_t mod_words;    // 0 = legacy MI/MR/MS int16; >0 = bitpacked uint32[mod_words] + mf_sum bf16[3]
    int32_t aura_kind;    // 1-based aura kind id (0 if none)
    float LAGE_CAP;
    float WAVE_PERIOD;
    float POWER_PERIOD;
    float BOUNTY_PERIOD;
};

struct BlockOff {
    int32_t t0, r0, row0, e0, d0;
};

static std::vector<BlockOff> build_block_offs(const int32_t* cnt, int32_t nb) {
    std::vector<BlockOff> off(nb + 1);
    BlockOff cur{0, 0, 0, 0, 0};
    for (int32_t e = 0; e < nb; ++e) {
        off[e] = cur;
        cur.t0   += cnt[e * 5 + 0];
        cur.r0   += cnt[e * 5 + 1];
        cur.row0 += cnt[e * 5 + 2];
        cur.e0   += cnt[e * 5 + 3];
        cur.d0   += cnt[e * 5 + 4];
    }
    off[nb] = cur;
    return off;
}

// Compute per-track d8 byte offset within a block (matching streams.decode_table row-major (t, c) order).
struct TrackMeta {
    int32_t tlen;
    int32_t row_start;  // local row inside block
    int32_t run_start;  // local run index inside block
    int32_t nruns;
    int32_t d8_start;   // local d8 offset inside block
};

// Decode a single track's selected columns into flat array [tlen * nsel] (row-major by row_in_track, sel_col).
// ev_by_row: events for this block already grouped or sorted? We index events per local row in block!
struct EvRec {
    uint16_t col;
    uint8_t  kind;
    int32_t  val;
};

static inline void build_block_events(
    const int32_t* ev, int32_t e0, int32_t ne, int32_t nrows,
    std::vector<int32_t>& head, std::vector<int32_t>& next, std::vector<EvRec>& recs
) {
    head.assign(nrows, -1);
    next.resize(ne);
    recs.resize(ne);
    // Insert in forward order, but if multiple events hit the same (row, col, kind), later event wins in JAX .at[].set!
    // Iterating head->next will visit in reverse order if prepended; so store tail or iterate in reverse.
    // Simple: push in reverse so head->next visits in forward order!
    for (int32_t i = ne - 1; i >= 0; --i) {
        int32_t r = ev[(e0 + i) * 3 + 0] & 65535;
        if (r < 0 || r >= nrows) continue;
        int32_t ck = ev[(e0 + i) * 3 + 1];
        recs[i] = {static_cast<uint16_t>(ck >> 1), static_cast<uint8_t>(ck & 1), ev[(e0 + i) * 3 + 2]};
        next[i] = head[r];
        head[r] = i;
    }
}

static inline void decode_track_cols(
    const TablePtrs& tbl, int32_t g_tid, const TrackMeta& tm, int32_t blk_d8_off,
    const int32_t* sel_cols, int32_t nsel, const int32_t* col_to_sel,
    const std::vector<int32_t>& ev_head, const std::vector<int32_t>& ev_next, const std::vector<EvRec>& ev_recs,
    int32_t* out_vals  // [tlen, nsel]
) {
    const int32_t C = tbl.C;
    const int32_t tlen = tm.tlen;
    if (tlen <= 0) return;

    // Precompute d8 offset for each selected col in this track
    int32_t d8_col_off[64];
    int32_t dcur = blk_d8_off + tm.d8_start;
    const uint8_t* mrow = tbl.mode + static_cast<int64_t>(g_tid) * C;
    for (int32_t c = 0; c < C; ++c) {
        int32_t sc = col_to_sel[c];
        if (sc >= 0) d8_col_off[sc] = dcur;
        if (mrow[c] == 3) dcur += (tlen - 1);
    }

    int32_t cur_v[64];
    int32_t cur_d[64];
    uint8_t md_s[64];
    const int32_t* brow = tbl.base + static_cast<int64_t>(g_tid) * C;
    for (int32_t s = 0; s < nsel; ++s) {
        int32_t c = sel_cols[s];
        cur_v[s] = brow[c];
        cur_d[s] = 0;
        md_s[s]  = mrow[c];
    }

    for (int32_t r = 0; r < tlen; ++r) {
        const int32_t lrow = tm.row_start + r;
        uint8_t has_set[64];
        int32_t set_val[64];
        std::memset(has_set, 0, static_cast<size_t>(nsel));
        for (int32_t ei = ev_head[lrow]; ei >= 0; ei = ev_next[ei]) {
            const EvRec& er = ev_recs[ei];
            if (er.col < C) {
                int32_t s = col_to_sel[er.col];
                if (s >= 0) {
                    if (er.kind == 0) {
                        has_set[s] = 1;
                        set_val[s] = er.val;
                    } else {
                        cur_d[s] = er.val;
                    }
                }
            }
        }
        int32_t* dst = out_vals + static_cast<int64_t>(r) * nsel;
        if (r == 0) {
            for (int32_t s = 0; s < nsel; ++s) {
                if (has_set[s]) cur_v[s] = set_val[s];
                dst[s] = cur_v[s];
            }
        } else {
            for (int32_t s = 0; s < nsel; ++s) {
                if (has_set[s]) {
                    cur_v[s] = set_val[s];
                } else if (md_s[s] == 2) {
                    cur_v[s] += cur_d[s];
                } else if (md_s[s] == 3) {
                    cur_v[s] += static_cast<int32_t>(tbl.d8[d8_col_off[s] + (r - 1)]);
                }
                dst[s] = cur_v[s];
            }
        }
    }
}

struct UnitRow {
    int32_t g_row;     // global row index across all blocks (for tie-breaking)
    int32_t crop_tr;   // track index within crop (for prev-step lookup)
    int32_t blk_idx;   // block index e
    int32_t blk_ut;    // track index inside block e (for modifier lookup)
    int32_t step;      // crop-local step [0..T-1]
    uint8_t valid;     // 1 if step >= mf[e]
    int32_t ent;
    int32_t v[35];     // decoded u columns in canonical order (35 cols)
};

// Canonical 35 decoded u columns (matching streams.py lines 497-503):
// 0:kind, 1:side, 2:x, 3:y, 4:z, 5:hp, 6:health, 7:seen, 8:fx, 9:fy, 10:act, 11:lage, 12:inc,
// 13:sp, 14:sx, 15:sy, 16:dmg, 17:spa, 18:apt, 19:proj, 20:rng, 21:rngb, 22:armor, 23:hlvl, 24:bdp,
// 25:fog, 26:vh, 27:vmh, 28:vm, 29:vmm, 30:vhr, 31:vmr, 32:rst, 33:rty, 34:rsn

}  // namespace

extern "C" void expand_cpu_f(
    const ExpandCfg* cfg_ptr,
    // blk arrays
    const int32_t* blk_c, const int32_t* blk_base, const int32_t* blk_mf, const int32_t* blk_s0,
    // meta arrays
    const int32_t* meta_hi,   // [n, 3]
    const int32_t* meta_rad,  // [n]
    // tables: u, m, a, g, h
    const TablePtrs* tbl_u,
    const TablePtrs* tbl_m,
    const TablePtrs* tbl_a,
    const TablePtrs* tbl_g,
    const TablePtrs* tbl_h,
    // static lookup tables
    const float* div_tbl,     // [4, 65536] (DEN = 255, 10, 100, 1000)
    const float* tab_bits,    // [n_kv, n_ab_bits, n_beh]
    const float* tab_t2,      // [n_kv]
    const uint8_t* tab_keep,  // [n_keep]
    const int32_t* tab_sub,   // [n_keep] mod_id -> compact subset index (0..n_sub-1), used when mod_words > 0
    const int32_t* tab_kind,  // [n_keep] mod_id -> kind id (0 if none), used when mod_words > 0
    const float* tab_cell,    // [NCELL, 3]
    // outputs (already sliced to L = T - 1 steps!)
    uint16_t* out_X,   // [n, L, MAXU, NF] bf16
    float*    out_G,   // [n, L, NG] f32
    uint8_t*  out_M,   // [n, L, MAXU] bool
    int16_t*  out_ENT, // [n, L, MAXU] int16
    int16_t*  out_MI,  // [n, L, MAXU, KMOD] int16
    int16_t*  out_MR,  // [n, L, MAXU, KMOD] int16
    int16_t*  out_MS,  // [n, L, MAXU, KMOD] int16
    uint16_t* out_A,   // [n, L, NA, FA] bf16
    int32_t*  out_AI,  // [n, L, NA] int32
    uint8_t*  out_AM   // [n, L, NA] bool
) {
    const ExpandCfg cfg = *cfg_ptr;
    const int32_t n = cfg.n;
    const int32_t T = cfg.T;
    const int32_t L = T - 1;
    const int32_t nb = cfg.nb;
    const int32_t MAXU = cfg.MAXU;
    const int32_t NF = cfg.NF;
    const int32_t NG = cfg.NG;
    const int32_t NA = cfg.NA;
    const int32_t KMOD = cfg.KMOD;
    const int32_t FA = 19 + cfg.n_beh;  // 2 + 6 + 11 + n_beh

    // Build per-block offsets for all 5 tables
    auto off_u = build_block_offs(tbl_u->cnt, nb);
    auto off_m = build_block_offs(tbl_m->cnt, nb);
    auto off_a = build_block_offs(tbl_a->cnt, nb);
    auto off_g = build_block_offs(tbl_g->cnt, nb);
    auto off_h = build_block_offs(tbl_h->cnt, nb);

    // Group blocks by crop ci
    std::vector<std::vector<int32_t>> crop_blks(n);
    for (int32_t e = 0; e < nb; ++e) {
        int32_t c = blk_c[e];
        if (c >= 0 && c < n) crop_blks[c].push_back(e);
    }

    // Column selection maps
    int32_t u_sel[35] = {
        0, 1,
        cfg.world ? 25 : 2, cfg.world ? 26 : 3, 4, 5, 6, 7,
        cfg.world ? 27 : 8, cfg.world ? 28 : 9, 10, 11, 12, 13,
        cfg.world ? 29 : 14, cfg.world ? 30 : 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24,
        31, 32, 33, 34, 35, 36, 37, 38, 39, 40
    };
    int32_t u_c2s[64];
    std::fill(u_c2s, u_c2s + 64, -1);
    for (int32_t i = 0; i < 35; ++i) u_c2s[u_sel[i]] = i;

    int32_t h_sel[4] = {cfg.world ? 4 : 0, cfg.world ? 5 : 1, cfg.world ? 6 : 2, cfg.world ? 7 : 3};
    int32_t h_c2s[16];
    std::fill(h_c2s, h_c2s + 16, -1);
    for (int32_t i = 0; i < 4; ++i) h_c2s[h_sel[i]] = i;

    int32_t g_sel[35];
    for (int32_t i = 0; i < 32; ++i) g_sel[i] = cfg.world ? (33 + i) : i;
    g_sel[32] = 32; // mana
    g_sel[33] = 65; // tod
    g_sel[34] = 66; // alive
    int32_t g_c2s[70];
    std::fill(g_c2s, g_c2s + 70, -1);
    for (int32_t i = 0; i < 35; ++i) g_c2s[g_sel[i]] = i;

    int32_t m_sel[2] = {0, 1};
    int32_t m_c2s[4] = {0, 1, -1, -1};

    int32_t a_sel[11] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    int32_t a_c2s[16];
    std::fill(a_c2s, a_c2s + 16, -1);
    for (int32_t i = 0; i < 11; ++i) a_c2s[i] = i;

    const float* div255  = div_tbl + 0 * 65536;
    const float* div10   = div_tbl + 1 * 65536;
    const float* div100  = div_tbl + 2 * 65536;
    const float* div1000 = div_tbl + 3 * 65536;
    auto qdiv = [](const float* dt, int32_t v) -> float {
        if (v < -32768) v = -32768;
        if (v > 32767)  v = 32767;
        return dt[v + 32768];
    };

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t ci = 0; ci < n; ++ci) {
        const auto& blks = crop_blks[ci];
        const int32_t s0 = blk_s0[ci];
        const int32_t ks_ep = meta_hi[ci * 3 + 2];
        const float t2_row = tab_t2[ks_ep];
        const float rad_val = (cfg.world ? static_cast<float>(meta_rad[ci]) : 0.0f);

        // Zero-init this crop's outputs
        const int64_t x_off   = static_cast<int64_t>(ci) * L * MAXU * NF;
        const int64_t g_off   = static_cast<int64_t>(ci) * L * NG;
        const int64_t m_off   = static_cast<int64_t>(ci) * L * MAXU;
        const int64_t mod_off = static_cast<int64_t>(ci) * L * MAXU * KMOD;
        const int64_t bits_off = static_cast<int64_t>(ci) * L * MAXU * cfg.mod_words;
        const int64_t mf_off  = static_cast<int64_t>(ci) * L * MAXU * 3;
        const int64_t a_off   = static_cast<int64_t>(ci) * L * NA * FA;
        const int64_t ai_off  = static_cast<int64_t>(ci) * L * NA;

        std::memset(out_X + x_off, 0, static_cast<size_t>(L) * MAXU * NF * sizeof(uint16_t));
        std::memset(out_G + g_off, 0, static_cast<size_t>(L) * NG * sizeof(float));
        std::memset(out_M + m_off, 0, static_cast<size_t>(L) * MAXU * sizeof(uint8_t));
        std::fill_n(out_ENT + m_off, static_cast<size_t>(L) * MAXU, static_cast<int16_t>(-32768));
        uint32_t* out_bits = reinterpret_cast<uint32_t*>(out_MI);
        uint16_t* out_mf   = reinterpret_cast<uint16_t*>(out_MR);
        if (cfg.mod_words > 0) {
            std::memset(out_bits + bits_off, 0, static_cast<size_t>(L) * MAXU * cfg.mod_words * sizeof(uint32_t));
        } else {
            std::memset(out_MI + mod_off, 0, static_cast<size_t>(L) * MAXU * KMOD * sizeof(int16_t));
            std::memset(out_MR + mod_off, 0, static_cast<size_t>(L) * MAXU * KMOD * sizeof(int16_t));
            std::memset(out_MS + mod_off, 0, static_cast<size_t>(L) * MAXU * KMOD * sizeof(int16_t));
        }
        std::memset(out_A + a_off, 0, static_cast<size_t>(L) * NA * FA * sizeof(uint16_t));
        std::memset(out_AI + ai_off, 0, static_cast<size_t>(L) * NA * sizeof(int32_t));
        std::memset(out_AM + ai_off, 0, static_cast<size_t>(L) * NA * sizeof(uint8_t));

        // Thread-local scratch buffers
        std::vector<int32_t> ev_head, ev_next;
        std::vector<EvRec> ev_recs;
        std::vector<int32_t> tbuf;

        // ---------- 1) Decode H table ----------
        std::vector<int32_t> h_lat(T, 0), h_cell(T, 0), h_age(T, 0), h_tgt(T, -1);
        for (int32_t e : blks) {
            const int32_t nt = tbl_h->cnt[e * 5 + 0];
            const int32_t nrows = tbl_h->cnt[e * 5 + 2];
            const int32_t ne = tbl_h->cnt[e * 5 + 3];
            if (nt <= 0 || nrows <= 0) continue;
            build_block_events(tbl_h->ev, off_h[e].e0, ne, nrows, ev_head, ev_next, ev_recs);
            int32_t lrow = 0, lrun = 0, ld8 = 0;
            for (int32_t lt = 0; lt < nt; ++lt) {
                int32_t gtid = off_h[e].t0 + lt;
                int32_t nruns = tbl_h->tn[gtid];
                int32_t tlen = 0;
                for (int32_t ri = 0; ri < nruns; ++ri) tlen += tbl_h->rl[off_h[e].r0 + lrun + ri];
                TrackMeta tm{tlen, lrow, lrun, nruns, ld8};
                tbuf.resize(static_cast<size_t>(tlen) * 4);
                decode_track_cols(*tbl_h, gtid, tm, off_h[e].d0, h_sel, 4, h_c2s, ev_head, ev_next, ev_recs, tbuf.data());
                int32_t rpos = 0;
                const int32_t b_base = blk_base[e];
                const int32_t b_mf = blk_mf[e];
                for (int32_t ri = 0; ri < nruns; ++ri) {
                    int32_t rs = tbl_h->rs[off_h[e].r0 + lrun + ri];
                    int32_t rl = tbl_h->rl[off_h[e].r0 + lrun + ri];
                    for (int32_t k = 0; k < rl; ++k, ++rpos) {
                        int32_t st = rs + k;
                        int32_t cs = st + b_base - s0;
                        if (cs >= 0 && cs < T && st >= b_mf) {
                            h_lat[cs]  = tbuf[rpos * 4 + 0];
                            h_cell[cs] = tbuf[rpos * 4 + 1];
                            h_age[cs]  = tbuf[rpos * 4 + 2];
                            h_tgt[cs]  = tbuf[rpos * 4 + 3];
                        }
                    }
                }
                int32_t m3 = 0;
                const uint8_t* mr = tbl_h->mode + static_cast<int64_t>(gtid) * tbl_h->C;
                for (int32_t c = 0; c < tbl_h->C; ++c) m3 += (mr[c] == 3);
                lrow += tlen; lrun += nruns; ld8 += m3 * (tlen - 1);
            }
        }

        // ---------- 2) Decode G table ----------
        std::vector<int32_t> g_vals(static_cast<size_t>(T) * 35, 0);
        std::vector<uint8_t> g_pres(T, 0);
        for (int32_t e : blks) {
            const int32_t nt = tbl_g->cnt[e * 5 + 0];
            const int32_t nrows = tbl_g->cnt[e * 5 + 2];
            const int32_t ne = tbl_g->cnt[e * 5 + 3];
            if (nt <= 0 || nrows <= 0) continue;
            build_block_events(tbl_g->ev, off_g[e].e0, ne, nrows, ev_head, ev_next, ev_recs);
            int32_t lrow = 0, lrun = 0, ld8 = 0;
            for (int32_t lt = 0; lt < nt; ++lt) {
                int32_t gtid = off_g[e].t0 + lt;
                int32_t nruns = tbl_g->tn[gtid];
                int32_t tlen = 0;
                for (int32_t ri = 0; ri < nruns; ++ri) tlen += tbl_g->rl[off_g[e].r0 + lrun + ri];
                TrackMeta tm{tlen, lrow, lrun, nruns, ld8};
                tbuf.resize(static_cast<size_t>(tlen) * 35);
                decode_track_cols(*tbl_g, gtid, tm, off_g[e].d0, g_sel, 35, g_c2s, ev_head, ev_next, ev_recs, tbuf.data());
                int32_t rpos = 0;
                const int32_t b_base = blk_base[e];
                const int32_t b_mf = blk_mf[e];
                for (int32_t ri = 0; ri < nruns; ++ri) {
                    int32_t rs = tbl_g->rs[off_g[e].r0 + lrun + ri];
                    int32_t rl = tbl_g->rl[off_g[e].r0 + lrun + ri];
                    for (int32_t k = 0; k < rl; ++k, ++rpos) {
                        int32_t st = rs + k;
                        int32_t cs = st + b_base - s0;
                        if (cs >= 0 && cs < T && st >= b_mf) {
                            std::memcpy(&g_vals[static_cast<size_t>(cs) * 35], &tbuf[static_cast<size_t>(rpos) * 35], 35 * sizeof(int32_t));
                            g_pres[cs] = 1;
                        }
                    }
                }
                int32_t m3 = 0;
                const uint8_t* mr = tbl_g->mode + static_cast<int64_t>(gtid) * tbl_g->C;
                for (int32_t c = 0; c < tbl_g->C; ++c) m3 += (mr[c] == 3);
                lrow += tlen; lrun += nruns; ld8 += m3 * (tlen - 1);
            }
        }

        // ---------- 3) Decode U table ----------
        std::vector<UnitRow> urows;
        urows.reserve(4096);
        int32_t n_crop_utracks = 0;
        // Map (block_local_idx_in_crop, blk_ut) -> crop_tr
        std::vector<int32_t> blk_ut_base(blks.size() + 1, 0);
        for (size_t bi = 0; bi < blks.size(); ++bi) {
            blk_ut_base[bi] = n_crop_utracks;
            n_crop_utracks += tbl_u->cnt[blks[bi] * 5 + 0];
        }
        blk_ut_base[blks.size()] = n_crop_utracks;

        // Track-step -> urows index for prev-step lookup (vall) and modifier lookup (valid)
        std::vector<int32_t> tr_step_all(static_cast<size_t>(n_crop_utracks) * T, -1);
        std::vector<int32_t> tr_step_val(static_cast<size_t>(n_crop_utracks) * T, -1);
        std::vector<std::vector<int32_t>> step_rows(T);

        for (size_t bi = 0; bi < blks.size(); ++bi) {
            const int32_t e = blks[bi];
            const int32_t nt = tbl_u->cnt[e * 5 + 0];
            const int32_t nrows = tbl_u->cnt[e * 5 + 2];
            const int32_t ne = tbl_u->cnt[e * 5 + 3];
            if (nt <= 0 || nrows <= 0) continue;
            build_block_events(tbl_u->ev, off_u[e].e0, ne, nrows, ev_head, ev_next, ev_recs);
            int32_t lrow = 0, lrun = 0, ld8 = 0;
            const int32_t b_base = blk_base[e];
            const int32_t b_mf = blk_mf[e];
            for (int32_t lt = 0; lt < nt; ++lt) {
                int32_t gtid = off_u[e].t0 + lt;
                int32_t crop_tr = blk_ut_base[bi] + lt;
                int32_t nruns = tbl_u->tn[gtid];
                int32_t tlen = 0;
                for (int32_t ri = 0; ri < nruns; ++ri) tlen += tbl_u->rl[off_u[e].r0 + lrun + ri];
                TrackMeta tm{tlen, lrow, lrun, nruns, ld8};
                tbuf.resize(static_cast<size_t>(tlen) * 35);
                decode_track_cols(*tbl_u, gtid, tm, off_u[e].d0, u_sel, 35, u_c2s, ev_head, ev_next, ev_recs, tbuf.data());
                int32_t ent = tbl_u->tk[gtid];
                int32_t rpos = 0;
                for (int32_t ri = 0; ri < nruns; ++ri) {
                    int32_t rs = tbl_u->rs[off_u[e].r0 + lrun + ri];
                    int32_t rl = tbl_u->rl[off_u[e].r0 + lrun + ri];
                    for (int32_t k = 0; k < rl; ++k, ++rpos) {
                        int32_t st = rs + k;
                        int32_t cs = st + b_base - s0;
                        if (cs >= 0 && cs < T) {
                            uint8_t is_val = (st >= b_mf) ? 1 : 0;
                            int32_t ui = static_cast<int32_t>(urows.size());
                            UnitRow ur;
                            ur.g_row = off_u[e].row0 + lrow + rpos;
                            ur.crop_tr = crop_tr;
                            ur.blk_idx = static_cast<int32_t>(bi);
                            ur.blk_ut = lt;
                            ur.step = cs;
                            ur.valid = is_val;
                            ur.ent = ent;
                            std::memcpy(ur.v, &tbuf[static_cast<size_t>(rpos) * 35], 35 * sizeof(int32_t));
                            urows.push_back(ur);
                            tr_step_all[static_cast<size_t>(crop_tr) * T + cs] = ui;
                            if (is_val) {
                                tr_step_val[static_cast<size_t>(crop_tr) * T + cs] = ui;
                                step_rows[cs].push_back(ui);
                            }
                        }
                    }
                }
                int32_t m3 = 0;
                const uint8_t* mr = tbl_u->mode + static_cast<int64_t>(gtid) * tbl_u->C;
                for (int32_t c = 0; c < tbl_u->C; ++c) m3 += (mr[c] == 3);
                lrow += tlen; lrun += nruns; ld8 += m3 * (tlen - 1);
            }
        }

        // Per-step hero finding & prev_valid_step
        std::vector<int32_t> hero_ui(T, -1);
        std::vector<int32_t> prev_val_step(T, -1);
        int32_t last_v = -1;
        for (int32_t t = 0; t < T; ++t) {
            prev_val_step[t] = last_v;
            int32_t best_h = -1;
            for (int32_t ui : step_rows[t]) {
                if (urows[ui].v[0] == 0) {
                    if (best_h < 0 || urows[ui].g_row < urows[best_h].g_row) best_h = ui;
                }
            }
            hero_ui[t] = best_h;
            if (best_h >= 0) last_v = t;
        }

        // Map urows index -> assigned rank [0..MAXU-1] (or -1 if dropped)
        std::vector<int8_t> u_rank(urows.size(), -1);
        std::vector<std::pair<int64_t, int32_t>> others;
        others.reserve(64);

        // Emit X, M, ENT, G for t = 1..T-1 (out_t = t - 1)
        const int64_t them_r2 = static_cast<int64_t>(cfg.THEM_R) * cfg.THEM_R;
        for (int32_t t = 1; t < T; ++t) {
            const int32_t ot = t - 1;
            const int32_t hui = hero_ui[t];
            if (hui < 0) continue;

            const UnitRow& H = urows[hui];
            const int32_t hx = H.v[2], hy = H.v[3], hz = H.v[4];

            // Find their hero & rune spots & other units
            int32_t tui = -1;
            int32_t rune_ui[4] = {-1, -1, -1, -1};
            others.clear();
            for (int32_t ui : step_rows[t]) {
                const UnitRow& U = urows[ui];
                const int32_t kd = U.v[0];
                if (ui == hui) continue;
                if (kd == 1) {
                    if (tui < 0 || U.g_row < urows[tui].g_row) tui = ui;
                } else if (kd == 6) {
                    int32_t rk = U.ent - cfg.RUNE_ENT;
                    if (rk >= 0 && rk < cfg.NSPOT) {
                        if (rune_ui[rk] < 0 || U.g_row < urows[rune_ui[rk]].g_row) rune_ui[rk] = ui;
                    }
                } else if (kd >= 2) {
                    int64_t dx = static_cast<int64_t>(U.v[2]) - hx;
                    int64_t dy = static_cast<int64_t>(U.v[3]) - hy;
                    others.push_back({dx * dx + dy * dy, ui});
                }
            }
            bool them_ok = false;
            if (tui >= 0) {
                int64_t dx = static_cast<int64_t>(urows[tui].v[2]) - hx;
                int64_t dy = static_cast<int64_t>(urows[tui].v[3]) - hy;
                them_ok = (cfg.THEM_R <= 0) || (dx * dx + dy * dy <= them_r2);
            }
            std::sort(others.begin(), others.end(), [&](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first < b.first;
                return urows[a.second].g_row < urows[b.second].g_row;
            });

            // Assign ranks
            int32_t slot_ui[64];
            int32_t nslots = 0;
            slot_ui[nslots++] = hui;
            u_rank[hui] = 0;
            if (them_ok && nslots < MAXU) {
                slot_ui[nslots] = tui;
                u_rank[tui] = static_cast<int8_t>(nslots);
                ++nslots;
            }
            for (const auto& pr_o : others) {
                if (nslots >= MAXU) break;
                int32_t ui = pr_o.second;
                slot_ui[nslots] = ui;
                u_rank[ui] = static_cast<int8_t>(nslots);
                ++nslots;
            }

            // History for this step
            const int32_t lat = h_lat[t];
            const bool la = lat > 0;
            const int32_t t_ = lat - 1;
            const int32_t lq = (la && t_ == 2) ? h_tgt[t] : -1;
            const int32_t pt = prev_val_step[t];

            // Emit X, M, ENT for each kept slot
            for (int32_t rk = 0; rk < nslots; ++rk) {
                const int32_t ui = slot_ui[rk];
                const UnitRow& U = urows[ui];
                const int32_t kd = U.v[0];
                const int32_t kcol = (kd == 5) ? 14 : kd;
                const int32_t dx = U.v[2] - hx;
                const int32_t dy = U.v[3] - hy;
                const int32_t dz = U.v[4] - hz;
                const float d2f = static_cast<float>(static_cast<int64_t>(dx) * dx + static_cast<int64_t>(dy) * dy);
                const float dist = std::sqrt(d2f) / 1000.0f;
                const int32_t seen_raw = U.v[7];
                const bool sk = (seen_raw > 0) || (rk == 0);
                const int32_t seen = (rk == 0) ? 0 : seen_raw;
                const int32_t act = U.v[10];
                const bool act_att = (act == cfg.att0) || (act == cfg.att1) || (act == cfg.att2);
                const bool sp = sk && (U.v[13] > 0);
                const bool fog = U.v[25] > 0;

                int32_t pr_ui = (pt >= 0) ? tr_step_all[static_cast<size_t>(U.crop_tr) * T + pt] : -1;
                bool hit = (pr_ui >= 0) && !fog && !(urows[pr_ui].v[25] > 0);
                float dpx = 0.0f, dpy = 0.0f, dhp = 0.0f;
                if (hit) {
                    const UnitRow& P = urows[pr_ui];
                    dpx = static_cast<float>(U.v[2] - P.v[2]) / 100.0f;
                    dpy = static_cast<float>(U.v[3] - P.v[3]) / 100.0f;
                    dhp = static_cast<float>(U.v[5] - P.v[5]) / 255.0f;
                }
                const float wz = cfg.world ? 1.0f : 0.0f;
                const float lage_v = sk ? (std::min(static_cast<float>(U.v[11]) / 30.0f, cfg.LAGE_CAP) / cfg.LAGE_CAP) : 0.0f;

                float cols[45] = {
                    static_cast<float>(kcol == 0), static_cast<float>(kcol == 1),
                    static_cast<float>(kcol == 2), static_cast<float>(kcol == 3), static_cast<float>(kcol == 4),
                    static_cast<float>(U.v[1]),
                    static_cast<float>(dx) / 1000.0f, static_cast<float>(dy) / 1000.0f, dist,
                    static_cast<float>(dz) / 100.0f,
                    static_cast<float>(U.v[5]) / 255.0f, static_cast<float>(U.v[6]) / 1000.0f,
                    static_cast<float>(seen), static_cast<float>(sk && act_att), static_cast<float>(kcol == 14),
                    lage_v,
                    sk ? static_cast<float>(U.v[12]) / 3.0f : 0.0f,
                    sp ? static_cast<float>(U.v[14]) / 1000.0f : 0.0f,
                    sp ? static_cast<float>(U.v[15]) / 1000.0f : 0.0f,
                    dpx, dpy, dhp, static_cast<float>(hit),
                    static_cast<float>(U.v[8]) / 100.0f, static_cast<float>(U.v[9]) / 100.0f,
                    static_cast<float>((lq >= 0) && (U.ent == lq)),
                    static_cast<float>(U.v[16]) / 100.0f, static_cast<float>(U.v[17]) / 2000.0f,
                    static_cast<float>(U.v[18]) / 1000.0f, static_cast<float>(U.v[19]) / 1000.0f,
                    static_cast<float>(U.v[20] + U.v[21]) / 1000.0f, static_cast<float>(U.v[22]) / 100.0f,
                    ((kd <= 1) && (sk || fog)) ? static_cast<float>(U.v[23]) / 30.0f : 0.0f,
                    ((kd == 5) && (static_cast<float>(U.v[16]) > t2_row)) ? static_cast<float>(U.v[24]) : 0.0f,
                    static_cast<float>(fog),
                    std::min(static_cast<float>(U.v[25]) / 600.0f, 1.0f),
                    wz * static_cast<float>(U.v[2]) / 4096.0f,
                    wz * static_cast<float>(U.v[3]) / 4096.0f,
                    wz * static_cast<float>(U.v[4]) / 256.0f,
                    static_cast<float>(U.v[26]) / 1000.0f, static_cast<float>(U.v[27]) / 1000.0f,
                    static_cast<float>(U.v[28]) / 1000.0f, static_cast<float>(U.v[29]) / 1000.0f,
                    static_cast<float>(U.v[30]) / 1000.0f, static_cast<float>(U.v[31]) / 1000.0f
                };

                const int64_t slot_idx = static_cast<int64_t>(ot) * MAXU + rk;
                uint16_t* xdst = out_X + x_off + slot_idx * NF;
                for (int32_t f = 0; f < NF; ++f) xdst[f] = f32_to_bf16(cols[f]);
                out_M[m_off + slot_idx] = 1;
                out_ENT[m_off + slot_idx] = static_cast<int16_t>(U.ent);
            }

            // Emit G for step t (out_t = ot)
            float* gdst = out_G + g_off + static_cast<int64_t>(ot) * NG;
            int32_t gi = 0;
            gdst[gi++] = qdiv(div255, H.v[5]);
            for (int32_t k = 0; k < cfg.NTYPE; ++k) gdst[gi++] = static_cast<float>(la && (t_ == k));
            const bool mv = la && (t_ == 1);
            const int32_t hc = h_cell[t];
            for (int32_t i = 0; i < 3; ++i) gdst[gi++] = mv ? tab_cell[hc * 3 + i] : 0.0f;
            gdst[gi++] = la ? qdiv(div10, h_age[t]) : 0.0f;
            const bool gp = g_pres[t] != 0;
            const int32_t* gmv = &g_vals[static_cast<size_t>(t) * 35];
            for (int32_t i = 0; i < cfg.NGROUND; ++i) gdst[gi++] = gp ? qdiv(div100, gmv[i] - hz) : 0.0f;
            gdst[gi++] = gp ? qdiv(div1000, gmv[cfg.NGROUND]) : 0.0f;
            gdst[gi++] = rad_val;
            const float tg = static_cast<float>(t + s0) / 10.0f;
            const float tod = static_cast<float>(gmv[33]) / 10000.0f;
            const bool day = (tod >= 0.25f) && (tod < 0.75f);
            const float nx = day ? 0.75f : (tod < 0.25f ? 0.25f : 1.25f);
            const float tm[6] = {
                tg / 600.0f,
                std::fmod(tg, cfg.WAVE_PERIOD) / cfg.WAVE_PERIOD,
                static_cast<float>(day),
                (nx - tod) * 2.0f,
                (cfg.POWER_PERIOD - std::fmod(tg, cfg.POWER_PERIOD)) / cfg.POWER_PERIOD,
                (cfg.BOUNTY_PERIOD - std::fmod(tg, cfg.BOUNTY_PERIOD)) / cfg.BOUNTY_PERIOD
            };
            for (int32_t i = 0; i < 6; ++i) gdst[gi++] = gp ? tm[i] : 0.0f;
            gdst[gi++] = gp ? static_cast<float>(gmv[34]) : 0.0f;
            for (int32_t rk = 0; rk < cfg.NSPOT; ++rk) {
                const int32_t rui = rune_ui[rk];
                const bool ok = rui >= 0;
                const int32_t rs_v = ok ? urows[rui].v[32] : 0;
                const int32_t ty_v = ok ? urows[rui].v[33] : 0;
                const int32_t rsn_v = ok ? urows[rui].v[34] : 0;
                gdst[gi++] = static_cast<float>(ok && (rs_v == 1));
                gdst[gi++] = static_cast<float>(ok && (rs_v == 2));
                gdst[gi++] = ok ? std::min(static_cast<float>(rsn_v) / 600.0f, 1.0f) : 0.0f;
                for (int32_t j = 0; j < 10; ++j) gdst[gi++] = static_cast<float>(ok && (ty_v == j));
            }
        }

        // ---------- 4) Decode M table (modifiers) ----------
        std::vector<uint8_t> mod_cnt(cfg.mod_words > 0 ? 0 : static_cast<size_t>(L) * MAXU, 0);
        std::vector<float> mf_acc(cfg.mod_words > 0 ? static_cast<size_t>(L) * MAXU * 3 : 0, 0.0f);
        for (size_t bi = 0; bi < blks.size(); ++bi) {
            const int32_t e = blks[bi];
            const int32_t nt = tbl_m->cnt[e * 5 + 0];
            const int32_t nrows = tbl_m->cnt[e * 5 + 2];
            const int32_t ne = tbl_m->cnt[e * 5 + 3];
            if (nt <= 0 || nrows <= 0) continue;
            build_block_events(tbl_m->ev, off_m[e].e0, ne, nrows, ev_head, ev_next, ev_recs);
            int32_t lrow = 0, lrun = 0, ld8 = 0;
            const int32_t b_base = blk_base[e];
            const int32_t b_mf = blk_mf[e];
            const int32_t u_nt_blk = tbl_u->cnt[e * 5 + 0];
            for (int32_t lt = 0; lt < nt; ++lt) {
                int32_t gtid = off_m[e].t0 + lt;
                int32_t nruns = tbl_m->tn[gtid];
                int32_t tlen = 0;
                for (int32_t ri = 0; ri < nruns; ++ri) tlen += tbl_m->rl[off_m[e].r0 + lrun + ri];
                int32_t ut = tbl_m->tk[gtid * 2 + 0];
                int32_t mod_id = tbl_m->tk[gtid * 2 + 1];
                int32_t mod_c = std::max(0, std::min(mod_id, cfg.n_keep - 1));
                bool keep_m = (ut >= 0 && ut < u_nt_blk && tab_keep[mod_c] != 0);
                if (keep_m) {
                    const int32_t sub_idx = (cfg.mod_words > 0) ? tab_sub[mod_c] : 0;
                    const int32_t wi = sub_idx >> 5;
                    const uint32_t bmask = (sub_idx > 0 && wi < cfg.mod_words) ? (1u << (sub_idx & 31)) : 0u;
                    const bool is_aura = (cfg.mod_words > 0 && cfg.aura_kind > 0 && tab_kind[mod_c] == cfg.aura_kind);
                    TrackMeta tm{tlen, lrow, lrun, nruns, ld8};
                    tbuf.resize(static_cast<size_t>(tlen) * 2);
                    decode_track_cols(*tbl_m, gtid, tm, off_m[e].d0, m_sel, 2, m_c2s, ev_head, ev_next, ev_recs, tbuf.data());
                    int32_t crop_tr = blk_ut_base[bi] + ut;
                    int32_t rpos = 0;
                    for (int32_t ri = 0; ri < nruns; ++ri) {
                        int32_t rs = tbl_m->rs[off_m[e].r0 + lrun + ri];
                        int32_t rl = tbl_m->rl[off_m[e].r0 + lrun + ri];
                        for (int32_t k = 0; k < rl; ++k, ++rpos) {
                            int32_t st = rs + k;
                            int32_t cs = st + b_base - s0;
                            if (cs >= 1 && cs < T && st >= b_mf) {
                                int32_t ui = tr_step_val[static_cast<size_t>(crop_tr) * T + cs];
                                if (ui >= 0) {
                                    int8_t rk = u_rank[ui];
                                    if (rk >= 0) {
                                        int32_t ot = cs - 1;
                                        int64_t sidx = static_cast<int64_t>(ot) * MAXU + rk;
                                        if (cfg.mod_words > 0) {
                                            if (bmask != 0u) {
                                                out_bits[bits_off + sidx * cfg.mod_words + wi] |= bmask;
                                            }
                                            float mr = static_cast<float>(tbuf[rpos * 2 + 0]);
                                            float ms = static_cast<float>(tbuf[rpos * 2 + 1]);
                                            float rem = is_aura ? 0.0f : ((mr >= 0.0f) ? (std::min(mr, 600.0f) * 0.01f) : 0.0f);
                                            float perm = is_aura ? 0.0f : ((mr < 0.0f) ? 1.0f : 0.0f);
                                            float stk = std::log1pf(std::max(ms, 0.0f)) * 0.25f;
                                            mf_acc[sidx * 3 + 0] += rem;
                                            mf_acc[sidx * 3 + 1] += perm;
                                            mf_acc[sidx * 3 + 2] += stk;
                                        } else {
                                            uint8_t kk = mod_cnt[sidx];
                                            if (kk < KMOD) {
                                                mod_cnt[sidx] = kk + 1;
                                                int64_t midx = mod_off + sidx * KMOD + kk;
                                                out_MI[midx] = static_cast<int16_t>(mod_id);
                                                out_MR[midx] = static_cast<int16_t>(tbuf[rpos * 2 + 0]);
                                                out_MS[midx] = static_cast<int16_t>(tbuf[rpos * 2 + 1]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                int32_t m3 = 0;
                const uint8_t* mr = tbl_m->mode + static_cast<int64_t>(gtid) * tbl_m->C;
                for (int32_t c = 0; c < tbl_m->C; ++c) m3 += (mr[c] == 3);
                lrow += tlen; lrun += nruns; ld8 += m3 * (tlen - 1);
            }
        }
        if (cfg.mod_words > 0) {
            const size_t n_mf = static_cast<size_t>(L) * MAXU * 3;
            for (size_t i = 0; i < n_mf; ++i) {
                out_mf[mf_off + i] = f32_to_bf16(mf_acc[i]);
            }
        }

        // ---------- 5) Decode A table (abilities) ----------
        const float* bits_kv = tab_bits + static_cast<int64_t>(ks_ep) * cfg.n_ab_bits * cfg.n_beh;
        for (int32_t e : blks) {
            const int32_t nt = tbl_a->cnt[e * 5 + 0];
            const int32_t nrows = tbl_a->cnt[e * 5 + 2];
            const int32_t ne = tbl_a->cnt[e * 5 + 3];
            if (nt <= 0 || nrows <= 0) continue;
            build_block_events(tbl_a->ev, off_a[e].e0, ne, nrows, ev_head, ev_next, ev_recs);
            int32_t lrow = 0, lrun = 0, ld8 = 0;
            const int32_t b_base = blk_base[e];
            const int32_t b_mf = blk_mf[e];
            for (int32_t lt = 0; lt < nt; ++lt) {
                int32_t gtid = off_a[e].t0 + lt;
                int32_t nruns = tbl_a->tn[gtid];
                int32_t tlen = 0;
                for (int32_t ri = 0; ri < nruns; ++ri) tlen += tbl_a->rl[off_a[e].r0 + lrun + ri];
                TrackMeta tm{tlen, lrow, lrun, nruns, ld8};
                tbuf.resize(static_cast<size_t>(tlen) * 11);
                decode_track_cols(*tbl_a, gtid, tm, off_a[e].d0, a_sel, 11, a_c2s, ev_head, ev_next, ev_recs, tbuf.data());
                int32_t who = tbl_a->tk[gtid * 2 + 0];
                int32_t sl  = tbl_a->tk[gtid * 2 + 1];
                int32_t aslot = who * cfg.NSLOT + sl;
                const bool th = (who == 1);
                int32_t rpos = 0;
                for (int32_t ri = 0; ri < nruns; ++ri) {
                    int32_t rs = tbl_a->rs[off_a[e].r0 + lrun + ri];
                    int32_t rl = tbl_a->rl[off_a[e].r0 + lrun + ri];
                    for (int32_t k = 0; k < rl; ++k, ++rpos) {
                        int32_t st = rs + k;
                        int32_t cs = st + b_base - s0;
                        if (cs >= 1 && cs < T && st >= b_mf && aslot >= 0 && aslot < NA) {
                            const int32_t* av = &tbuf[static_cast<size_t>(rpos) * 11];
                            int32_t aid = std::max(0, std::min(av[0], cfg.n_ab_bits - 1));
                            float lvl = static_cast<float>(av[1]);
                            float cd  = static_cast<float>(av[3]);
                            float af[19] = {
                                1.0f, static_cast<float>(who),
                                static_cast<float>(sl == 0), static_cast<float>(sl == 1),
                                static_cast<float>(sl == 2), static_cast<float>(sl == 3),
                                static_cast<float>(sl == 4), static_cast<float>(sl == 5),
                                th ? 0.0f : lvl / 4.0f,
                                th ? 0.0f : static_cast<float>(lvl > 0.0f),
                                static_cast<float>(av[2]),
                                static_cast<float>(cd >= 0.0f),
                                std::max(cd, 0.0f) / 100.0f,
                                th ? 0.0f : static_cast<float>(av[4]) / 200.0f,
                                th ? 0.0f : static_cast<float>(av[5]),
                                th ? 0.0f : static_cast<float>(av[6]) / 5.0f,
                                static_cast<float>(av[7]),
                                static_cast<float>(av[8]),
                                static_cast<float>(av[9])
                            };
                            int32_t ot = cs - 1;
                            int64_t aidx = static_cast<int64_t>(ot) * NA + aslot;
                            uint16_t* adst = out_A + a_off + aidx * FA;
                            for (int32_t f = 0; f < 19; ++f) adst[f] = f32_to_bf16(af[f]);
                            const float* bsrc = bits_kv + static_cast<int64_t>(aid) * cfg.n_beh;
                            for (int32_t f = 0; f < cfg.n_beh; ++f) adst[19 + f] = f32_to_bf16(bsrc[f]);
                            out_AI[ai_off + aidx] = aid;
                            out_AM[ai_off + aidx] = 1;
                        }
                    }
                }
                int32_t m3 = 0;
                const uint8_t* mr = tbl_a->mode + static_cast<int64_t>(gtid) * tbl_a->C;
                for (int32_t c = 0; c < tbl_a->C; ++c) m3 += (mr[c] == 3);
                lrow += tlen; lrun += nruns; ld8 += m3 * (tlen - 1);
            }
        }
    }
}

extern "C" int32_t gather_runs_f(
    const uint64_t* part_ptrs,   // [n_parts] raw data pointers (0 for non-contiguous / unmounted placeholder)
    const int64_t*  part_offs,   // [n_parts] logical axis-0 start row of each chunk
    const int64_t*  part_ends,   // [n_parts] logical axis-0 end row of each chunk
    int32_t         n_parts,
    int64_t         row_bytes,   // bytes per axis-0 row
    uint8_t*        dst,         // C-contiguous destination buffer [cap_rows, ...]
    const int64_t*  lo,          // [n_runs] source logical start row
    const int64_t*  d0,          // [n_runs] destination start row
    const int64_t*  n_rows,      // [n_runs] number of rows in each run
    int32_t         n_runs,
    int64_t         tot_rows,    // total copied rows
    int64_t         cap_rows     // total allocated destination rows
) {
    if (n_parts == 1) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(part_ptrs[0]));
        if (src == nullptr && n_runs > 0) return -1;
        for (int32_t r = 0; r < n_runs; ++r) {
            const int64_t k = n_rows[r];
            if (k <= 0) continue;
            std::memcpy(dst + d0[r] * row_bytes, src + lo[r] * row_bytes, static_cast<size_t>(k * row_bytes));
        }
    } else if (n_parts > 1) {
        for (int32_t r = 0; r < n_runs; ++r) {
            int64_t rem = n_rows[r];
            int64_t cur_lo = lo[r];
            int64_t cur_d = d0[r];
            if (rem <= 0) continue;
            const int64_t* it = std::upper_bound(part_ends, part_ends + n_parts, cur_lo);
            int32_t idx = static_cast<int32_t>(it - part_ends);
            while (rem > 0 && idx < n_parts) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(part_ptrs[idx]));
                if (src == nullptr) return -1;
                const int64_t local = cur_lo - part_offs[idx];
                const int64_t avail = part_ends[idx] - cur_lo;
                const int64_t take = std::min(rem, avail);
                std::memcpy(dst + cur_d * row_bytes, src + local * row_bytes, static_cast<size_t>(take * row_bytes));
                cur_lo += take;
                cur_d += take;
                rem -= take;
                ++idx;
            }
        }
    }
    if (cap_rows > tot_rows) {
        std::memset(dst + tot_rows * row_bytes, 0, static_cast<size_t>((cap_rows - tot_rows) * row_bytes));
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ item crops
// float -> IEEE half, round to nearest even (F. Giesen, float_to_half_fast3_rtne): numpy's astype(float16) rounding.
static inline uint16_t f32_to_f16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = u & 0x80000000u;
    u ^= sign;
    uint16_t o;
    if (u >= (uint32_t(127 + 16) << 23)) {
        o = (u > (255u << 23)) ? 0x7e00 : 0x7c00;
    } else if (u < (113u << 23)) {
        const uint32_t magic_u = uint32_t((127 - 15) + (23 - 10) + 1) << 23;
        float f, magic;
        std::memcpy(&f, &u, 4);
        std::memcpy(&magic, &magic_u, 4);
        f += magic;
        uint32_t r;
        std::memcpy(&r, &f, 4);
        o = uint16_t(r - magic_u);
    } else {
        const uint32_t mant_odd = (u >> 13) & 1;
        u += (uint32_t(15 - 127) << 23) + 0xfff;
        u += mant_odd;
        o = uint16_t(u >> 13);
    }
    return uint16_t(o | (sign >> 16));
}

extern "C" void f32_to_f16_f(const float* src, uint16_t* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_f16(src[i]);
}

// features.Items.static_crop for a batch of crops, row for row (later rows overwrite earlier ones as in Python).
// Rows are per-episode CSR int32 [N, cols]: spans/eff/mm (a, s0, s1, item, charges, cd10), lab (step, slot, item).
// Every float is computed as the Python path does (float64 then float32 where it stores float32) and rounded to half
// once, as numpy's float16 assignment does.
static inline int32_t wrap_slot(int32_t a, int32_t S) { return a < 0 ? a + S : a; }

extern "C" void items_crops_f(
    const int32_t* sp, const int64_t* sp_st, const int32_t* ef, const int64_t* ef_st,
    const int32_t* mm, const int64_t* mm_st, const int32_t* lb, const int64_t* lb_st, int64_t n_ep,
    const int64_t* gi, const int64_t* cs, int32_t n, int32_t L, int32_t Tg, int32_t S, int32_t ND, int32_t MAIN,
    int16_t* I, uint16_t* D, int8_t* YL, uint16_t* MM
) {
    const int64_t LS = int64_t(L) * S, LSD = LS * ND;
    const uint16_t ONE = 0x3c00;
    for (int32_t k = 0; k < n; ++k) {
        int16_t* Ik = I + k * LS;
        uint16_t* Dk = D + k * LSD;
        int8_t* Yk = YL + int64_t(k) * L;
        uint16_t* Mk = MM + int64_t(k) * L;
        std::memset(Ik, 0, sizeof(int16_t) * LS);
        std::memset(Dk, 0, sizeof(uint16_t) * LSD);
        std::memset(Yk, -1, L);
        std::memset(Mk, 0, sizeof(uint16_t) * L);
        const int64_t e = gi[k], c0 = cs[k];
        const int64_t ce = std::min<int64_t>(c0 + L, Tg);
        const int64_t vl = std::max<int64_t>(0, ce - c0);
        if (vl == 0) continue;
        for (int64_t l = 0; l < vl; ++l)
            for (int32_t a = MAIN; a < S; ++a) Dk[(l * S + a) * ND + 4] = ONE;
        if (e < 0 || e >= n_ep) continue;
        for (int64_t r = mm_st[e]; r < mm_st[e + 1]; ++r) {
            const int32_t* q = mm + r * 6;
            const uint16_t h = f32_to_f16(float(q[4]));
            for (int64_t t = std::max<int64_t>(q[1], c0); t < std::min<int64_t>(q[2], ce); ++t) Mk[t - c0] = h;
        }
        for (int64_t r = sp_st[e]; r < sp_st[e + 1]; ++r) {
            const int32_t* q = sp + r * 6;
            const int32_t a = wrap_slot(q[0], S);
            if (a < 0 || a >= S) continue;
            const uint16_t d0 = f32_to_f16(float(double(std::min<int32_t>(q[4], 20)) / 5.0));
            for (int64_t t = std::max<int64_t>(q[1], c0); t < std::min<int64_t>(q[2], ce); ++t) {
                const int64_t l = t - c0;
                Ik[l * S + a] = int16_t(q[3]);
                uint16_t* d = Dk + (l * S + a) * ND;
                d[0] = d0;
                const float cds = float(std::max(0.0, double(q[5]) / 10.0 - double(t - q[1]) * 0.1));
                d[1] = f32_to_f16(cds / 30.0f);   // the last span written wins, as cds / 30 after the loop does
            }
        }
        for (int64_t r = ef_st[e]; r < ef_st[e + 1]; ++r) {
            const int32_t* q = ef + r * 6;
            for (int64_t t = std::max<int64_t>(q[1], c0); t < std::min<int64_t>(q[2], ce); ++t) {
                const int64_t l = t - c0;
                for (int32_t a = 0; a < S; ++a)
                    if (int32_t(Ik[l * S + a]) == q[0]) Dk[(l * S + a) * ND + 3] = ONE;
            }
        }
        for (int64_t r = lb_st[e]; r < lb_st[e + 1]; ++r) {
            const int32_t* q = lb + r * 3;
            const int32_t sl = wrap_slot(q[1], S);
            if (q[0] < c0 || q[0] >= ce || sl < 0 || sl >= S) continue;
            if (int32_t(Ik[(q[0] - c0) * S + sl]) == q[2]) Yk[q[0] - c0] = int8_t(q[1]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------- zstd frames
// n independent zstd frames src[i] (srcsz[i] bytes) -> dst[i] (exactly dstsz[i] bytes), OpenMP, one DCtx a thread;
// frame i with dictionary ddict[i] (a ZSTD_DDict from zstd_ddict_f; 0, or ddict null: none).
// libzstd is loaded at run time (the system's libzstd.so.1; no headers or link flags at build time).
#include <dlfcn.h>
#include <mutex>

namespace {
using zcreate_t = void* (*)();
using zfree_t = size_t (*)(void*);
using zdec_t = size_t (*)(void*, void*, size_t, const void*, size_t);
using ziserr_t = unsigned (*)(size_t);
using zddc_t = void* (*)(const void*, size_t);
using zddf_t = size_t (*)(void*);
using zdecdd_t = size_t (*)(void*, void*, size_t, const void*, size_t, const void*);
zcreate_t z_create = nullptr;
zfree_t z_free = nullptr;
zdec_t z_dec = nullptr;
ziserr_t z_iserr = nullptr;
zddc_t z_ddc = nullptr;
zddc_t z_ddc_ref = nullptr;
zddf_t z_ddf = nullptr;
zdecdd_t z_decdd = nullptr;
std::once_flag z_once;

void z_load() {
    const char* names[] = {"libzstd.so.1", "libzstd.so", "libzstd.dylib"};
    for (const char* nm : names) {
        void* h = dlopen(nm, RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        z_create = reinterpret_cast<zcreate_t>(dlsym(h, "ZSTD_createDCtx"));
        z_free = reinterpret_cast<zfree_t>(dlsym(h, "ZSTD_freeDCtx"));
        z_dec = reinterpret_cast<zdec_t>(dlsym(h, "ZSTD_decompressDCtx"));
        z_iserr = reinterpret_cast<ziserr_t>(dlsym(h, "ZSTD_isError"));
        z_ddc = reinterpret_cast<zddc_t>(dlsym(h, "ZSTD_createDDict"));
        z_ddc_ref = reinterpret_cast<zddc_t>(dlsym(h, "ZSTD_createDDict_byReference"));
        z_ddf = reinterpret_cast<zddf_t>(dlsym(h, "ZSTD_freeDDict"));
        z_decdd = reinterpret_cast<zdecdd_t>(dlsym(h, "ZSTD_decompress_usingDDict"));
        if (z_create && z_free && z_dec && z_iserr && z_ddc && z_ddf && z_decdd) return;
        z_create = nullptr;
    }
}
}  // namespace

extern "C" int zstd_available_f() {
    std::call_once(z_once, z_load);
    return z_create != nullptr;
}

// A digested dictionary, or null. by_ref: refer to the bytes (they must outlive it; else copied).
extern "C" void* zstd_ddict_f(const void* buf, int64_t n, int by_ref) {
    if (!zstd_available_f()) return nullptr;
    return (by_ref && z_ddc_ref ? z_ddc_ref : z_ddc)(buf, size_t(n));
}

extern "C" void zstd_ddict_free_f(void* d) {
    if (d && zstd_available_f()) z_ddf(d);
}

// Returns 0, or 1 + the index of a frame that failed (or decompressed to another size).
extern "C" int64_t zstd_frames_f(const uint64_t* src, const int64_t* srcsz, const uint64_t* dst, const int64_t* dstsz,
                                 const uint64_t* ddict, int64_t n, int threads) {
    if (!zstd_available_f()) return -1;
    int64_t bad = 0;
#pragma omp parallel num_threads(threads > 0 ? threads : 1)
    {
        void* ctx = z_create();
#pragma omp for schedule(dynamic, 32)
        for (int64_t i = 0; i < n; ++i) {
            if (dstsz[i] <= 0) continue;
            const void* dd = ddict ? reinterpret_cast<const void*>(ddict[i]) : nullptr;
            void* d = reinterpret_cast<void*>(dst[i]);
            const void* s = reinterpret_cast<const void*>(src[i]);
            size_t r = dd ? z_decdd(ctx, d, size_t(dstsz[i]), s, size_t(srcsz[i]), dd)
                          : z_dec(ctx, d, size_t(dstsz[i]), s, size_t(srcsz[i]));
            if (z_iserr(r) || int64_t(r) != dstsz[i]) {
#pragma omp critical
                if (!bad) bad = i + 1;
            }
        }
        z_free(ctx);
    }
    return bad;
}
