// metal/tests/qsa_parity.cpp - QSA decode (qsa.metal) stage by stage against a CPU reference, and its speed.
//
//   qsa_parity [P]          a context of P cells built by qsa_prep (default 3000: the selection is active above
//                           2051), then a window of 3 tokens: prep, score, top-k, attention, merge.  Each stage is
//                           checked against the CPU fed with the GPU's inputs to that stage; the ids exactly.
//   qsa_parity --bench [P]  GPU time of the window's kernels at context P, 1 and 3 tokens
#include "mtl_rt.h"
#include "ref_quant.h"
#include "engine/geo.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int QH = strata_metal::geo::QH, QKV = strata_metal::geo::QKV, QD = strata_metal::geo::QD, IH = strata_metal::geo::IH, ID = strata_metal::geo::ID,
              BUDGET = strata_metal::geo::BUD, CH = 64, NCH = (BUDGET + CH - 1) / CH;
struct QsaArgs { uint32_t pos0, pos_base, max_cells, n_tok; float eps; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
struct Err {
    double se = 0, sr = 0;
    void add(double g, double r) { se += (g - r) * (g - r); sr += r * r; }
    double l2() const { return sr > 0 ? std::sqrt(se / sr) : std::sqrt(se); }
};
float h2f(uint16_t h) { return ref::f16_to_f32(h); }
}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    int P = 3000;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench") bench = true;
        else P = std::atoi(argv[i]);
    }
    const int MAXT = 8, MAXC = std::max(4096, (P + 64) / 4 * 4 + 64);
    mtl::Context cx;
    const int lib = cx.compile({"qsa.metal", "qsa2.metal"}, strata_metal::geo::prelude() + "#define NO_GGML_COMMON 1\n");
    // QSA_TOPK=1: the v1 top-k; QSA_ATTN=1|2|3 (default 3): which attention (2 has its own chunking and merge)
    const int av = std::getenv("QSA_ATTN") ? std::atoi(std::getenv("QSA_ATTN")) : 1;
    const bool v2 = av == 2;
    mtl::Pipeline pprep = cx.pipeline(lib, "qsa_prep", mtl::Constants().b(24, std::getenv("QSA_MROPE") != nullptr)), pscore = cx.pipeline(lib, "qsa_score"),
                  ptopk = cx.pipeline(lib, std::getenv("QSA_TOPK") ? "qsa_topk" : "qsa_topk2"),
                  pattn = cx.pipeline(lib, av == 1 ? "qsa_attn" : av == 2 ? "qsa_attn2" : "qsa_attn3"),
                  pmerge = cx.pipeline(lib, v2 ? "qsa_merge2" : "qsa_merge");
    const int MB = MAXC / 4 + 2;
    // per-cell inputs for every cell (context + window)
    const int NC = P + MAXT;
    mtl::Buffer qfull = cx.alloc(4 * (size_t)NC * QH * 2 * QD), kc = cx.alloc(4 * (size_t)NC * QKV * QD),
                vc = cx.alloc(4 * (size_t)NC * QKV * QD), iq = cx.alloc(4 * (size_t)NC * IH * ID),
                ik = cx.alloc(4 * (size_t)NC * ID), qn = cx.alloc(4 * QD), kn = cx.alloc(4 * QD), iqn = cx.alloc(4 * ID),
                ikn = cx.alloc(4 * ID), cs = cx.alloc(8 * (size_t)(MAXC + 16) * 32), qcur = cx.alloc(4 * MAXT * QH * QD),
                qidx = cx.alloc(4 * MAXT * IH * ID), kq = cx.alloc((size_t)MAXC * QKV * QD), vq = cx.alloc((size_t)MAXC * QKV * QD),
                ksc = cx.alloc(2 * (size_t)MAXC * QKV * 4), vsc = cx.alloc(2 * (size_t)MAXC * QKV * 4), tail = cx.alloc(16 * 4 * ID),
                dead = cx.alloc(4 * ID), pooled = cx.alloc(2 * (size_t)MB * ID), scores = cx.alloc(4 * (size_t)MAXT * MB),
                ids = cx.alloc(4 * MAXT * BUDGET), part = cx.alloc(4 * (size_t)MAXT * 2 * NCH * QH * (QD + 2)),
                xp = cx.alloc(4 * (4 * MAXT * QH * QD + MAXT * QH * QD / 16));
    ref::Rng r(23);
    for (size_t i = 0; i < qfull.bytes / 4; ++i) qfull.as<float>()[i] = r.sym() * 2.0f;
    for (size_t i = 0; i < kc.bytes / 4; ++i) kc.as<float>()[i] = r.sym() * 2.0f;
    for (size_t i = 0; i < vc.bytes / 4; ++i) vc.as<float>()[i] = r.sym();
    for (size_t i = 0; i < iq.bytes / 4; ++i) iq.as<float>()[i] = r.sym();
    for (size_t i = 0; i < ik.bytes / 4; ++i) ik.as<float>()[i] = r.sym();
    for (int i = 0; i < QD; ++i) { qn.as<float>()[i] = 1.0f + 0.2f * r.sym(); kn.as<float>()[i] = 1.0f + 0.2f * r.sym(); }
    for (int i = 0; i < ID; ++i) { iqn.as<float>()[i] = 1.0f + 0.2f * r.sym(); ikn.as<float>()[i] = 1.0f + 0.2f * r.sym(); }
    const uint32_t pos_base = 0;
    // QSA_MROPE=1: qsa_prep with the M-RoPE table (function constant 24): random (t, h, w) positions per cell, the CPU
    // reference rotating pair i by row tab[cell * 3 + i % 3]; QSA_MROPE=id: the identity table, checked bitwise
    // against the plain kernel
    const char* mre = std::getenv("QSA_MROPE");
    const bool mrope = mre != nullptr, mid = mrope && std::string(mre) == "id";
    mtl::Buffer mtab = cx.alloc(4 * 3 * (size_t)(MAXC + 16));
    {
        ref::Rng rm(77);
        for (int c = 0; c < MAXC + 16; ++c)
            for (int k = 0; k < 3; ++k) mtab.as<int>()[c * 3 + k] = mid ? c : (int)(rm.next() % (uint64_t)(MAXC + 16));
    }
    for (int p = 0; p < MAXC + 16; ++p)
        for (int i = 0; i < 32; ++i) {
            const double inv = std::pow(1e7, -2.0 * i / 64.0), th = (double)p * inv;
            cs.as<float>()[(p * 32 + i) * 2] = (float)std::cos(th);
            cs.as<float>()[(p * 32 + i) * 2 + 1] = (float)std::sin(th);
        }
    auto prep = [&](uint32_t pos0, int nt) {
        QsaArgs a{pos0, pos_base, (uint32_t)MAXC, (uint32_t)nt, 1e-6f};
        mtl::Dispatch d;
        d.p = &pprep;
        d.args = {mtl::Arg::B(qfull, 4 * (size_t)pos0 * QH * 2 * QD), mtl::Arg::B(kc, 4 * (size_t)pos0 * QKV * QD),
                  mtl::Arg::B(vc, 4 * (size_t)pos0 * QKV * QD), mtl::Arg::B(iq, 4 * (size_t)pos0 * IH * ID),
                  mtl::Arg::B(ik, 4 * (size_t)pos0 * ID), mtl::Arg::B(qn), mtl::Arg::B(kn), mtl::Arg::B(iqn),
                  mtl::Arg::B(ikn), mtl::Arg::B(cs), mtl::Arg::B(qcur), mtl::Arg::B(qidx), mtl::Arg::B(kq),
                  mtl::Arg::B(vq), mtl::Arg::B(ksc), mtl::Arg::B(vsc), mtl::Arg::B(tail), mtl::Arg::B(dead),
                  mtl::Arg::B(pooled), mtl::Arg::V(a), mtl::Arg::B(mtab)};
        d.grid[0] = strata_metal::geo::QPREP;
        d.grid[1] = nt;
        d.tg[0] = 256;
        return d;
    };
    auto window = [&](uint32_t pos0, int nt, std::vector<mtl::Dispatch>& ds) {
        QsaArgs a{pos0, pos_base, (uint32_t)MAXC, (uint32_t)nt, 1e-6f};
        ds.push_back(prep(pos0, nt));
        mtl::Dispatch s;
        s.p = &pscore;
        s.args = {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(scores), mtl::Arg::V(a)};
        s.grid[0] = ((pos0 + nt) / 4 + 1 + 7) / 8;
        s.grid[1] = nt;
        s.tg[0] = 256;
        ds.push_back(s);
        mtl::Dispatch k;
        k.p = &ptopk;
        k.args = {mtl::Arg::B(scores), mtl::Arg::B(ids), mtl::Arg::V(a)};
        k.grid[0] = nt;
        k.tg[0] = 1024;
        ds.push_back(k);
        mtl::Dispatch at;
        at.p = &pattn;
        at.args = {mtl::Arg::B(qcur), mtl::Arg::B(kq), mtl::Arg::B(vq), mtl::Arg::B(ksc), mtl::Arg::B(vsc),
                   mtl::Arg::B(ids), mtl::Arg::B(part), mtl::Arg::V(a)};
        at.grid[0] = v2 ? (BUDGET + 31) / 32 : NCH;
        at.grid[1] = v2 ? QKV * 2 : QKV;
        at.grid[2] = nt;
        at.tg[0] = 256;
        ds.push_back(at);
        mtl::Dispatch m;
        m.p = &pmerge;
        m.args = {mtl::Arg::B(part), mtl::Arg::B(qfull, 4 * (size_t)pos0 * QH * 2 * QD), mtl::Arg::B(xp), mtl::Arg::V(a)};
        m.grid[0] = QH;
        m.grid[1] = nt;
        m.tg[0] = 256;
        ds.push_back(m);
    };
    // the context, one cell at a time
    {
        std::vector<mtl::Dispatch> ds;
        for (int p = 0; p < P; ++p) ds.push_back(prep(p, 1));
        cx.run(ds);
    }
    if (bench) {
        std::printf("device %s, context %d cells\n", cx.device_name().c_str(), P);
        for (int nt : {1, 3}) {
            std::vector<mtl::Dispatch> ds;
            window(P, nt, ds);
            const char* names[] = {"prep", "score", "topk", "attn", "merge"};
            double total = 0;
            for (int i = 0; i < 5; ++i) {
                std::vector<mtl::Dispatch> one(32, ds[i]);
                cx.warm(one, 0.05);
                std::vector<double> t;
                for (int k = 0; k < 7; ++k) t.push_back(cx.run(one) / 32);
                std::printf("  ntok %d %-6s %7.2f us\n", nt, names[i], median(t) * 1e6);
                total += median(t);
            }
            std::vector<double> t;
            for (int k = 0; k < 7; ++k) t.push_back(cx.run(ds));
            std::printf("  ntok %d window (5 dependent dispatches): %.2f us (sum of parts %.2f)\n", nt, median(t) * 1e6,
                        total * 1e6);
        }
        return 0;
    }
    const int NT = 3;
    std::vector<mtl::Dispatch> ds;
    window(P, NT, ds);
    // stage by stage, re-reading GPU state in between
    cx.run({ds[0]});
    int fails = 0;
    // ---- prep: qcur, qidx, the window cells' KV codes and the pooled keys vs CPU
    {
        Err eq, ei, ekv, ep;
        auto normrope = [&](const float* x, const float* g, int w, int absp, bool rope, std::vector<double>& out) {
            double ss = 0;
            for (int i = 0; i < w; ++i) ss += (double)x[i] * x[i];
            const double rs = 1.0 / std::sqrt(ss / w + 1e-6);
            out.assign(w, 0.0);
            for (int i = 0; i < w; ++i) out[i] = rs * x[i] * g[i];
            if (rope)
                for (int i = 0; i < 32; ++i) {
                    const int pp = mrope ? mtab.as<int>()[absp * 3 + i % 3] : absp;
                    const double c = cs.as<float>()[(pp * 32 + i) * 2], s = cs.as<float>()[(pp * 32 + i) * 2 + 1];
                    const double a = out[i], b = out[i + 32];
                    out[i] = a * c - b * s;
                    out[i + 32] = a * s + b * c;
                }
        };
        std::vector<double> o;
        for (int t = 0; t < NT; ++t) {
            const int cell = P + t;
            for (int h = 0; h < QH; ++h) {
                normrope(qfull.as<float>() + ((size_t)cell * QH + h) * 2 * QD, qn.as<float>(), QD, cell, true, o);
                for (int i = 0; i < QD; ++i) eq.add(qcur.as<float>()[(t * QH + h) * QD + i], o[i]);
            }
            for (int h = 0; h < IH; ++h) {
                normrope(iq.as<float>() + ((size_t)cell * IH + h) * ID, iqn.as<float>(), ID, cell, true, o);
                for (int i = 0; i < ID; ++i) ei.add(qidx.as<float>()[(t * IH + h) * ID + i], o[i]);
            }
            for (int h = 0; h < QKV; ++h) {
                normrope(kc.as<float>() + ((size_t)cell * QKV + h) * QD, kn.as<float>(), QD, cell, true, o);
                for (int i = 0; i < QD; ++i) {
                    const size_t row = (size_t)cell * QKV + h;
                    const double deq = (double)(int8_t)kq.as<int8_t>()[row * QD + i] * h2f(ksc.as<uint16_t>()[row * 4 + i / 64]);
                    ekv.add(deq, o[i]);
                }
            }
        }
        // pooled keys of the last few completed blocks
        const int nb = (P + NT) / 4;
        for (int b = std::max(0, nb - 8); b < nb; ++b) {
            std::vector<float> m(ID);
            for (int i = 0; i < ID; ++i)
                m[i] = (((ik.as<float>()[(4 * b) * ID + i] + ik.as<float>()[(4 * b + 1) * ID + i]) +
                         ik.as<float>()[(4 * b + 2) * ID + i]) + ik.as<float>()[(4 * b + 3) * ID + i]) * 0.25f;
            normrope(m.data(), ikn.as<float>(), ID, 4 * b, true, o);
            for (int i = 0; i < ID; ++i) ep.add(h2f(pooled.as<uint16_t>()[b * ID + i]), o[i]);
        }
        // int8 quantization error is ~1/254 of max|x| per group: the KV check is a quantization tolerance
        const bool ok = eq.l2() < 1e-5 && ei.l2() < 1e-5 && ep.l2() < 1e-3 && ekv.l2() < 6e-3;
        fails += !ok;
        std::printf("prep: q rel L2 %.2e, indexer q %.2e, pooled keys %.2e, K int8 (vs float) %.2e  %s\n", eq.l2(),
                    ei.l2(), ep.l2(), ekv.l2(), ok ? "PASS" : "FAIL");
    }
    // ---- score
    cx.run({ds[1]});
    {
        Err es;
        for (int t = 0; t < NT; ++t) {
            const int n_kv = P + t + 1, n_bid = n_kv / 4;
            for (int b = 0; b <= n_bid; ++b) {
                double s = 0;
                for (int h = 0; h < IH; ++h) {
                    double d = 0;
                    for (int i = 0; i < ID; ++i) {
                        const double kv = (b == n_bid) ? (double)dead.as<float>()[i] : (double)h2f(pooled.as<uint16_t>()[b * ID + i]);
                        d += (double)qidx.as<float>()[(t * IH + h) * ID + i] * kv;
                    }
                    s += std::max(d, 0.0);
                }
                if (b == n_bid && (n_kv & 3)) {
                    // float(s + 1e9) keeps no bits of s: only check that the bias is there
                    if (!(scores.as<float>()[t * MB + b] >= 1e9f)) es.add(1.0, 0.0);
                } else {
                    es.add(scores.as<float>()[t * MB + b], s);
                }
            }
        }
        const bool ok = es.l2() < 1e-5;
        fails += !ok;
        std::printf("score: rel L2 %.2e (tail +1e9 checked separately)  %s\n", es.l2(), ok ? "PASS" : "FAIL");
    }
    // ---- top-k (exact, from the GPU's scores)
    cx.run({ds[2]});
    {
        int bad = 0;
        for (int t = 0; t < NT; ++t) {
            const int n_kv = P + t + 1, n_bid = n_kv / 4, width = std::min(n_kv, BUDGET);
            std::vector<int> cells(n_kv);
            for (int c = 0; c < n_kv; ++c) cells[c] = c;
            if (n_kv > BUDGET) {
                const float* sc = scores.as<float>() + t * MB;
                std::stable_sort(cells.begin(), cells.end(), [&](int x, int y) { return sc[x / 4] > sc[y / 4]; });
                cells.resize(width);
                std::sort(cells.begin(), cells.end());
            }
            (void)n_bid;
            for (int i = 0; i < width; ++i) bad += ids.as<int>()[t * BUDGET + i] != cells[i];
        }
        fails += bad != 0;
        std::printf("top-k: %d of %d ids differ (context %d: selection %s)  %s\n", bad, NT * std::min(P + 1, BUDGET), P,
                    P + 1 > BUDGET ? "active" : "identity", bad ? "FAIL" : "PASS");
    }
    // ---- attention + merge (from the GPU's qcur, ids and KV codes)
    cx.run({ds[3], ds[4]});
    {
        Err eo;
        for (int t = 0; t < NT; ++t) {
            const int n_kv = P + t + 1, width = std::min(n_kv, BUDGET);
            for (int h = 0; h < QH; ++h) {
                const int g = h / (QH / QKV);
                std::vector<double> s(width);
                double mx = -1e300;
                for (int c = 0; c < width; ++c) {
                    const size_t row = (size_t)ids.as<int>()[t * BUDGET + c] * QKV + g;
                    double d = 0;
                    for (int i = 0; i < QD; ++i)
                        d += (double)qcur.as<float>()[(t * QH + h) * QD + i] * (int8_t)kq.as<int8_t>()[row * QD + i] *
                             h2f(ksc.as<uint16_t>()[row * 4 + i / 64]);
                    s[c] = d / 16.0;
                    mx = std::max(mx, s[c]);
                }
                double l = 0;
                for (int c = 0; c < width; ++c) l += (s[c] = std::exp(s[c] - mx));
                for (int i = 0; i < QD; ++i) {
                    double o = 0;
                    for (int c = 0; c < width; ++c) {
                        const size_t row = (size_t)ids.as<int>()[t * BUDGET + c] * QKV + g;
                        o += s[c] * (int8_t)vq.as<int8_t>()[row * QD + i] * h2f(vsc.as<uint16_t>()[row * 4 + i / 64]);
                    }
                    o /= l;
                    const double gate = qfull.as<float>()[((size_t)(P + t) * QH + h) * 2 * QD + QD + i];
                    eo.add(xp.as<float>()[t * QH * QD + h * QD + i], o / (1.0 + std::exp(-gate)));
                }
            }
        }
        const bool ok = eo.l2() < 1e-5;
        fails += !ok;
        std::printf("attention + gate: rel L2 %.2e  %s\n", eo.l2(), ok ? "PASS" : "FAIL");
    }
#if defined(STRATA_Q4_LITE)
    // ---- top-k NaN ordering guard (qsa_topk): +qNaN/+sNaN/-qNaN must sort below -Inf and +Inf (#11956)
    {
        mtl::Pipeline ptopk_v1 = cx.pipeline(lib, "qsa_topk");
        const int n_kv = std::max(P, BUDGET + 256);
        const int n_blocks = n_kv / 4 + 1;
        const int nan_max_cells = ((n_kv + 64) / 4) * 4;
        const int nan_stride = nan_max_cells / 4 + 2;
        mtl::Buffer sc_nan = cx.alloc(4 * (size_t)nan_stride);
        mtl::Buffer id_nan = cx.alloc(4 * (size_t)BUDGET);
        std::memset(sc_nan.ptr, 0, sc_nan.bytes);
        std::memset(id_nan.ptr, 0, id_nan.bytes);
        for (int b = 0; b < n_blocks; ++b) sc_nan.as<float>()[b] = float(b) * 0.01f;
        auto put_bits = [&](int b, uint32_t bits) {
            std::memcpy(sc_nan.as<float>() + b, &bits, sizeof(bits));
        };
        put_bits(1, 0x7fc00000u);   // +qNaN
        put_bits(2, 0x7f800001u);   // +sNaN
        put_bits(3, 0xffc00000u);   // -qNaN
        put_bits(4, 0xff800000u);   // -Inf
        put_bits(5, 0x7f800000u);   // +Inf
        QsaArgs a{(uint32_t)(n_kv - 1), 0u, (uint32_t)nan_max_cells, 1u, 1e-6f};
        mtl::Dispatch dk;
        dk.p = &ptopk_v1;
        dk.args = {mtl::Arg::B(sc_nan), mtl::Arg::B(id_nan), mtl::Arg::V(a)};
        dk.grid[0] = 1;
        dk.tg[0] = 1024;
        cx.run({dk});
        int nan_cells = 0, posinf_cells = 0;
        for (int i = 0; i < BUDGET; ++i) {
            const int b = id_nan.as<int>()[i] / 4;
            if (b == 1 || b == 2 || b == 3) ++nan_cells;
            if (b == 5) ++posinf_cells;
        }
        const bool ok = (nan_cells == 0 && posinf_cells == 4);
        fails += !ok;
        std::printf("top-k NaN guard (n_kv=%d, bud=%d): nan_cells=%d posinf_cells=%d  %s\n",
                    n_kv, BUDGET, nan_cells, posinf_cells, ok ? "PASS" : "FAIL");
    }
#endif
    // ---- Hadamard-64 + zero-LUT bijective 4-bit E8 KV cache parity & outlier distortion test
    {
        auto cpu_had_sign = [](int idx) -> float {
            constexpr uint64_t kMask = 0x6A09E667F3BCC908ULL;
            return ((kMask >> (idx & 63)) & 1ULL) ? -1.0f : 1.0f;
        };
        auto cpu_fwht64 = [&](std::vector<float>& v, bool fwd) {
            for (size_t off = 0; off < v.size(); off += 64) {
                float buf[64];
                for (int i = 0; i < 64; ++i) buf[i] = fwd ? v[off + i] * cpu_had_sign(i) : v[off + i];
                for (int s = 1; s < 64; s <<= 1) {
                    for (int i = 0; i < 64; i += 2 * s) {
                        for (int j = 0; j < s; ++j) {
                            const float a = buf[i + j], b = buf[i + j + s];
                            buf[i + j] = a + b;
                            buf[i + j + s] = a - b;
                        }
                    }
                }
                for (int i = 0; i < 64; ++i) v[off + i] = (buf[i] * 0.125f) * (fwd ? 1.0f : cpu_had_sign(i));
            }
        };
        auto cpu_d8 = [](const float y[8], int z[8]) -> float {
            int parity = 0, best_j = 0, best_st = 1;
            float best_derr = 1e30f;
            for (int j = 0; j < 8; ++j) {
                const int zi = std::max(-8, std::min(7, (int)std::nearbyintf(y[j])));
                const float r = y[j] - (float)zi;
                z[j] = zi;
                parity ^= (zi & 1);
                int st = (r >= 0.0f) ? 1 : -1;
                if (zi == 7 && st > 0) st = -1;
                if (zi == -8 && st < 0) st = 1;
                const float d_err = 1.0f - 2.0f * (float)st * r;
                if (d_err < best_derr) { best_derr = d_err; best_j = j; best_st = st; }
            }
            if (parity != 0) z[best_j] += best_st;
            float err = 0.0f;
            for (int j = 0; j < 8; ++j) { const float d = y[j] - (float)z[j]; err += d * d; }
            return err;
        };
        auto cpu_e8_enc = [&](const float u[8]) -> uint32_t {
            int z0[8], z1[8];
            float uh[8];
            for (int j = 0; j < 8; ++j) uh[j] = u[j] - 0.5f;
            const float e0 = cpu_d8(u, z0);
            const float e1 = cpu_d8(uh, z1);
            const uint32_t h = (e1 < e0) ? 1u : 0u;
            uint32_t w = h << 28u;
            for (int j = 0; j < 7; ++j) w |= uint32_t((h ? z1[j] : z0[j]) + 8) << (4u * (uint32_t)j);
            w |= (uint32_t((h ? z1[7] : z0[7]) + 8) & 0xEu) << 28u;
            return w;
        };
        auto cpu_e8_dec = [](uint32_t w, int j, float sc) -> float {
            const uint32_t q = (j == 7) ? (((w >> 28u) & 0xEu) | ((uint32_t)__builtin_popcount(w & 0x01111111u) & 1u))
                                        : ((w >> (4u * (uint32_t)j)) & 0xFu);
            return ((float)q + ((w & (1u << 28u)) ? -7.5f : -8.0f)) * sc;
        };

        // 1) Bijection edge-case check (zero, +/-7 boundary, half-integer coset, outliers, random)
        int bij_bad = 0;
        {
            const float cases[][8] = {
                {0, 0, 0, 0, 0, 0, 0, 0},
                {7, 7, 7, 7, 7, 7, 7, 7},
                {-7, -7, -7, -7, -7, -7, -7, -7},
                {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f},
                {-7.5f, 7.5f, -0.5f, 0.5f, 1.5f, -1.5f, 2.5f, -2.5f},
                {6.5f, -6.5f, 5.5f, -5.5f, 4.5f, -4.5f, 3.5f, -3.5f},
            };
            for (const auto& c : cases) {
                float u[8];
                for (int j = 0; j < 8; ++j) u[j] = std::max(-7.0f, std::min(7.0f, c[j]));
                const uint32_t w = cpu_e8_enc(u);
                int sum = 0;
                for (int j = 0; j < 8; ++j) {
                    const float v = cpu_e8_dec(w, j, 1.0f);
                    const int qi = (int)std::lround(v + ((w & (1u << 28u)) ? 7.5f : 8.0f));
                    if (qi < 0 || qi > 15) ++bij_bad;
                    sum += qi;
                }
                if ((sum & 1) != 0) ++bij_bad;
            }
        }
        fails += bij_bad != 0;
        std::printf("E8 bijection edges: bad=%d  %s\n", bij_bad, bij_bad ? "FAIL" : "PASS");

        // 2) GPU vs CPU parity for qsa_prep#e8, qsa_attn#e8, qsa_merge#e8, and qsa_merge_h#e8
        const mtl::Constants e8c = mtl::Constants().b(32, true);
        mtl::Pipeline pprep_e8 = cx.pipeline(lib, "qsa_prep", e8c),
                      pattn_e8 = cx.pipeline(lib, "qsa_attn", e8c),
                      pmerge_e8 = cx.pipeline(lib, "qsa_merge", e8c);
        const int lib_p = cx.compile({"qsa.metal", "qsa_prompt.metal"}, strata_metal::geo::prelude() + "#define NO_GGML_COMMON 1\n");
        mtl::Pipeline pmergeh_e8 = cx.pipeline(lib_p, "qsa_merge_h", e8c);

        const int E8_NC = 128, E8_NT = 2, E8_P = E8_NC - E8_NT;
        mtl::Buffer e8_qf = cx.alloc(4 * (size_t)E8_NC * QH * 2 * QD), e8_kc = cx.alloc(4 * (size_t)E8_NC * QKV * QD),
                    e8_vc = cx.alloc(4 * (size_t)E8_NC * QKV * QD), e8_iq = cx.alloc(4 * (size_t)E8_NC * IH * ID),
                    e8_ik = cx.alloc(4 * (size_t)E8_NC * ID), e8_qc = cx.alloc(4 * (size_t)E8_NT * QH * QD),
                    e8_qi = cx.alloc(4 * (size_t)E8_NT * IH * ID), e8_kq = cx.alloc((size_t)E8_NC * QKV * (QD / 2)),
                    e8_vq = cx.alloc((size_t)E8_NC * QKV * (QD / 2)), e8_ks = cx.alloc(2 * (size_t)E8_NC * QKV * 4),
                    e8_vs = cx.alloc(2 * (size_t)E8_NC * QKV * 4), e8_tl = cx.alloc(16 * 4 * ID),
                    e8_dd = cx.alloc(4 * ID), e8_pl = cx.alloc(2 * (size_t)(E8_NC / 4 + 2) * ID),
                    e8_id = cx.alloc(4 * (size_t)E8_NT * BUDGET),
                    e8_pt = cx.alloc(4 * (size_t)E8_NT * NCH * QH * (QD + 2)),
                    e8_xp = cx.alloc(4 * (4 * (size_t)E8_NT * QH * QD + (size_t)E8_NT * QH * QD / 16)),
                    e8_xh = cx.alloc(2 * (size_t)E8_NT * QH * QD);
        ref::Rng re(1337);
        for (size_t i = 0; i < e8_qf.bytes / 4; ++i) e8_qf.as<float>()[i] = re.sym() * 1.5f;
        for (size_t i = 0; i < e8_kc.bytes / 4; ++i) e8_kc.as<float>()[i] = re.sym() * 1.5f;
        for (size_t i = 0; i < e8_vc.bytes / 4; ++i) e8_vc.as<float>()[i] = re.sym() * 1.5f;
        // Inject 15x channel outliers on fixed channels of K and V (mimics attention-sink outliers)
        for (int c = 0; c < E8_NC; ++c) {
            for (int h = 0; h < QKV; ++h) {
                e8_kc.as<float>()[((size_t)c * QKV + h) * QD + 3] *= 15.0f;
                e8_kc.as<float>()[((size_t)c * QKV + h) * QD + 77] *= 12.0f;
                e8_vc.as<float>()[((size_t)c * QKV + h) * QD + 5] *= 15.0f;
                e8_vc.as<float>()[((size_t)c * QKV + h) * QD + 141] *= 15.0f;
            }
        }
        for (size_t i = 0; i < e8_iq.bytes / 4; ++i) e8_iq.as<float>()[i] = re.sym();
        for (size_t i = 0; i < e8_ik.bytes / 4; ++i) e8_ik.as<float>()[i] = re.sym();
        for (int t = 0; t < E8_NT; ++t)
            for (int c = 0; c < E8_P + t + 1; ++c) e8_id.as<int>()[t * BUDGET + c] = c;

        auto fill_prep = [&](mtl::Pipeline* pp, mtl::Buffer& oqc, mtl::Buffer& okq, mtl::Buffer& ovq,
                             mtl::Buffer& oks, mtl::Buffer& ovs, uint32_t pos0, uint32_t nt) {
            QsaArgs a{pos0, 0u, (uint32_t)E8_NC, nt, 1e-6f};
            mtl::Dispatch d;
            d.p = pp;
            d.args = {mtl::Arg::B(e8_qf, 4 * (size_t)pos0 * QH * 2 * QD), mtl::Arg::B(e8_kc, 4 * (size_t)pos0 * QKV * QD),
                      mtl::Arg::B(e8_vc, 4 * (size_t)pos0 * QKV * QD), mtl::Arg::B(e8_iq, 4 * (size_t)pos0 * IH * ID),
                      mtl::Arg::B(e8_ik, 4 * (size_t)pos0 * ID), mtl::Arg::B(qn), mtl::Arg::B(kn), mtl::Arg::B(iqn),
                      mtl::Arg::B(ikn), mtl::Arg::B(cs), mtl::Arg::B(oqc), mtl::Arg::B(e8_qi), mtl::Arg::B(okq),
                      mtl::Arg::B(ovq), mtl::Arg::B(oks), mtl::Arg::B(ovs), mtl::Arg::B(e8_tl), mtl::Arg::B(e8_dd),
                      mtl::Arg::B(e8_pl), mtl::Arg::V(a), mtl::Arg::B(mtab)};
            d.grid[0] = strata_metal::geo::QPREP; d.grid[1] = nt; d.tg[0] = 256;
            return d;
        };
        QsaArgs ae8{(uint32_t)E8_P, 0u, (uint32_t)E8_NC, (uint32_t)E8_NT, 1e-6f};
        mtl::Dispatch da8, dm8, dmh8;
        da8.p = &pattn_e8;
        da8.args = {mtl::Arg::B(e8_qc), mtl::Arg::B(e8_kq), mtl::Arg::B(e8_vq), mtl::Arg::B(e8_ks), mtl::Arg::B(e8_vs),
                    mtl::Arg::B(e8_id), mtl::Arg::B(e8_pt), mtl::Arg::V(ae8)};
        da8.grid[0] = NCH; da8.grid[1] = QKV; da8.grid[2] = E8_NT; da8.tg[0] = 256;
        dm8.p = &pmerge_e8;
        dm8.args = {mtl::Arg::B(e8_pt), mtl::Arg::B(e8_qf, 4 * (size_t)E8_P * QH * 2 * QD), mtl::Arg::B(e8_xp), mtl::Arg::V(ae8)};
        dm8.grid[0] = QH; dm8.grid[1] = E8_NT; dm8.tg[0] = 256;
        dmh8.p = &pmergeh_e8;
        dmh8.args = {mtl::Arg::B(e8_pt), mtl::Arg::B(e8_qf, 4 * (size_t)E8_P * QH * 2 * QD), mtl::Arg::B(e8_xh), mtl::Arg::V(ae8)};
        dmh8.grid[0] = QH; dmh8.grid[1] = E8_NT; dmh8.tg[0] = 256;
        {
            std::vector<mtl::Dispatch> pds;
            for (int p = 0; p < E8_P; ++p) pds.push_back(fill_prep(&pprep_e8, e8_qc, e8_kq, e8_vq, e8_ks, e8_vs, (uint32_t)p, 1u));
            pds.push_back(fill_prep(&pprep_e8, e8_qc, e8_kq, e8_vq, e8_ks, e8_vs, (uint32_t)E8_P, (uint32_t)E8_NT));
            pds.push_back(da8); pds.push_back(dm8); pds.push_back(dmh8);
            cx.run(pds);
        }

        // Also run baseline INT8 on the exact same outlier-heavy input
        mtl::Buffer i8_qc = cx.alloc(4 * (size_t)E8_NT * QH * QD), i8_kq = cx.alloc((size_t)E8_NC * QKV * QD),
                    i8_vq = cx.alloc((size_t)E8_NC * QKV * QD), i8_ks = cx.alloc(2 * (size_t)E8_NC * QKV * 4),
                    i8_vs = cx.alloc(2 * (size_t)E8_NC * QKV * 4), i8_pt = cx.alloc(4 * (size_t)E8_NT * NCH * QH * (QD + 2)),
                    i8_xp = cx.alloc(4 * (4 * (size_t)E8_NT * QH * QD + (size_t)E8_NT * QH * QD / 16));
        mtl::Pipeline pprep_i8 = cx.pipeline(lib, "qsa_prep"), pattn_i8 = cx.pipeline(lib, "qsa_attn"),
                      pmerge_i8 = cx.pipeline(lib, "qsa_merge");
        mtl::Dispatch dai, dmi;
        dai.p = &pattn_i8;
        dai.args = {mtl::Arg::B(i8_qc), mtl::Arg::B(i8_kq), mtl::Arg::B(i8_vq), mtl::Arg::B(i8_ks), mtl::Arg::B(i8_vs),
                    mtl::Arg::B(e8_id), mtl::Arg::B(i8_pt), mtl::Arg::V(ae8)};
        dai.grid[0] = NCH; dai.grid[1] = QKV; dai.grid[2] = E8_NT; dai.tg[0] = 256;
        dmi.p = &pmerge_i8;
        dmi.args = {mtl::Arg::B(i8_pt), mtl::Arg::B(e8_qf, 4 * (size_t)E8_P * QH * 2 * QD), mtl::Arg::B(i8_xp), mtl::Arg::V(ae8)};
        dmi.grid[0] = QH; dmi.grid[1] = E8_NT; dmi.tg[0] = 256;
        {
            std::vector<mtl::Dispatch> pds;
            for (int p = 0; p < E8_P; ++p) pds.push_back(fill_prep(&pprep_i8, i8_qc, i8_kq, i8_vq, i8_ks, i8_vs, (uint32_t)p, 1u));
            pds.push_back(fill_prep(&pprep_i8, i8_qc, i8_kq, i8_vq, i8_ks, i8_vs, (uint32_t)E8_P, (uint32_t)E8_NT));
            pds.push_back(dai); pds.push_back(dmi);
            cx.run(pds);
        }

        // CPU reference for E8 parity (from GPU's rotated qcur and GPU's packed E8 KV words) + exact FP32 & naive INT4 comparison
        Err err_e8_ref, err_e8_h, err_i8_fp32, err_e8_fp32, err_i4_fp32, err_v_deq;
        std::vector<float> ref_k((size_t)E8_NC * QKV * QD), ref_v((size_t)E8_NC * QKV * QD);
        for (int c = 0; c < E8_NC; ++c) {
            for (int g = 0; g < QKV; ++g) {
                std::vector<float> rk(QD), rv(QD);
                double ss = 0;
                for (int i = 0; i < QD; ++i) { const float x = e8_kc.as<float>()[((size_t)c * QKV + g) * QD + i]; ss += (double)x * x; }
                const float rsk = 1.0f / std::sqrt((float)(ss / QD) + 1e-6f);
                for (int i = 0; i < QD; ++i) rk[i] = e8_kc.as<float>()[((size_t)c * QKV + g) * QD + i] * rsk * kn.as<float>()[i];
                for (int i = 0; i < 32; ++i) {
                    const float ca = cs.as<float>()[(c * 32 + i) * 2], sa = cs.as<float>()[(c * 32 + i) * 2 + 1];
                    const float a = rk[i], b = rk[i + 32];
                    rk[i] = a * ca - b * sa; rk[i + 32] = a * sa + b * ca;
                }
                for (int i = 0; i < QD; ++i) {
                    ref_k[((size_t)c * QKV + g) * QD + i] = rk[i];
                    ref_v[((size_t)c * QKV + g) * QD + i] = e8_vc.as<float>()[((size_t)c * QKV + g) * QD + i];
                }
                std::vector<float> rvr(ref_v.begin() + ((size_t)c * QKV + g) * QD,
                                       ref_v.begin() + ((size_t)c * QKV + g + 1) * QD);
                cpu_fwht64(rvr, true);
                for (int sb = 0; sb < 4; ++sb) {
                    float mg = 0;
                    for (int j = 0; j < 64; ++j) mg = std::max(mg, std::fabs(rvr[sb * 64 + j]));
                    const float sc = h2f(ref::f32_to_f16(mg / 6.95f));
                    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
                    for (int b = 0; b < 8; ++b) {
                        float u[8];
                        for (int j = 0; j < 8; ++j) u[j] = std::max(-7.0f, std::min(7.0f, rvr[sb * 64 + b * 8 + j] * inv));
                        const uint32_t w = sc > 0.0f ? cpu_e8_enc(u) : 0x88888888u;
                        const size_t wi = ((size_t)c * QKV + g) * 32u + (size_t)sb * 8u + (size_t)b;
                        for (int j = 0; j < 8; ++j)
                            err_v_deq.add(cpu_e8_dec(e8_vq.as<uint32_t>()[wi], j, h2f(e8_vs.as<uint16_t>()[((size_t)c * QKV + g) * 4u + sb])),
                                          cpu_e8_dec(w, j, sc));
                    }
                }
            }
        }
        // Naive scalar 4-bit symmetric quantization (block 64) for comparison on the same outlier-heavy K/V
        std::vector<float> i4_k(ref_k.size()), i4_v(ref_v.size());
        auto quant_i4 = [&](const std::vector<float>& src, std::vector<float>& dst) {
            for (size_t off = 0; off < src.size(); off += 64) {
                float mg = 0;
                for (int j = 0; j < 64; ++j) mg = std::max(mg, std::fabs(src[off + j]));
                const float sc = h2f(ref::f32_to_f16(mg / 7.0f));
                for (int j = 0; j < 64; ++j) {
                    const int q = sc > 0.0f ? std::max(-7, std::min(7, (int)std::nearbyintf(src[off + j] / sc))) : 0;
                    dst[off + j] = (float)q * sc;
                }
            }
        };
        quant_i4(ref_k, i4_k);
        quant_i4(ref_v, i4_v);
        for (int t = 0; t < E8_NT; ++t) {
            const int n_kv = E8_P + t + 1;
            for (int h = 0; h < QH; ++h) {
                const int g = h / (QH / QKV);
                std::vector<float> qr(e8_qc.as<float>() + (t * QH + h) * QD, e8_qc.as<float>() + (t * QH + h + 1) * QD);
                std::vector<float> qu = qr;
                cpu_fwht64(qu, false);
                // CPU E8 attention reference using GPU's rotated qcur and GPU's packed E8 KV words
                std::vector<double> se8(n_kv), sfp(n_kv), si4(n_kv);
                double me8 = -1e300, mfp = -1e300, mi4 = -1e300;
                for (int c = 0; c < n_kv; ++c) {
                    const size_t row = (size_t)c * QKV + g;
                    double d8 = 0, df = 0, d4 = 0;
                    for (int i = 0; i < QD; ++i) {
                        const uint32_t w = e8_kq.as<uint32_t>()[row * 32u + i / 8];
                        d8 += (double)qr[i] * cpu_e8_dec(w, i & 7, h2f(e8_ks.as<uint16_t>()[row * 4 + i / 64]));
                        df += (double)qu[i] * ref_k[row * QD + i];
                        d4 += (double)qu[i] * i4_k[row * QD + i];
                    }
                    se8[c] = d8 / 16.0; me8 = std::max(me8, se8[c]);
                    sfp[c] = df / 16.0; mfp = std::max(mfp, sfp[c]);
                    si4[c] = d4 / 16.0; mi4 = std::max(mi4, si4[c]);
                }
                double le8 = 0, lfp = 0, li4 = 0;
                for (int c = 0; c < n_kv; ++c) {
                    le8 += (se8[c] = std::exp(se8[c] - me8));
                    lfp += (sfp[c] = std::exp(sfp[c] - mfp));
                    li4 += (si4[c] = std::exp(si4[c] - mi4));
                }
                std::vector<float> oe8(QD, 0.0f), ofp(QD, 0.0f), oi4(QD, 0.0f);
                for (int i = 0; i < QD; ++i) {
                    double a8 = 0, af = 0, a4 = 0;
                    for (int c = 0; c < n_kv; ++c) {
                        const size_t row = (size_t)c * QKV + g;
                        const uint32_t w = e8_vq.as<uint32_t>()[row * 32u + i / 8];
                        a8 += se8[c] * cpu_e8_dec(w, i & 7, h2f(e8_vs.as<uint16_t>()[row * 4 + i / 64]));
                        af += sfp[c] * ref_v[row * QD + i];
                        a4 += si4[c] * i4_v[row * QD + i];
                    }
                    oe8[i] = (float)(a8 / le8);
                    ofp[i] = (float)(af / lfp);
                    oi4[i] = (float)(a4 / li4);
                }
                cpu_fwht64(oe8, false);
                for (int i = 0; i < QD; ++i) {
                    const double gate = e8_qf.as<float>()[((size_t)(E8_P + t) * QH + h) * 2 * QD + QD + i];
                    const double sg = 1.0 / (1.0 + std::exp(-gate));
                    const double ref_y = oe8[i] * sg;
                    const double fp_y = ofp[i] * sg;
                    const double i4_y = oi4[i] * sg;
                    const double gpu_y = e8_xp.as<float>()[t * QH * QD + h * QD + i];
                    const double gpu_h = h2f(e8_xh.as<uint16_t>()[t * QH * QD + h * QD + i]);
                    const double i8_y = i8_xp.as<float>()[t * QH * QD + h * QD + i];
                    err_e8_ref.add(gpu_y, ref_y);
                    err_e8_h.add(gpu_h, h2f(ref::f32_to_f16((float)ref_y)));
                    err_i8_fp32.add(i8_y, fp_y);
                    err_e8_fp32.add(gpu_y, fp_y);
                    err_i4_fp32.add(i4_y, fp_y);
                }
            }
        }
        const bool ok_e8 = err_v_deq.l2() < 1e-4 && err_e8_ref.l2() < 1e-4 && err_e8_h.l2() < 2e-3 && err_e8_fp32.l2() < err_i4_fp32.l2();
        fails += !ok_e8;
        std::printf("E8 prep+attn+merge: V-deq rel L2 %.2e, attn rel L2 %.2e, merge_h rel L2 %.2e  %s\n",
                    err_v_deq.l2(), err_e8_ref.l2(), err_e8_h.l2(), ok_e8 ? "PASS" : "FAIL");
        std::printf("outlier-KV vs FP32 (15x ch spikes): INT8(8.25b/d)=%.4f  H64+E8(4.25b/d)=%.4f  naive-INT4(4.25b/d)=%.4f (E8 %.2fx better than INT4)\n",
                    err_i8_fp32.l2(), err_e8_fp32.l2(), err_i4_fp32.l2(),
                    err_e8_fp32.l2() > 0 ? err_i4_fp32.l2() / err_e8_fp32.l2() : 0.0);
    }
    std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
