// metal/tests/ple_parity.cpp - bitwise (0-ULP) parity and interleaved ABBA benchmark for ple_fused_gate_norm
// against the 3-dispatch ple_gnorm(pkey) + ple_gnorm(R) + ple_gate_norm sequence across Qwen4 (2048), Flash-Next (2560),
// 3072, 4096, and >4096 fallback (5120).
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct PleArgs { uint32_t n_embd, hc; float eps; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
    std::string ple_path = "../src/engine/msl/ple.metal";
    if (argc > 1) ple_path = std::string(argv[1]) + "/ple.metal";
    mtl::Context cx;
    const int lib = cx.compile({ple_path}, "#define NO_GGML_COMMON 1\n");
    std::printf("device %s\n", cx.device_name().c_str());

    mtl::Pipeline p_gn = cx.pipeline(lib, "ple_gnorm");
    mtl::Pipeline p_ga = cx.pipeline(lib, "ple_gate_norm");
    mtl::Pipeline p_fu = cx.pipeline(lib, "ple_fused_gate_norm");

    constexpr uint32_t HC = 4;
    int fails = 0;
    ref::Rng r(42);

    for (uint32_t N : {2048u, 2560u, 3072u, 4096u, 5120u}) {
        const uint32_t MAXT = (N <= 2560u) ? 2048u : 64u;
        const size_t hcd = (size_t)HC * N;
        mtl::Buffer pkey = cx.alloc(4 * MAXT * hcd), R = cx.alloc(4 * MAXT * hcd), pval = cx.alloc(4 * (size_t)MAXT * N),
                    wk = cx.alloc(4 * hcd), wq = cx.alloc(4 * hcd), wc = cx.alloc(4 * hcd),
                    keyn = cx.alloc(4 * MAXT * hcd), qn = cx.alloc(4 * MAXT * hcd),
                    g_ref = cx.alloc(4 * MAXT * hcd), nw_ref = cx.alloc(4 * MAXT * hcd),
                    g_fus = cx.alloc(4 * MAXT * hcd), nw_fus = cx.alloc(4 * MAXT * hcd);
        for (size_t i = 0; i < MAXT * hcd; ++i) { pkey.as<float>()[i] = r.sym() * 2.0f; R.as<float>()[i] = r.sym() * 2.0f; }
        for (size_t i = 0; i < (size_t)MAXT * N; ++i) pval.as<float>()[i] = r.sym() * 1.5f;
        for (size_t i = 0; i < hcd; ++i) {
            wk.as<float>()[i] = 0.5f + r.uni();
            wq.as<float>()[i] = 0.5f + r.uni();
            wc.as<float>()[i] = 0.5f + r.uni();
        }

        const std::vector<uint32_t> ts = (N <= 2560u) ? std::vector<uint32_t>{1, 2, 4, 8, 64, 512, 2048}
                                                      : std::vector<uint32_t>{1, 4, 64};
        for (uint32_t T : ts) {
            PleArgs pa{N, HC, 1e-6f};
            mtl::Dispatch d1, d2, d3, df;
            d1.p = &p_gn; d1.args = {mtl::Arg::B(pkey), mtl::Arg::B(wk), mtl::Arg::B(keyn), mtl::Arg::V(pa)};
            d1.grid[0] = HC; d1.grid[1] = T; d1.tg[0] = 256;
            d2.p = &p_gn; d2.args = {mtl::Arg::B(R), mtl::Arg::B(wq), mtl::Arg::B(qn), mtl::Arg::V(pa)};
            d2.grid[0] = HC; d2.grid[1] = T; d2.tg[0] = 256; d2.barrier = false;
            d3.p = &p_ga; d3.args = {mtl::Arg::B(keyn), mtl::Arg::B(qn), mtl::Arg::B(pval), mtl::Arg::B(wc),
                                     mtl::Arg::B(g_ref), mtl::Arg::B(nw_ref), mtl::Arg::V(pa)};
            d3.grid[0] = HC; d3.grid[1] = T; d3.tg[0] = 256;

            df.p = &p_fu; df.args = {mtl::Arg::B(pkey), mtl::Arg::B(wk), mtl::Arg::B(R), mtl::Arg::B(wq),
                                     mtl::Arg::B(pval), mtl::Arg::B(wc), mtl::Arg::B(g_fus), mtl::Arg::B(nw_fus), mtl::Arg::V(pa)};
            df.grid[0] = HC; df.grid[1] = T; df.tg[0] = 256;

            std::memset(g_ref.ptr, 0, 4 * T * hcd); std::memset(nw_ref.ptr, 0, 4 * T * hcd);
            std::memset(g_fus.ptr, 0x5a, 4 * T * hcd); std::memset(nw_fus.ptr, 0x5a, 4 * T * hcd);
            cx.run({d1, d2, d3});
            cx.run({df});

            const size_t nbytes = 4 * (size_t)T * hcd;
            const bool ok_g = std::memcmp(g_ref.ptr, g_fus.ptr, nbytes) == 0;
            const bool ok_n = std::memcmp(nw_ref.ptr, nw_fus.ptr, nbytes) == 0;
            uint32_t max_ulp = 0;
            if (!ok_g || !ok_n) {
                for (size_t i = 0; i < (size_t)T * hcd; ++i) {
                    uint32_t a1, b1, a2, b2;
                    std::memcpy(&a1, g_ref.as<float>() + i, 4); std::memcpy(&b1, g_fus.as<float>() + i, 4);
                    std::memcpy(&a2, nw_ref.as<float>() + i, 4); std::memcpy(&b2, nw_fus.as<float>() + i, 4);
                    max_ulp = std::max(max_ulp, a1 > b1 ? a1 - b1 : b1 - a1);
                    max_ulp = std::max(max_ulp, a2 > b2 ? a2 - b2 : b2 - a2);
                }
            }
            const bool ok = ok_g && ok_n;
            fails += !ok;
            std::printf("N=%4u T=%4u: bitwise (max_ulp=%u) %s\n", N, T, max_ulp, ok ? "PASS" : "FAIL");

            if ((N == 2048u || N == 2560u) && (T == 1u || T == 2u || T == 4u || T == 8u || T == 512u || T == 2048u)) {
                const int reps = (T <= 8u) ? 64 : 8;
                std::vector<mtl::Dispatch> dsA, dsB;
                for (int k = 0; k < reps; ++k) {
                    dsA.push_back(d1); dsA.push_back(d2); dsA.push_back(d3);
                    dsB.push_back(df);
                }
                cx.warm(dsA, 0.15);
                cx.warm(dsB, 0.15);
                std::vector<double> ta, tb;
                for (int r0 = 0; r0 < 11; ++r0) {
                    ta.push_back(cx.run(dsA) * 1e6 / reps);
                    tb.push_back(cx.run(dsB) * 1e6 / reps);
                    tb.push_back(cx.run(dsB) * 1e6 / reps);
                    ta.push_back(cx.run(dsA) * 1e6 / reps);
                }
                const double ma = median(ta), mb = median(tb);
                std::printf("  ABBA N=%4u T=%4u (11 rds x %2d): 3-kernel p50=%7.2f us | fused p50=%7.2f us  (x%.3f)\n",
                            N, T, reps, ma, mb, ma / mb);
            }
        }
    }
    std::printf("%s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
