// ink_apple9_mpp_test.cpp - Hardware capability & ABBA benchmark for Inkling-2-Mini Metal 4 paths on Apple9/Apple10:
//   1. Verifies M5MaxCfg capability gating: refuses <32-core / <64 GiB GPUs; accepts >=32-core >=64 GiB Metal 4 Max/Ultra;
//      keeps use_i8_trunk=false on Apple9 (where tensor<int8_t> matmul2d is unsupported/corrupt) and true on Apple10.
//   2. Verifies shader compilation of codecs, MPP (without INK_MPP_HAS_I8_MM on Apple9), and DFlash-2 on real GPU.
//   3. Runs 11-round interleaved ABBA benchmarks on trunk shape (K=2304, N=6552) comparing BF16 simdgroup GEMM vs Metal 4 FP16 matmul2d.
#include "ink_metal_m5max_cfg.h"
#include "mtl_rt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct InkMppMmArgs { int M, N, K, out_stride; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
uint16_t f32_to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
}  // namespace

int main() {
    mtl::Context cx;
    std::printf("device: %s (apple9=%d apple10=%d metal4=%d cores=%d mem=%.1f GiB)\n",
                cx.device_name().c_str(), (int)cx.has_family_apple(9), (int)cx.has_family_apple(10),
                (int)cx.supports_metal4(), cx.gpu_core_count(), cx.physical_memory_bytes() / 1073741824.0);

    // 1. Unit checks for M5MaxCfg gating across non-Max, Apple9 Max, and Apple10 Max GPUs
    {
        const auto m3pro = ink_metal::M5MaxCfg::probe("Apple M3 Pro", false, true, 18, 36ull << 30, true, false, true, true);
        if (!m3pro.refused || m3pro.active) { std::fprintf(stderr, "FAIL: M3 Pro 36 GiB not refused\n"); return 1; }
        const auto m4max_36 = ink_metal::M5MaxCfg::probe("Apple M4 Max", false, true, 32, 36ull << 30, true, false, true, true);
        if (!m4max_36.refused || m4max_36.active) { std::fprintf(stderr, "FAIL: M4 Max 36 GiB not refused\n"); return 1; }
        const auto m4max_ex = ink_metal::M5MaxCfg::probe("Apple M4 Max", false, true, 40, 64ull << 30, true, true, true, true);
        if (!m4max_ex.active || !m4max_ex.exact || m4max_ex.use_i8_trunk || m4max_ex.use_fp8_kv || !m4max_ex.use_residency_set) {
            std::fprintf(stderr, "FAIL: M4 Max 64 GiB EXACT gating wrong\n"); return 1;
        }
        const auto m4max_fast = ink_metal::M5MaxCfg::probe("Apple M4 Max", false, true, 40, 64ull << 30, true, false, true, true);
        if (!m4max_fast.active || m4max_fast.use_i8_trunk || !m4max_fast.use_residency_set || !m4max_fast.use_dflash2 || m4max_fast.prefill_chunk != 8192) {
            std::fprintf(stderr, "FAIL: M4 Max 64 GiB FAST gating wrong (i8_trunk must stay off on Apple9)\n"); return 1;
        }
        const auto m5max_fast = ink_metal::M5MaxCfg::probe("Apple M5 Max", true, true, 40, 128ull << 30, true, false, true, true);
        if (!m5max_fast.active || !m5max_fast.use_i8_trunk) {
            std::fprintf(stderr, "FAIL: M5 Max 128 GiB FAST i8_trunk off\n"); return 1;
        }
        std::printf("cfg gates: M3 Pro 36G & M4 Max 36G refused; M4 Max 64G EXACT/FAST active (i8_trunk=0, df2=1); M5 Max 128G active (i8_trunk=1) PASS\n");
    }

    if (!cx.supports_metal4()) return 0;

    std::string why;
    const int lib_codecs = cx.compile_try({"ink_metal_iq_grids.metal", "ink_metal_codecs.metal"}, "", false, &why);
    if (lib_codecs < 0) { std::fprintf(stderr, "FAIL: codecs compile: %s\n", why.c_str()); return 1; }
    const std::string i8_def = cx.has_family_apple(10) ? "#define INK_MPP_HAS_I8_MM 1\n" : "";
    const int lib_mpp = cx.compile_try({"ink_metal_iq_grids.metal", "ink_metal_mpp.metal"}, i8_def, false, &why);
    if (lib_mpp < 0) { std::fprintf(stderr, "FAIL: lib_mpp compile: %s\n", why.c_str()); return 1; }
    const int lib_df2 = cx.compile_try({"ink_metal_dflash2.metal"}, "", false, &why);
    if (lib_df2 < 0) { std::fprintf(stderr, "FAIL: lib_df2 compile: %s\n", why.c_str()); return 1; }
    std::printf("shader libraries compiled cleanly (apple10_i8_mm=%d): codecs=%d mpp=%d dflash2=%d PASS\n",
                (int)cx.has_family_apple(10), lib_codecs, lib_mpp, lib_df2);

    mtl::Pipeline p_bf16_mm   = cx.pipeline(lib_codecs, "ink_linear_bf16_mm");
    mtl::Pipeline p_bf16_2f16 = cx.pipeline(lib_mpp, "ink_mpp_bf16_to_f16");
    mtl::Pipeline p_f32_2f16  = cx.pipeline(lib_mpp, "ink_mpp_f32_to_f16");
    mtl::Pipeline p_mpp_f16   = cx.pipeline(lib_mpp, "ink_mpp_mm_f16_128_64_4");
    mtl::Pipeline p_mpp_f16_s = cx.pipeline(lib_mpp, "ink_mpp_mm_f16_64_64_4");
    (void)cx.pipeline(lib_mpp, "ink_mpp_moe_gu_dbuf_sf4_64");
    (void)cx.pipeline(lib_mpp, "ink_mpp_moe_dn_dbuf_sf4_64");
    (void)cx.pipeline(lib_mpp, "ink_mpp_relpos_gqa_pf_v2");
    (void)cx.pipeline(lib_df2, "df2_q8_mv8");

    constexpr int K = 2304, N = 6552, MAXM = 2048;
    mtl::Buffer w_bf16 = cx.alloc((size_t)N * K * 2), w_f16 = cx.alloc((size_t)N * K * 2),
                x_f32  = cx.alloc((size_t)MAXM * K * 4), x_f16 = cx.alloc((size_t)MAXM * K * 2),
                y_ref  = cx.alloc((size_t)MAXM * N * 4), y_f16 = cx.alloc((size_t)MAXM * N * 4);
    for (size_t i = 0; i < (size_t)N * K; ++i) w_bf16.as<uint16_t>()[i] = f32_to_bf16(std::sin((float)(i % 251)) * 0.04f);
    for (size_t i = 0; i < (size_t)MAXM * K; ++i) x_f32.as<float>()[i] = std::cos((float)(i % 197)) * 0.5f;

    {
        int tot = N * K;
        mtl::Dispatch d1;
        d1.p = &p_bf16_2f16; d1.grid[0] = (uint32_t)((tot + 1023) / 1024); d1.tg[0] = 256;
        d1.args = {mtl::Arg::B(w_bf16), mtl::Arg::B(w_f16), mtl::Arg::V(tot)};
        cx.run({d1});
    }

    for (int M : {64, 512, 2048}) {
        mtl::Dispatch d_old;
        d_old.p = &p_bf16_mm; d_old.grid[0] = (uint32_t)((N + 63) / 64); d_old.grid[1] = (uint32_t)((M + 63) / 64); d_old.tg[0] = 256;
        d_old.args = {mtl::Arg::B(w_bf16), mtl::Arg::B(x_f32), mtl::Arg::B(y_ref), mtl::Arg::V(N), mtl::Arg::V(K), mtl::Arg::V(M)};

        int xtot = M * K;
        mtl::Dispatch d_cf16, d_mf16;
        d_cf16.p = &p_f32_2f16; d_cf16.grid[0] = (uint32_t)((xtot + 1023) / 1024); d_cf16.tg[0] = 256;
        d_cf16.args = {mtl::Arg::B(x_f32), mtl::Arg::B(x_f16), mtl::Arg::V(xtot)};
        InkMppMmArgs ma{M, N, K, N};
        d_mf16.p = (M >= 128) ? &p_mpp_f16 : &p_mpp_f16_s;
        d_mf16.grid[0] = (uint32_t)((N + 63) / 64);
        d_mf16.grid[1] = (uint32_t)((M + ((M >= 128) ? 127 : 63)) / ((M >= 128) ? 128 : 64));
        d_mf16.tg[0] = 128;
        d_mf16.args = {mtl::Arg::B(w_f16), mtl::Arg::B(x_f16), mtl::Arg::B(y_f16), mtl::Arg::V(ma)};

        cx.run({d_old});
        cx.run({d_cf16, d_mf16});
        double se = 0, sr = 0;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            const double a = y_ref.as<float>()[i], b = y_f16.as<float>()[i];
            se += (a - b) * (a - b);
            sr += a * a;
        }
        const double rf = std::sqrt(se / std::max(sr, 1e-30));
        if (rf > 1e-3) { std::fprintf(stderr, "FAIL: M=%d rel_L2=%.2e\n", M, rf); return 1; }

        std::vector<mtl::Dispatch> dsOld(4, d_old), dsF16;
        for (int k = 0; k < 4; ++k) { dsF16.push_back(d_cf16); dsF16.push_back(d_mf16); }
        cx.warm(dsOld, 0.1); cx.warm(dsF16, 0.1);
        std::vector<double> to, tf;
        for (int r = 0; r < 11; ++r) {
            to.push_back(cx.run(dsOld) * 1e3 / 4.0);
            tf.push_back(cx.run(dsF16) * 1e3 / 4.0);
            tf.push_back(cx.run(dsF16) * 1e3 / 4.0);
            to.push_back(cx.run(dsOld) * 1e3 / 4.0);
        }
        std::printf("ABBA M=%4d (11 rds): BF16_sg p50=%.3f ms | MPP_FP16 p50=%.3f ms (rel_L2=%.2e, x%.2f) PASS\n",
                    M, median(to), median(tf), rf, median(to) / median(tf));
    }
    std::printf("ALL PASS\n");
    return 0;
}
