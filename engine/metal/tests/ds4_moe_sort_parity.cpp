// metal/tests/ds4_moe_sort_parity.cpp - verifies ds4_moe_sort_count and ds4_moe_sort_fill
// on small and non-multiple-of-256 token counts (including T=1..7 decode/verify steps).
#include "mtl_rt.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"../src/engine/msl/ds4_init.metal"}, "");
    mtl::Pipeline p_count = cx.pipeline(lib, "ds4_moe_sort_count");
    mtl::Pipeline p_fill = cx.pipeline(lib, "ds4_moe_sort_fill");

    constexpr uint32_t kExperts = 32, kSlots = 16, kKk = 8;
    std::vector<int> vs(kExperts, -1);
    for (uint32_t s = 0; s < kSlots; ++s) vs[s * 2] = int(s);

    mtl::Buffer b_vs = cx.alloc(vs.size() * sizeof(int));
    std::memcpy(b_vs.ptr, vs.data(), b_vs.bytes);

    int fails = 0;
    uint32_t seed = 0x12345678u;
    auto rng_next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };

    for (uint32_t T : {1u, 2u, 4u, 7u, 33u, 64u}) {
        const uint32_t n = T * kKk;
        std::vector<int> idx(n);
        for (uint32_t q = 0; q < n; ++q) idx[q] = int(rng_next() % kExperts);

        std::vector<int> ref_counts(kSlots, 0), ref_bounds(kSlots + 1, 0);
        for (uint32_t q = 0; q < n; ++q) {
            const int s = vs[idx[q]];
            if (s >= 0 && s < int(kSlots)) ++ref_counts[s];
        }
        for (uint32_t s = 0; s < kSlots; ++s) ref_bounds[s + 1] = ref_bounds[s] + ref_counts[s];

        std::vector<int> ref_row_tok(ref_bounds[kSlots], -1);
        std::vector<int> ref_pos(n, -1);
        std::vector<int> cursor = ref_bounds;
        for (uint32_t s = 0; s < kSlots; ++s) {
            for (uint32_t q0 = 0; q0 < n; q0 += 256u) {
                for (uint32_t tid = 0; tid < 256u && q0 + tid < n; ++tid) {
                    const uint32_t q = q0 + tid;
                    const uint32_t t = q / kKk, i = q - t * kKk;
                    if (vs[idx[t * 8u + i]] == int(s)) {
                        const int r = cursor[s]++;
                        ref_row_tok[r] = int(t);
                        ref_pos[t * 8u + i] = r;
                    }
                }
            }
        }

        mtl::Buffer b_idx = cx.alloc(idx.size() * sizeof(int));
        mtl::Buffer b_bounds = cx.alloc((kSlots + 1) * sizeof(int));
        mtl::Buffer b_row_tok = cx.alloc(std::max<size_t>(1, ref_bounds[kSlots]) * sizeof(int));
        mtl::Buffer b_pos = cx.alloc(n * sizeof(int));
        std::memcpy(b_idx.ptr, idx.data(), b_idx.bytes);
        std::memset(b_bounds.ptr, 0, b_bounds.bytes);
        std::memset(b_row_tok.ptr, 0xff, b_row_tok.bytes);
        std::memset(b_pos.ptr, 0xff, b_pos.bytes);

        mtl::Dispatch dc;
        dc.p = &p_count;
        dc.args = {mtl::Arg::B(b_idx), mtl::Arg::V(T), mtl::Arg::V(kKk), mtl::Arg::B(b_vs), mtl::Arg::B(b_bounds)};
        dc.grid[0] = kSlots;
        dc.tg[0] = 256;
        cx.run({dc});

        bool ok = true;
        for (uint32_t s = 0; s < kSlots; ++s) {
            if (b_bounds.as<int>()[s + 1] != ref_counts[s]) ok = false;
        }
        std::memcpy(b_bounds.ptr, ref_bounds.data(), b_bounds.bytes);

        mtl::Dispatch df;
        df.p = &p_fill;
        df.args = {mtl::Arg::B(b_idx), mtl::Arg::V(T), mtl::Arg::V(kKk), mtl::Arg::B(b_vs),
                   mtl::Arg::B(b_bounds), mtl::Arg::B(b_row_tok), mtl::Arg::B(b_pos)};
        df.grid[0] = kSlots;
        df.tg[0] = 256;
        cx.run({df});

        for (int r = 0; r < ref_bounds[kSlots]; ++r) {
            if (b_row_tok.as<int>()[r] != ref_row_tok[r]) ok = false;
        }
        for (uint32_t q = 0; q < n; ++q) {
            if (b_pos.as<int>()[q] != ref_pos[q]) ok = false;
        }

        fails += !ok;
        std::printf("ds4_moe_sort T=%2u (n=%3u): total=%3d  %s\n", T, n, ref_bounds[kSlots], ok ? "PASS" : "FAIL");
        cx.free(b_idx);
        cx.free(b_bounds);
        cx.free(b_row_tok);
        cx.free(b_pos);
    }

    cx.free(b_vs);
    std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
