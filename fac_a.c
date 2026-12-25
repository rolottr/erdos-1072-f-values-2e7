/*
 * fac_a.c — Implementation A (AVX-512 32-wide 4-pipeline integer Montgomery
 * multiplication + Wilson half-range reflection) for Erdos Problems #1072 & #1074.
 *
 * For every odd prime 5 <= p <= X_MAX, computes:
 *   - f(p)      = least m >= 1 with m! == -1 (mod p)  [Erdos #1072]
 *   - pillai_w  = least Pillai witness m in [1, p-1] with m! == -1 (mod p)
 *                 and p != 1 (mod m), or 0 if not Pillai [Erdos #1074]
 *
 * Uses Wilson's reflection identity:
 *   (p - 1 - k)! == -1 (mod p)  <=>  k! == (-1)^k (mod p)
 * sweeping ONLY k = 1 .. (p-1)/2 with 4 independent 8-lane AVX-512 Montgomery
 * accumulators (32 primes simultaneously per thread) and odd/even 2-step unroll.
 *
 * Compile (AVX-512):
 *   gcc -O3 -march=native -std=gnu11 -Wall -Wextra -fopenmp fac_a.c -lm -o fac_a
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint32_t p;
    uint32_t f;
    uint32_t pillai_w;
} PrimeRes;

static uint32_t *sieve_primes(uint32_t limit, uint32_t *out_n) {
    uint8_t *comp = (uint8_t *)calloc((size_t)limit + 1, 1);
    for (uint32_t i = 2; (uint64_t)i * i <= limit; i++) {
        if (!comp[i]) {
            for (uint32_t j = i * i; j <= limit; j += i) comp[j] = 1;
        }
    }
    uint32_t cnt = 0;
    for (uint32_t i = 5; i <= limit; i += 2) if (!comp[i]) cnt++;
    uint32_t *ps = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    uint32_t k = 0;
    for (uint32_t i = 5; i <= limit; i += 2) if (!comp[i]) ps[k++] = i;
    free(comp);
    *out_n = cnt;
    return ps;
}

static inline uint32_t mont_ninv32(uint32_t p) {
    uint32_t x = p;
    x *= 2U - p * x;
    x *= 2U - p * x;
    x *= 2U - p * x;
    x *= 2U - p * x;
    return (uint32_t)(0U - x);
}

static void solve_scalar(uint32_t p, PrimeRes *out) {
    uint32_t half = (p - 1U) >> 1;
    uint32_t best_direct = 0, best_ref_k = 0;
    uint32_t pil_direct = 0, pil_ref_k = 0;
    uint64_t cur = 1;
    for (uint32_t k = 1; k <= half; k++) {
        cur = (cur * k) % p;
        if (cur == (uint64_t)(p - 1U)) {
            if (!best_direct) best_direct = k;
            if (!pil_direct && ((p - 1U) % k != 0U)) pil_direct = k;
            if (k & 1U) {
                best_ref_k = k;
                if (k < half) pil_ref_k = k;
            }
        } else if (cur == 1ULL && !(k & 1U) && k < half) {
            best_ref_k = k;
            pil_ref_k = k;
        }
    }
    out->p = p;
    out->f = best_direct ? best_direct : (best_ref_k ? (p - 1U - best_ref_k) : (p - 1U));
    out->pillai_w = pil_direct ? pil_direct : (pil_ref_k ? (p - 1U - pil_ref_k) : 0U);
}

#define MONT_STEP(c, k, vp, vi, vr) do { \
    __m512i _t  = _mm512_mul_epu32((c), (k)); \
    __m512i _u  = _mm512_mul_epu32(_t, (vi)); \
    __m512i _up = _mm512_mul_epu32(_u, (vp)); \
    (c) = _mm512_srli_epi64(_mm512_add_epi64(_t, _up), 32); \
    (c) = _mm512_mask_sub_epi64((c), _mm512_cmpge_epu64_mask((c), (vp)), (c), (vp)); \
    (k) = _mm512_add_epi64((k), (vr)); \
    (k) = _mm512_mask_sub_epi64((k), _mm512_cmpge_epu64_mask((k), (vp)), (k), (vp)); \
} while (0)

static void solve_batch32(const uint32_t ps[32], PrimeRes out[32]) {
    uint64_t p_a[32] __attribute__((aligned(64)));
    uint64_t i_a[32] __attribute__((aligned(64)));
    uint64_t r_a[32] __attribute__((aligned(64)));
    uint64_t n_a[32] __attribute__((aligned(64)));
    uint32_t half[32];
    uint32_t max_half = 0;

    for (int i = 0; i < 32; i++) {
        uint32_t p = ps[i];
        p_a[i] = p;
        i_a[i] = mont_ninv32(p);
        uint32_t r1 = (uint32_t)((1ULL << 32) % p);
        r_a[i] = r1;
        n_a[i] = p - r1;
        half[i] = (p - 1U) >> 1;
        if (half[i] > max_half) max_half = half[i];
    }

    uint32_t best_direct[32] = {0}, best_ref_k[32] = {0};
    uint32_t pil_direct[32]  = {0}, pil_ref_k[32]  = {0};

    __m512i vp0 = _mm512_load_si512(p_a + 0),  vi0 = _mm512_load_si512(i_a + 0);
    __m512i vr0 = _mm512_load_si512(r_a + 0),  vn0 = _mm512_load_si512(n_a + 0);
    __m512i vp1 = _mm512_load_si512(p_a + 8),  vi1 = _mm512_load_si512(i_a + 8);
    __m512i vr1 = _mm512_load_si512(r_a + 8),  vn1 = _mm512_load_si512(n_a + 8);
    __m512i vp2 = _mm512_load_si512(p_a + 16), vi2 = _mm512_load_si512(i_a + 16);
    __m512i vr2 = _mm512_load_si512(r_a + 16), vn2 = _mm512_load_si512(n_a + 16);
    __m512i vp3 = _mm512_load_si512(p_a + 24), vi3 = _mm512_load_si512(i_a + 24);
    __m512i vr3 = _mm512_load_si512(r_a + 24), vn3 = _mm512_load_si512(n_a + 24);

    __m512i c0 = vr0, k0 = vr0;
    __m512i c1 = vr1, k1 = vr1;
    __m512i c2 = vr2, k2 = vr2;
    __m512i c3 = vr3, k3 = vr3;

    uint32_t k = 1;
    for (; k + 1U <= max_half; k += 2U) {
        /* Step 1: odd k (only c == -1 can trigger direct OR reflected!) */
        MONT_STEP(c0, k0, vp0, vi0, vr0);
        MONT_STEP(c1, k1, vp1, vi1, vr1);
        MONT_STEP(c2, k2, vp2, vi2, vr2);
        MONT_STEP(c3, k3, vp3, vi3, vr3);

        uint32_t m_odd = (uint32_t)_mm512_cmpeq_epi64_mask(c0, vn0)
                       | ((uint32_t)_mm512_cmpeq_epi64_mask(c1, vn1) << 8)
                       | ((uint32_t)_mm512_cmpeq_epi64_mask(c2, vn2) << 16)
                       | ((uint32_t)_mm512_cmpeq_epi64_mask(c3, vn3) << 24);
        if (__builtin_expect(m_odd != 0U, 0)) {
            while (m_odd) {
                int i = __builtin_ctz(m_odd);
                m_odd &= m_odd - 1U;
                if (k > half[i]) continue;
                uint32_t p = ps[i];
                if (!best_direct[i]) best_direct[i] = k;
                if (!pil_direct[i] && ((p - 1U) % k != 0U)) pil_direct[i] = k;
                best_ref_k[i] = k;
                if (k < half[i]) pil_ref_k[i] = k;
            }
        }

        /* Step 2: even k+1 (check c == -1 for direct AND c == +1 for reflected) */
        uint32_t ke = k + 1U;
        MONT_STEP(c0, k0, vp0, vi0, vr0);
        MONT_STEP(c1, k1, vp1, vi1, vr1);
        MONT_STEP(c2, k2, vp2, vi2, vr2);
        MONT_STEP(c3, k3, vp3, vi3, vr3);

        uint32_t mn = (uint32_t)_mm512_cmpeq_epi64_mask(c0, vn0)
                    | ((uint32_t)_mm512_cmpeq_epi64_mask(c1, vn1) << 8)
                    | ((uint32_t)_mm512_cmpeq_epi64_mask(c2, vn2) << 16)
                    | ((uint32_t)_mm512_cmpeq_epi64_mask(c3, vn3) << 24);
        uint32_t mp = (uint32_t)_mm512_cmpeq_epi64_mask(c0, vr0)
                    | ((uint32_t)_mm512_cmpeq_epi64_mask(c1, vr1) << 8)
                    | ((uint32_t)_mm512_cmpeq_epi64_mask(c2, vr2) << 16)
                    | ((uint32_t)_mm512_cmpeq_epi64_mask(c3, vr3) << 24);
        uint32_t any = mn | mp;
        if (__builtin_expect(any != 0U, 0)) {
            while (any) {
                int i = __builtin_ctz(any);
                any &= any - 1U;
                if (ke > half[i]) continue;
                uint32_t p = ps[i];
                if (mn & (1U << i)) {
                    if (!best_direct[i]) best_direct[i] = ke;
                    if (!pil_direct[i] && ((p - 1U) % ke != 0U)) pil_direct[i] = ke;
                } else if (ke < half[i]) {
                    best_ref_k[i] = ke;
                    pil_ref_k[i] = ke;
                }
            }
        }
    }
    if (k <= max_half) {
        /* Final odd k == max_half */
        MONT_STEP(c0, k0, vp0, vi0, vr0);
        MONT_STEP(c1, k1, vp1, vi1, vr1);
        MONT_STEP(c2, k2, vp2, vi2, vr2);
        MONT_STEP(c3, k3, vp3, vi3, vr3);
        uint32_t m_odd = (uint32_t)_mm512_cmpeq_epi64_mask(c0, vn0)
                       | ((uint32_t)_mm512_cmpeq_epi64_mask(c1, vn1) << 8)
                       | ((uint32_t)_mm512_cmpeq_epi64_mask(c2, vn2) << 16)
                       | ((uint32_t)_mm512_cmpeq_epi64_mask(c3, vn3) << 24);
        while (m_odd) {
            int i = __builtin_ctz(m_odd);
            m_odd &= m_odd - 1U;
            if (k > half[i]) continue;
            uint32_t p = ps[i];
            if (!best_direct[i]) best_direct[i] = k;
            if (!pil_direct[i] && ((p - 1U) % k != 0U)) pil_direct[i] = k;
            best_ref_k[i] = k;
            if (k < half[i]) pil_ref_k[i] = k;
        }
    }

    for (int i = 0; i < 32; i++) {
        uint32_t p = ps[i];
        out[i].p = p;
        out[i].f = best_direct[i] ? best_direct[i] : (best_ref_k[i] ? (p - 1U - best_ref_k[i]) : (p - 1U));
        out[i].pillai_w = pil_direct[i] ? pil_direct[i] : (pil_ref_k[i] ? (p - 1U - pil_ref_k[i]) : 0U);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <X_MAX> [out_table]\n", argv[0]);
        return 1;
    }
    uint32_t X_MAX = (uint32_t)strtoul(argv[1], NULL, 10);
    FILE *fout = (argc >= 3) ? fopen(argv[2], "w") : stdout;
    if (!fout) { perror("fopen"); return 1; }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    uint32_t n_primes = 0;
    uint32_t *ps = sieve_primes(X_MAX, &n_primes);
    PrimeRes *res = (PrimeRes *)malloc((size_t)n_primes * sizeof(PrimeRes));

    uint32_t n32 = n_primes / 32U;
    #pragma omp parallel for schedule(dynamic, 8)
    for (uint32_t b = 0; b < n32; b++) {
        solve_batch32(ps + (size_t)b * 32U, res + (size_t)b * 32U);
    }
    for (uint32_t i = n32 * 32U; i < n_primes; i++) {
        solve_scalar(ps[i], &res[i]);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    uint64_t hash = 0xcbf29ce484222325ULL;
    uint64_t cnt_max = 2; /* p=2, p=3 */
    uint64_t cnt_pil = 0;
    for (uint32_t i = 0; i < n_primes; i++) {
        uint32_t pil = res[i].pillai_w ? 1U : 0U;
        fprintf(fout, "%u %u %u\n", res[i].p, res[i].f, res[i].pillai_w);
        if (res[i].f == res[i].p - 1U) cnt_max++;
        cnt_pil += pil;
        hash ^= ((uint64_t)res[i].p << 36) ^ ((uint64_t)res[i].f << 8) ^ (uint64_t)pil;
        hash *= 0x100000001b3ULL;
    }
    fprintf(stderr, "[1072/1074-A] X=%u primes=%u f_eq_pm1=%llu pillai=%llu hash=%016llx elapsed=%.3fs\n",
            X_MAX, n_primes + 2U, (unsigned long long)cnt_max, (unsigned long long)cnt_pil,
            (unsigned long long)hash, dt);

    free(res); free(ps);
    if (fout != stdout) fclose(fout);
    return 0;
}
