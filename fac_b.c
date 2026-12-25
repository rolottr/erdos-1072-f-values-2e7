/*
 * fac_b.c — Independent Implementation B (AVX-512 32-wide 4-pipeline exact
 * IEEE-754 double FMA Barrett reduction + Wilson reflection) for Erdos #1072 & #1074.
 *
 * Completely independent arithmetic from Implementation A (integer Montgomery):
 *  - Uses exact IEEE-754 binary64 FMA modular reduction with downward-biased
 *    reciprocal inv = nextafter(1.0 / p, 0.0) so floor(prod * inv) <= floor(prod / p)
 *    always, guaranteeing r = prod - q * p >= 0 (only single >= p correction needed!).
 *  - ZERO Montgomery form, ZERO 2^32 inverse, ZERO 64-bit integer multiplies.
 *  - Independent odd-only bit-packed prime sieve.
 *  - Valid exactly for all odd primes p <= 60,000,000 (p^2/2 < 1.8e15 < 2^51 < 2^53).
 *
 * Compile (AVX-512):
 *   gcc -O3 -march=native -std=gnu11 -Wall -Wextra -fopenmp fac_b.c -lm -o fac_b
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint32_t p;
    uint32_t f;
    uint32_t pillai_w;
} PrimeResB;

static uint32_t *gen_primes_odd(uint32_t limit, uint32_t *out_n) {
    uint32_t nbits = (limit >> 1) + 1U;
    uint8_t *bm = (uint8_t *)calloc((size_t)((nbits + 7U) >> 3), 1);
    for (uint32_t p = 3; (uint64_t)p * p <= limit; p += 2) {
        if (!(bm[p >> 4] & (1U << ((p >> 1) & 7)))) {
            for (uint32_t j = p * p; j <= limit; j += 2U * p) {
                bm[j >> 4] |= (uint8_t)(1U << ((j >> 1) & 7));
            }
        }
    }
    uint32_t cnt = 0;
    for (uint32_t p = 5; p <= limit; p += 2) {
        if (!(bm[p >> 4] & (1U << ((p >> 1) & 7)))) cnt++;
    }
    uint32_t *ps = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    uint32_t k = 0;
    for (uint32_t p = 5; p <= limit; p += 2) {
        if (!(bm[p >> 4] & (1U << ((p >> 1) & 7)))) ps[k++] = p;
    }
    free(bm);
    *out_n = cnt;
    return ps;
}

static void solve_scalar_full(uint32_t p, PrimeResB *out) {
    uint64_t cur = 1;
    uint32_t f = p - 1U;
    uint32_t pw = 0U;
    for (uint32_t k = 1; k < p; k++) {
        cur = (cur * k) % p;
        if (cur == (uint64_t)(p - 1U)) {
            if (f == p - 1U) f = k;
            if (!pw && ((p - 1U) % k != 0U)) pw = k;
        }
    }
    out->p = p;
    out->f = f;
    out->pillai_w = pw;
}

#define FMA_STEP(c, vk, vp, vi) do { \
    __m512d _pr = _mm512_mul_pd((c), (vk)); \
    __m512d _q  = _mm512_floor_pd(_mm512_mul_pd(_pr, (vi))); \
    (c) = _mm512_fnmadd_pd(_q, (vp), _pr); \
    (c) = _mm512_mask_sub_pd((c), _mm512_cmp_pd_mask((c), (vp), _CMP_GE_OQ), (c), (vp)); \
} while (0)

static void solve_fma32(const uint32_t ps[32], PrimeResB out[32]) {
    double p_a[32]   __attribute__((aligned(64)));
    double inv_a[32] __attribute__((aligned(64)));
    double neg_a[32] __attribute__((aligned(64)));
    uint32_t half[32];
    uint32_t max_half = 0;

    for (int i = 0; i < 32; i++) {
        uint32_t p = ps[i];
        p_a[i] = (double)p;
        /* Downward-biased 1/p guarantees q = floor(prod * inv) <= floor(prod / p),
           so r = prod - q*p is strictly in [0, 2p) for all prod < 2^50. */
        inv_a[i] = nextafter(1.0 / (double)p, 0.0);
        neg_a[i] = (double)(p - 1U);
        half[i] = (p - 1U) >> 1;
        if (half[i] > max_half) max_half = half[i];
    }

    uint32_t best_direct[32] = {0}, best_ref_k[32] = {0};
    uint32_t pil_direct[32]  = {0}, pil_ref_k[32]  = {0};

    __m512d vp0 = _mm512_load_pd(p_a + 0),  vi0 = _mm512_load_pd(inv_a + 0),  vn0 = _mm512_load_pd(neg_a + 0);
    __m512d vp1 = _mm512_load_pd(p_a + 8),  vi1 = _mm512_load_pd(inv_a + 8),  vn1 = _mm512_load_pd(neg_a + 8);
    __m512d vp2 = _mm512_load_pd(p_a + 16), vi2 = _mm512_load_pd(inv_a + 16), vn2 = _mm512_load_pd(neg_a + 16);
    __m512d vp3 = _mm512_load_pd(p_a + 24), vi3 = _mm512_load_pd(inv_a + 24), vn3 = _mm512_load_pd(neg_a + 24);
    __m512d vone = _mm512_set1_pd(1.0);

    __m512d c0 = vone, c1 = vone, c2 = vone, c3 = vone;
    __m512d vk = vone;

    uint32_t k = 1;
    for (; k + 1U <= max_half; k += 2U) {
        /* Step 1: odd k */
        FMA_STEP(c0, vk, vp0, vi0);
        FMA_STEP(c1, vk, vp1, vi1);
        FMA_STEP(c2, vk, vp2, vi2);
        FMA_STEP(c3, vk, vp3, vi3);
        vk = _mm512_add_pd(vk, vone);

        uint32_t m_odd = (uint32_t)_mm512_cmp_pd_mask(c0, vn0, _CMP_EQ_OQ)
                       | ((uint32_t)_mm512_cmp_pd_mask(c1, vn1, _CMP_EQ_OQ) << 8)
                       | ((uint32_t)_mm512_cmp_pd_mask(c2, vn2, _CMP_EQ_OQ) << 16)
                       | ((uint32_t)_mm512_cmp_pd_mask(c3, vn3, _CMP_EQ_OQ) << 24);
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

        /* Step 2: even k+1 */
        uint32_t ke = k + 1U;
        FMA_STEP(c0, vk, vp0, vi0);
        FMA_STEP(c1, vk, vp1, vi1);
        FMA_STEP(c2, vk, vp2, vi2);
        FMA_STEP(c3, vk, vp3, vi3);
        vk = _mm512_add_pd(vk, vone);

        uint32_t mn = (uint32_t)_mm512_cmp_pd_mask(c0, vn0, _CMP_EQ_OQ)
                    | ((uint32_t)_mm512_cmp_pd_mask(c1, vn1, _CMP_EQ_OQ) << 8)
                    | ((uint32_t)_mm512_cmp_pd_mask(c2, vn2, _CMP_EQ_OQ) << 16)
                    | ((uint32_t)_mm512_cmp_pd_mask(c3, vn3, _CMP_EQ_OQ) << 24);
        uint32_t mp = (uint32_t)_mm512_cmp_pd_mask(c0, vone, _CMP_EQ_OQ)
                    | ((uint32_t)_mm512_cmp_pd_mask(c1, vone, _CMP_EQ_OQ) << 8)
                    | ((uint32_t)_mm512_cmp_pd_mask(c2, vone, _CMP_EQ_OQ) << 16)
                    | ((uint32_t)_mm512_cmp_pd_mask(c3, vone, _CMP_EQ_OQ) << 24);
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
        FMA_STEP(c0, vk, vp0, vi0);
        FMA_STEP(c1, vk, vp1, vi1);
        FMA_STEP(c2, vk, vp2, vi2);
        FMA_STEP(c3, vk, vp3, vi3);
        uint32_t m_odd = (uint32_t)_mm512_cmp_pd_mask(c0, vn0, _CMP_EQ_OQ)
                       | ((uint32_t)_mm512_cmp_pd_mask(c1, vn1, _CMP_EQ_OQ) << 8)
                       | ((uint32_t)_mm512_cmp_pd_mask(c2, vn2, _CMP_EQ_OQ) << 16)
                       | ((uint32_t)_mm512_cmp_pd_mask(c3, vn3, _CMP_EQ_OQ) << 24);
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
    if (X_MAX > 60000000U) {
        fprintf(stderr, "X_MAX=%u exceeds exact IEEE-754 double FMA safety bound 60,000,000\n", X_MAX);
        return 1;
    }
    FILE *fout = (argc >= 3) ? fopen(argv[2], "w") : stdout;
    if (!fout) { perror("fopen"); return 1; }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    uint32_t n_primes = 0;
    uint32_t *ps = gen_primes_odd(X_MAX, &n_primes);
    PrimeResB *res = (PrimeResB *)malloc((size_t)n_primes * sizeof(PrimeResB));

    uint32_t n32 = n_primes / 32U;
    #pragma omp parallel for schedule(dynamic, 8)
    for (uint32_t b = 0; b < n32; b++) {
        solve_fma32(ps + (size_t)b * 32U, res + (size_t)b * 32U);
    }
    for (uint32_t i = n32 * 32U; i < n_primes; i++) {
        solve_scalar_full(ps[i], &res[i]);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    uint64_t hash = 0xcbf29ce484222325ULL;
    uint64_t cnt_max = 2;
    uint64_t cnt_pil = 0;
    for (uint32_t i = 0; i < n_primes; i++) {
        uint32_t pil = res[i].pillai_w ? 1U : 0U;
        fprintf(fout, "%u %u %u\n", res[i].p, res[i].f, res[i].pillai_w);
        if (res[i].f == res[i].p - 1U) cnt_max++;
        cnt_pil += pil;
        hash ^= ((uint64_t)res[i].p << 36) ^ ((uint64_t)res[i].f << 8) ^ (uint64_t)pil;
        hash *= 0x100000001b3ULL;
    }
    fprintf(stderr, "[1072/1074-B] X=%u primes=%u f_eq_pm1=%llu pillai=%llu hash=%016llx elapsed=%.3fs\n",
            X_MAX, n_primes + 2U, (unsigned long long)cnt_max, (unsigned long long)cnt_pil,
            (unsigned long long)hash, dt);

    free(res); free(ps);
    if (fout != stdout) fclose(fout);
    return 0;
}
