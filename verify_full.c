/*
 * verify_full.c — Fast 100%-Exact Full-Range Verifier for Erdős Problem #1072
 *
 * Mathematically certifies EVERY single entry (p, f(p)) in results/f_table_2e7.txt.gz
 * for all 1,270,607 primes p <= 20,000,000 with zero sampling:
 *   1. Independently sieves all odd primes 5 <= p <= X_MAX and checks exact 1-to-1
 *      prime completeness (no missing, extra, or composite rows).
 *   2. Splits rows into two exact verification groups:
 *      - Lower-half (f(p) <= (p-1)/2): sorted by f(p) for zero-waste SIMD batching;
 *        verifies k! != -1 (mod p) for ALL 1 <= k < f(p) AND f(p)! == -1 (mod p).
 *      - Upper-half (f(p) > (p-1)/2): sweeps 1 <= k <= (p-1)/2; verifies k! != -1 (mod p)
 *        for ALL 1 <= k <= (p-1)/2 and, via Wilson's reflection identity
 *        (p-1-k)! == -1 (mod p) <=> k! == (-1)^k (mod p), verifies that the largest
 *        even k < (p-1)/2 with k! == +1 (mod p) satisfies f(p) = p - 1 - k
 *        (or no such k exists when f(p) = p - 1).
 *   3. Uses 32-wide 4-pipeline AVX-512 exact IEEE-754 double FMA Barrett reduction
 *      when __AVX512F__ is available (exact for all p <= 60,000,000), with a portable
 *      64-bit integer fallback on non-AVX-512 CPUs.
 *
 * Compile:
 *   gcc -O3 -march=native -std=gnu11 -Wall -Wextra -fopenmp verify_full.c -lm -o verify_full
 *
 * Usage:
 *   gzip -dc results/f_table_2e7.txt.gz | ./verify_full -
 *   ./verify_full --self-test
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint32_t p;
    uint32_t f;
} Row;

static int cmp_by_f(const void *a, const void *b) {
    uint32_t fa = ((const Row *)a)->f;
    uint32_t fb = ((const Row *)b)->f;
    return (fa > fb) - (fa < fb);
}

static uint32_t *gen_odd_primes(uint32_t limit, uint32_t *out_n) {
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

static int verify_lower_scalar(uint32_t p, uint32_t f) {
    uint64_t cur = 1;
    uint64_t pm1 = p - 1U;
    for (uint32_t k = 1; k < f; k++) {
        cur = (cur * k) % p;
        if (cur == pm1) return 0; /* earlier hit exists! */
    }
    cur = (cur * f) % p;
    return cur == pm1;
}

static int verify_upper_scalar(uint32_t p, uint32_t f) {
    uint32_t half = (p - 1U) >> 1;
    uint64_t cur = 1;
    uint64_t pm1 = p - 1U;
    uint32_t last_ref = 0;
    for (uint32_t k = 1; k <= half; k++) {
        cur = (cur * k) % p;
        if (cur == pm1) return 0; /* lower-half hit exists! */
        if (cur == 1ULL && !(k & 1U) && k < half) last_ref = k;
    }
    uint32_t true_f = last_ref ? (p - 1U - last_ref) : (p - 1U);
    return true_f == f;
}

#ifdef __AVX512F__
#define FMA_STEP(c, vk, vp, vi) do { \
    __m512d _pr = _mm512_mul_pd((c), (vk)); \
    __m512d _q  = _mm512_floor_pd(_mm512_mul_pd(_pr, (vi))); \
    (c) = _mm512_fnmadd_pd(_q, (vp), _pr); \
    (c) = _mm512_mask_sub_pd((c), _mm512_cmp_pd_mask((c), (vp), _CMP_GE_OQ), (c), (vp)); \
} while (0)

static uint32_t verify_lower_batch32(const Row rows[32]) {
    double p_a[32]   __attribute__((aligned(64)));
    double inv_a[32] __attribute__((aligned(64)));
    double neg_a[32] __attribute__((aligned(64)));
    uint32_t f_a[32];
    uint32_t max_f = 0;

    for (int i = 0; i < 32; i++) {
        uint32_t p = rows[i].p;
        p_a[i] = (double)p;
        inv_a[i] = nextafter(1.0 / (double)p, 0.0);
        neg_a[i] = (double)(p - 1U);
        f_a[i] = rows[i].f;
        if (f_a[i] > max_f) max_f = f_a[i];
    }

    uint32_t first_hit[32] = {0};

    __m512d vp0 = _mm512_load_pd(p_a + 0),  vi0 = _mm512_load_pd(inv_a + 0),  vn0 = _mm512_load_pd(neg_a + 0);
    __m512d vp1 = _mm512_load_pd(p_a + 8),  vi1 = _mm512_load_pd(inv_a + 8),  vn1 = _mm512_load_pd(neg_a + 8);
    __m512d vp2 = _mm512_load_pd(p_a + 16), vi2 = _mm512_load_pd(inv_a + 16), vn2 = _mm512_load_pd(neg_a + 16);
    __m512d vp3 = _mm512_load_pd(p_a + 24), vi3 = _mm512_load_pd(inv_a + 24), vn3 = _mm512_load_pd(neg_a + 24);
    __m512d vone = _mm512_set1_pd(1.0);

    __m512d c0 = vone, c1 = vone, c2 = vone, c3 = vone;
    __m512d vk = vone;

    for (uint32_t k = 1; k <= max_f; k++) {
        FMA_STEP(c0, vk, vp0, vi0);
        FMA_STEP(c1, vk, vp1, vi1);
        FMA_STEP(c2, vk, vp2, vi2);
        FMA_STEP(c3, vk, vp3, vi3);
        vk = _mm512_add_pd(vk, vone);

        uint32_t m = (uint32_t)_mm512_cmp_pd_mask(c0, vn0, _CMP_EQ_OQ)
                   | ((uint32_t)_mm512_cmp_pd_mask(c1, vn1, _CMP_EQ_OQ) << 8)
                   | ((uint32_t)_mm512_cmp_pd_mask(c2, vn2, _CMP_EQ_OQ) << 16)
                   | ((uint32_t)_mm512_cmp_pd_mask(c3, vn3, _CMP_EQ_OQ) << 24);
        if (__builtin_expect(m != 0U, 0)) {
            while (m) {
                int i = __builtin_ctz(m);
                m &= m - 1U;
                if (!first_hit[i]) first_hit[i] = k;
            }
        }
    }

    for (int i = 0; i < 32; i++) {
        if (first_hit[i] != f_a[i]) return rows[i].p;
    }
    return 0U;
}

static uint32_t verify_upper_batch32(const Row rows[32]) {
    double p_a[32]   __attribute__((aligned(64)));
    double inv_a[32] __attribute__((aligned(64)));
    double neg_a[32] __attribute__((aligned(64)));
    uint32_t half[32];
    uint32_t max_half = 0;

    for (int i = 0; i < 32; i++) {
        uint32_t p = rows[i].p;
        p_a[i] = (double)p;
        inv_a[i] = nextafter(1.0 / (double)p, 0.0);
        neg_a[i] = (double)(p - 1U);
        half[i] = (p - 1U) >> 1;
        if (half[i] > max_half) max_half = half[i];
    }

    uint32_t bad_direct[32] = {0}, last_ref[32] = {0};

    __m512d vp0 = _mm512_load_pd(p_a + 0),  vi0 = _mm512_load_pd(inv_a + 0),  vn0 = _mm512_load_pd(neg_a + 0);
    __m512d vp1 = _mm512_load_pd(p_a + 8),  vi1 = _mm512_load_pd(inv_a + 8),  vn1 = _mm512_load_pd(neg_a + 8);
    __m512d vp2 = _mm512_load_pd(p_a + 16), vi2 = _mm512_load_pd(inv_a + 16), vn2 = _mm512_load_pd(neg_a + 16);
    __m512d vp3 = _mm512_load_pd(p_a + 24), vi3 = _mm512_load_pd(inv_a + 24), vn3 = _mm512_load_pd(neg_a + 24);
    __m512d vone = _mm512_set1_pd(1.0);

    __m512d c0 = vone, c1 = vone, c2 = vone, c3 = vone;
    __m512d vk = vone;

    uint32_t k = 1;
    for (; k + 1U <= max_half; k += 2U) {
        /* Step 1: odd k (only check c == -1) */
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
                if (k <= half[i]) bad_direct[i] = k;
            }
        }

        /* Step 2: even k+1 (check c == -1 for forbidden lower hit AND c == +1 for reflection) */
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
                if (mn & (1U << i)) bad_direct[i] = ke;
                else if (ke < half[i]) last_ref[i] = ke;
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
            if (k <= half[i]) bad_direct[i] = k;
        }
    }

    for (int i = 0; i < 32; i++) {
        uint32_t p = rows[i].p;
        if (bad_direct[i]) return p;
        uint32_t true_f = last_ref[i] ? (p - 1U - last_ref[i]) : (p - 1U);
        if (true_f != rows[i].f) return p;
    }
    return 0U;
}
#endif

static uint32_t verify_rows(Row *rows, size_t n_rows) {
    Row *lo = (Row *)malloc(n_rows * sizeof(Row));
    Row *hi = (Row *)malloc(n_rows * sizeof(Row));
    size_t n_lo = 0, n_hi = 0;

    for (size_t i = 0; i < n_rows; i++) {
        uint32_t p = rows[i].p, f = rows[i].f;
        if (f < 1U || f >= p) { free(lo); free(hi); return p; }
        if (f <= ((p - 1U) >> 1)) lo[n_lo++] = rows[i];
        else hi[n_hi++] = rows[i];
    }

    qsort(lo, n_lo, sizeof(Row), cmp_by_f);

    volatile uint32_t bad_p = 0;

#ifdef __AVX512F__
    size_t n_lo32 = n_lo / 32U;
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t b = 0; b < n_lo32; b++) {
        if (bad_p) continue;
        uint32_t fail_p = verify_lower_batch32(lo + b * 32U);
        if (fail_p) {
            #pragma omp critical
            { if (!bad_p || fail_p < bad_p) bad_p = fail_p; }
        }
    }
    for (size_t i = n_lo32 * 32U; i < n_lo && !bad_p; i++) {
        if (!verify_lower_scalar(lo[i].p, lo[i].f)) bad_p = lo[i].p;
    }

    size_t n_hi32 = n_hi / 32U;
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t b = 0; b < n_hi32; b++) {
        if (bad_p) continue;
        uint32_t fail_p = verify_upper_batch32(hi + b * 32U);
        if (fail_p) {
            #pragma omp critical
            { if (!bad_p || fail_p < bad_p) bad_p = fail_p; }
        }
    }
    for (size_t i = n_hi32 * 32U; i < n_hi && !bad_p; i++) {
        if (!verify_upper_scalar(hi[i].p, hi[i].f)) bad_p = hi[i].p;
    }
#else
    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < n_lo; i++) {
        if (bad_p) continue;
        if (!verify_lower_scalar(lo[i].p, lo[i].f)) {
            #pragma omp critical
            { if (!bad_p || lo[i].p < bad_p) bad_p = lo[i].p; }
        }
    }
    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < n_hi; i++) {
        if (bad_p) continue;
        if (!verify_upper_scalar(hi[i].p, hi[i].f)) {
            #pragma omp critical
            { if (!bad_p || hi[i].p < bad_p) bad_p = hi[i].p; }
        }
    }
#endif

    free(lo);
    free(hi);
    return bad_p;
}

static uint32_t exact_f_ref(uint32_t p) {
    uint64_t cur = 1;
    for (uint32_t k = 1; k < p; k++) {
        cur = (cur * k) % p;
        if (cur == (uint64_t)(p - 1U)) return k;
    }
    return p - 1U;
}

static int run_self_test(void) {
    uint32_t n_pr = 0;
    uint32_t *ps = gen_odd_primes(2000U, &n_pr);
    Row *base = (Row *)malloc((size_t)n_pr * sizeof(Row));
    for (uint32_t i = 0; i < n_pr; i++) {
        base[i].p = ps[i];
        base[i].f = exact_f_ref(ps[i]);
    }
    free(ps);

    if (verify_rows(base, n_pr) != 0) {
        fprintf(stderr, "SELF_TEST_FAIL: control failed\n");
        free(base);
        return 10;
    }

    /* Fault 1: lower-half f too small */
    Row *bad1 = (Row *)malloc((size_t)n_pr * sizeof(Row));
    memcpy(bad1, base, (size_t)n_pr * sizeof(Row));
    for (uint32_t i = 0; i < n_pr; i++) {
        if (bad1[i].f > 2U && bad1[i].f <= ((bad1[i].p - 1U) >> 1)) { bad1[i].f -= 1U; break; }
    }
    uint32_t c1 = verify_rows(bad1, n_pr);
    free(bad1);
    if (!c1) { fprintf(stderr, "SELF_TEST_FAIL: missed lower-half f-1\n"); free(base); return 1; }
    printf("VIOLATION: planted_fault_1 caught (lower-half f-1 at p=%u)\n", c1);

    /* Fault 2: lower-half f too large (misses earlier hit) */
    Row *bad2 = (Row *)malloc((size_t)n_pr * sizeof(Row));
    memcpy(bad2, base, (size_t)n_pr * sizeof(Row));
    for (uint32_t i = 0; i < n_pr; i++) {
        if (bad2[i].f <= ((bad2[i].p - 1U) >> 1) - 1U) { bad2[i].f += 1U; break; }
    }
    uint32_t c2 = verify_rows(bad2, n_pr);
    free(bad2);
    if (!c2) { fprintf(stderr, "SELF_TEST_FAIL: missed lower-half f+1\n"); free(base); return 1; }
    printf("VIOLATION: planted_fault_2 caught (lower-half f+1 at p=%u)\n", c2);

    /* Fault 3: upper-half non-maximal f replaced with p-1 */
    Row *bad3 = (Row *)malloc((size_t)n_pr * sizeof(Row));
    memcpy(bad3, base, (size_t)n_pr * sizeof(Row));
    for (uint32_t i = 0; i < n_pr; i++) {
        if (bad3[i].f > ((bad3[i].p - 1U) >> 1) && bad3[i].f < bad3[i].p - 1U) { bad3[i].f = bad3[i].p - 1U; break; }
    }
    uint32_t c3 = verify_rows(bad3, n_pr);
    free(bad3);
    if (!c3) { fprintf(stderr, "SELF_TEST_FAIL: missed upper-half f -> p-1\n"); free(base); return 1; }
    printf("VIOLATION: planted_fault_3 caught (upper-half f->p-1 at p=%u)\n", c3);

    free(base);
    printf("CONTROL_OK\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) {
        return run_self_test();
    }
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <table.txt | -> [X_MAX]\n       %s --self-test\n", argv[0], argv[0]);
        return 1;
    }

    FILE *fp = (strcmp(argv[1], "-") == 0) ? stdin : fopen(argv[1], "r");
    if (!fp) { perror("fopen"); return 1; }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    size_t cap = 1400000, n_rows = 0;
    Row *rows = (Row *)malloc(cap * sizeof(Row));
    unsigned long p_in = 0, f_in = 0;
    while (fscanf(fp, "%lu %lu", &p_in, &f_in) == 2) {
        if (n_rows == cap) {
            cap *= 2;
            rows = (Row *)realloc(rows, cap * sizeof(Row));
        }
        rows[n_rows].p = (uint32_t)p_in;
        rows[n_rows].f = (uint32_t)f_in;
        n_rows++;
    }
    if (fp != stdin) fclose(fp);

    if (n_rows == 0) {
        fprintf(stderr, "VIOLATION: empty table\n");
        free(rows);
        return 10;
    }

    uint32_t X_MAX = (argc >= 3) ? (uint32_t)strtoul(argv[2], NULL, 10) : rows[n_rows - 1].p;
    if (X_MAX > 60000000U) {
        fprintf(stderr, "X_MAX=%u exceeds exact IEEE-754 double FMA safety bound 60,000,000\n", X_MAX);
        free(rows);
        return 1;
    }

    uint32_t exp_n = 0;
    uint32_t *exp_ps = gen_odd_primes(X_MAX, &exp_n);
    if (n_rows != (size_t)exp_n) {
        fprintf(stderr, "VIOLATION: row count %zu != expected %u odd primes in [5, %u]\n", n_rows, exp_n, X_MAX);
        free(exp_ps); free(rows);
        return 10;
    }
    for (size_t i = 0; i < n_rows; i++) {
        if (rows[i].p != exp_ps[i]) {
            fprintf(stderr, "VIOLATION: prime mismatch at row %zu: got %u != expected %u\n", i + 1, rows[i].p, exp_ps[i]);
            free(exp_ps); free(rows);
            return 10;
        }
    }
    free(exp_ps);

    uint32_t bad_p = verify_rows(rows, n_rows);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    free(rows);

    if (bad_p != 0U) {
        fprintf(stderr, "VIOLATION: exact f(%u) mismatch\n", bad_p);
        return 10;
    }

    printf("VERIFIED ALL %zu odd primes (5 <= p <= %u; total %zu primes incl. p=2,3) in %.2fs (%d threads, %s)\n",
           n_rows, X_MAX, n_rows + 2, dt, nt,
#ifdef __AVX512F__
           "AVX-512 FMA"
#else
           "scalar"
#endif
    );
    printf("RESULT: PASS\n");
    return 0;
}
