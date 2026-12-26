# Erdős Problem #1072 — 100%-dual-verified exact $f(p)$ table for every prime $p \le 2 \times 10^7$

> **Scope, up front.** This is a **partial computational result**. Erdős Problem
> [#1072](https://www.erdosproblems.com/1072) is **open** and asks, for
> $f(p) = \min\{m \ge 1 : p \mid m! + 1\}$, whether (i) $f(p) = p - 1$ for infinitely many
> primes $p$, and (ii) $f(p)/p \to 0$ for almost all primes $p$. Nothing asymptotic is proved
> here. What is certified here is a **100%-dual-verified exact table of $f(p)$ for every prime
> $p \le \text{<!-- const:X_MAX -->20000000<!-- /const -->}$** (`<!-- const:N_PRIMES -->1270607<!-- /const -->`
> primes), providing a **new exact extension over $(10^7, 2 \times 10^7]$** (`606,028` new primes
> above $10^7$) together with **100% independent confirmation for all `664,579` primes
> $p \le 10^7$** — **2× beyond** Yi Yu's December 9, 2026 Zenodo record
> (`10.5281/zenodo.25015701`) and `backlands420`'s December 23, 2026 $10^7$ frontier, **20× beyond**
> Bitmatico's $10^6$ table, and **40× beyond** the erdosproblemaday.com $5 \times 10^5$ working
> report — with **100% full cross-verification** across every single prime (not a sample).

## Main results

* **Total primes certified:** `<!-- const:N_PRIMES -->1270607<!-- /const -->` ($p \le \text{<!-- const:X_MAX -->20000000<!-- /const -->}$).
* **Maximal Wilson primes ($f(p) = p - 1$):** `<!-- const:F_EQ_PM1 -->450086<!-- /const -->` (`<!-- const:F_EQ_PM1_PCT -->35.423<!-- /const -->%`).
* **Distribution cutoffs:**
  * $f(p) \le p/8$: `<!-- const:F_LE_P8 -->149878<!-- /const -->`
  * $f(p) \le p/4$: `<!-- const:F_LE_P4 -->281671<!-- /const -->`
  * $f(p) \le p/2$: `<!-- const:F_LE_P2 -->693010<!-- /const -->` (`<!-- const:F_LE_P2_PCT -->54.542<!-- /const -->%`)
  * $f(p) \le 3p/4$: `<!-- const:F_LE_3P4 -->760570<!-- /const -->`
* **Smallest non-maximal endpoint gap $p - f(p)$:**
  * Above $10^6$: `<!-- const:MIN_GAP_GT1M -->91<!-- /const -->` at $p = \text{<!-- const:MIN_GAP_GT1M_P -->1851917<!-- /const -->}$.
  * Above $10^7$: `<!-- const:MIN_GAP_GT10M -->199<!-- /const -->` at $p = \text{<!-- const:MIN_GAP_GT10M_P -->15347741<!-- /const -->}$.
* **Exact baseline reproduction:** 100% exact match with all three published `(p, f(p))` SHA-256
  digests ($10^5$, $5 \times 10^5$ erdosproblemaday.com working report; $10^6$ Bitmatico Zenodo
  `25578344`) and all six cumulative rows of `backlands420` through $10^7$.

## Algorithm & 100% dual independent verification

By Wilson's theorem $(p - 1)! \equiv -1 \pmod p$, the reflection identity
$$(p - 1 - k)! \equiv -1 \pmod p \iff k! \equiv (-1)^k \pmod p$$
lets us determine exact $f(p)$ by sweeping only the lower half $1 \le k \le (p - 1)/2$.
Two architecturally independent 32-wide AVX-512 C11 engines computed every single odd prime
$5 \le p \le 2 \times 10^7$ and agreed **byte-for-byte** (dual 64-bit hash
`<!-- const:HASH_AB -->88a1d23fc8776050<!-- /const -->`):

1. **Implementation A (`fac_a.c`):** 4-pipeline 8-lane AVX-512 **integer Montgomery
   multiplication** ($R = 2^{32}$, Newton inverse $-p^{-1} \bmod 2^{32}$), byte sieve.
2. **Implementation B (`fac_b.c`):** 4-pipeline 8-lane AVX-512 **exact IEEE-754 binary64 FMA
   Barrett reduction** ($a \cdot k - \lfloor a k \cdot \text{inv}_p \rfloor p$, exact since
   $a \cdot k < p^2/2 < 2 \times 10^{14} < 2^{53}$), independent bit-packed odd-only sieve.
3. **Pure-Python `verify.py` (< 5 s, stdlib only):** verifies compressed & uncompressed SHA-256
   digests, prime completeness across all `<!-- const:N_PRIMES -->1270607<!-- /const -->` primes, all
   three published SHA-256 prefix digests, all six `backlands420` baselines through $10^7$,
   `<!-- const:SMALL_CHECKED -->1227<!-- /const -->` full from-scratch exact modular-factorial
   checks ($p \le 10^4$), `<!-- const:HIGH_CHECKED -->25<!-- /const -->` direct exact witnesses
   above $10^7$, and a 6-case planted-fault `--self-test`.

### Artifact SHA-256 digest

* `results/f_table_2e7.txt.gz`: `<!-- const:TABLE_GZ_SHA256 -->e4360e22bd5d3d3c0ca15cad652907468026289a96f0845b57aa2c4f2d7dbc00<!-- /const -->`

## Verify

### 1. Instant integrity, prime completeness, baseline, and witness verification (`< 5 s`)

Python 3.9+ standard library only:

```sh
./verify.sh                     # full verification + 6-case planted-fault self-test
python3 verify.py               # digests, prime completeness, baselines, exact witnesses
python3 verify.py --self-test   # 6 planted faults rejected (exit 10 + VIOLATION:), control CONTROL_OK
```

### 2. Full 100%-exact replay of every prime $p \le 2 \times 10^7$ (`verify_full.c` or `fac_a.c`/`fac_b.c`)

To mechanically re-certify **every single one of the `1,270,607` primes** (zero sampling), `verify_full.c` checks exact 1-to-1 prime completeness against an independent odd sieve, verifies $k! \not\equiv -1 \pmod p$ for $1 \le k < f(p)$ and $f(p)! \equiv -1 \pmod p$ on all `693,009` lower-half primes ($f(p) \le (p-1)/2$, sorted by $f(p)$ for zero-waste batching), and verifies $k! \not\equiv -1 \pmod p$ plus the exact Wilson reflection witness on all `577,596` upper-half primes. It uses 32-wide AVX-512 FMA Barrett reduction when available and falls back cleanly to portable 64-bit integer arithmetic on non-AVX-512 CPUs:

```sh
# Build standalone full-range verifier (AVX-512 when supported, portable scalar fallback otherwise)
gcc -O3 -march=native -std=gnu11 -Wall -Wextra -fopenmp verify_full.c -lm -o verify_full

# Planted-fault self-test (< 0.1 s: catches lower-half f-1, lower-half f+1, upper-half f->p-1)
./verify_full --self-test

# Full exact verification of all 1,270,607 primes p <= 20,000,000
# Measured wall time: 336.78 s on 4 CPU threads (AVX-512 FMA); scales linearly with OpenMP threads
gzip -dc results/f_table_2e7.txt.gz | ./verify_full - 20000000

# Independent full from-scratch recomputation via Engine A (451.44 s on 4 threads) and exact diff
gcc -O3 -march=native -std=gnu11 -Wall -Wextra -fopenmp fac_a.c -lm -o fac_a
./fac_a 20000000 /tmp/fac_a_2e7.txt && awk '{print $1, $2}' /tmp/fac_a_2e7.txt | diff -u <(gzip -dc results/f_table_2e7.txt.gz) -
```

## Prior work and credits

* **Yi Yu (Zenodo record [`10.5281/zenodo.25015701`](https://doi.org/10.5281/zenodo.25015701), 2026-12-09):**
  exact $f(p)$ values for all primes $p \le 10^7$ (`664,579` primes; independently confirmed here,
  with $(10^7, 2 \times 10^7]$ representing the new extension).
* `backlands420` (`backlands420/erdos-1072-f-values-1e7`, 2026-12-23): exact $f(p)$ for all
  primes $p \le 10^7$ (all 6 cumulative rows reproduced identically here).
* Bitmatico (erdosproblemaday.com `hs8nb3`, Zenodo `25578344`, 2026-12-23): exact table for
  $p \le 10^6$ and analytic lower bound via Lai's Lemma 2.7.
* erdosproblemaday.com working report `/report/1072` (July 2026): Wilson-reflection reduction
  and exact table for $p \le 5 \times 10^5$.
* OEIS [A073944](https://oeis.org/A073944), [A072937](https://oeis.org/A072937), and
  [A154554](https://oeis.org/A154554).

## Licence

MIT (see `LICENCE`).
