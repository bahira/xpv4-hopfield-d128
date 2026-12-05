/* XPv4 D=128 on a Hopfield / thermodynamic-oracle lifting.
   N=2^20 pattern vectors x_t in R^128; query q. Score s_t = <q,x_t>/sqrt(D),
   energy E_t = -s_t. For inverse temperature beta the oracle returns
       lnZ = beta*max_s + log sum exp(beta(s-max_s))
       F   = -lnZ / beta
       <E> = sum w E / sum w          (w = exp(beta(s-max_s)))
       S   = beta(<E> - F)
   plus the posterior mean sum w x / sum w. The XPv4 page/chunk hierarchy
   prunes with the exact dual bound
       UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]), <Q,mu_B> + |Q| R_B )/sqrt(D)
   both provably >= max_t s_t. Checked against a brute-force FP32 oracle. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define N_TOK (1u << 20)
#define PAGE 256
#define CHUNK 16
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float *K;
static float  Q[D], Qn, inv_sqrt_d, beta = 2.0f;

typedef struct { float L[D], U[D]; float mu[D]; float radius; } Block;
static Block *pages, *chunks;

static inline float dot128(const float *a, const float *b) { float s = 0; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s; }
static inline float exact_score(uint32_t t) { return dot128(Q, K + (size_t)t * D) * inv_sqrt_d; }
static inline float block_mean_score(const Block *b) { return dot128(Q, b->mu) * inv_sqrt_d; }
static inline float block_ub(const Block *b) {
    float box = 0, m = 0;
    for (int d = 0; d < D; d++) { float v = (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; box += v; m += Q[d] * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return (box < ball ? box : ball) * inv_sqrt_d;
}

int main(void) {
    double sigma = 0.1;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    if (getenv("BETA")) beta = (float)atof(getenv("BETA"));
    double dp = 2.0, dc = 1.0;
    if (getenv("DP")) dp = atof(getenv("DP"));
    if (getenv("DC")) dc = atof(getenv("DC"));
    inv_sqrt_d = 1.0f / sqrtf((float)D);

    K = malloc((size_t)N_TOK * D * sizeof(float));
    pages = malloc((size_t)N_PAGES * sizeof(Block));
    chunks = malloc((size_t)N_CHUNKS * sizeof(Block));
    if (!K || !pages || !chunks) { fprintf(stderr, "OOM\n"); return 1; }

    double tb = now_ms();
    for (int d = 0; d < D; d++) Q[d] = nrand();
    Qn = sqrtf(dot128(Q, Q));
    float proto[D];
    for (uint32_t p = 0; p < N_PAGES; p++) {
        for (int d = 0; d < D; d++) proto[d] = 0.3f * nrand();
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = p * PAGE + i;
            for (int d = 0; d < D; d++) K[(size_t)t * D + d] = proto[d] + 0.3f * (float)sigma * nrand();
        }
    }
    uint32_t needle = 123456, np = needle / PAGE;
    for (uint32_t i = 0; i < PAGE; i++) {
        uint32_t t = np * PAGE + i;
        for (int d = 0; d < D; d++) K[(size_t)t * D + d] = Q[d] + 0.3f * (float)sigma * nrand();
    }
    for (int d = 0; d < D; d++) K[(size_t)needle * D + d] = Q[d];

    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        Block *b = &chunks[g]; uint32_t first = g * CHUNK;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = K + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
        for (int d = 0; d < D; d++) b->mu[d] /= CHUNK;
        float r2 = 0;
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        Block *b = &pages[p]; uint32_t first = p * PAGE;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = K + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
        for (int d = 0; d < D; d++) b->mu[d] /= PAGE;
        float r2 = 0;
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    double dtb = now_ms() - tb;

    /* brute force FP32 oracle */
    double t0 = now_ms();
    float mx = -1e30f; uint32_t barg = 0;
    for (uint32_t t = 0; t < N_TOK; t++) { float s = exact_score(t); if (s > mx) { mx = s; barg = t; } }
    double sum = 0.0, esum = 0.0, acc[D]; memset(acc, 0, sizeof(acc));
    for (uint32_t t = 0; t < N_TOK; t++) {
        float s = exact_score(t); double w = exp((double)beta * (double)(s - mx)); sum += w; esum += w * (double)(-s);
        const float *k = K + (size_t)t * D; for (int d = 0; d < D; d++) acc[d] += w * (double)k[d];
    }
    float bf_out[D], bf_F = -mx - (float)log(sum) / beta, bf_E = (float)(esum / sum), bf_S = beta * (bf_E - bf_F);
    for (int d = 0; d < D; d++) bf_out[d] = (float)(acc[d] / sum);
    double dtbf = now_ms() - t0;

    long viol = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); for (uint32_t i = 0; i < PAGE; i++) if (exact_score(p * PAGE + i) > ub + 1e-3f) viol++; }
    for (uint32_t g = 0; g < N_CHUNKS; g++) { float ub = block_ub(&chunks[g]); for (uint32_t i = 0; i < CHUNK; i++) if (exact_score(g * CHUNK + i) > ub + 1e-3f) viol++; }

    /* XPv4 */
    t0 = now_ms();
    typedef struct { float s; uint32_t p; } Cand;
    Cand top[8]; for (int k = 0; k < 8; k++) { top[k].s = -1e30f; top[k].p = 0; }
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); if (ub > top[7].s) { int pos = 7; while (pos > 0 && ub > top[pos - 1].s) { top[pos] = top[pos - 1]; pos--; } top[pos].s = ub; top[pos].p = p; } }
    float m_best = -1e30f; uint32_t arg_best = 0;
    for (int k = 0; k < 8; k++) { uint32_t p = top[k].p; for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = p * PAGE + i; float s = exact_score(t); if (s > m_best) { m_best = s; arg_best = t; } } }
    sum = 0.0; esum = 0.0; memset(acc, 0, sizeof(acc));
    uint64_t ck = 0; float l0max = -1e30f; uint32_t l0arg = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) {
        const Block *b = &pages[p]; float ub = block_ub(b);
        if (ub < m_best - (float)dp) {
            float ms = block_mean_score(b); double w = PAGE * exp((double)beta * (double)(ms - m_best)); sum += w; esum += w * (double)(-ms);
            for (int d = 0; d < D; d++) acc[d] += w * (double)b->mu[d];
            continue;
        }
        for (uint32_t c = 0; c < PAGE / CHUNK; c++) {
            uint32_t g = p * (PAGE / CHUNK) + c; const Block *cb = &chunks[g]; float cub = block_ub(cb);
            if (cub < m_best - (float)dc) {
                float ms = block_mean_score(cb); double w = CHUNK * exp((double)beta * (double)(ms - m_best)); sum += w; esum += w * (double)(-ms);
                for (int d = 0; d < D; d++) acc[d] += w * (double)cb->mu[d];
                continue;
            }
            for (uint32_t i = 0; i < CHUNK; i++) {
                uint32_t t = g * CHUNK + i; float s = exact_score(t); if (i == 0) ck++; if (s > l0max) { l0max = s; l0arg = t; }
                double w = exp((double)beta * (double)(s - m_best)); sum += w; esum += w * (double)(-s);
                const float *k = K + (size_t)t * D; for (int d = 0; d < D; d++) acc[d] += w * (double)k[d];
            }
        }
    }
    float xp_out[D], xp_F = -m_best - (float)log(sum) / beta, xp_E = (float)(esum / sum), xp_S = beta * (xp_E - xp_F);
    for (int d = 0; d < D; d++) xp_out[d] = (float)(acc[d] / sum);
    uint32_t xp_arg = (l0max > m_best) ? l0arg : arg_best;
    double dt_xp = now_ms() - t0;

    double dot = 0, na = 0, nb = 0;
    for (int d = 0; d < D; d++) { dot += (double)xp_out[d] * bf_out[d]; na += (double)xp_out[d] * xp_out[d]; nb += (double)bf_out[d] * bf_out[d]; }
    float cos = (float)(dot / (sqrt(na) * sqrt(nb)));

    printf("Build+index: %.1f ms (D=%d, N=%u, sigma=%.3f, beta=%.2f)\n", dtb, D, N_TOK, sigma, beta);
    printf("Brute force FP32: %.1f ms  max=%.5f arg=%u (needle=%u) F=%.5f E=%.5f S=%.5f\n", dtbf, mx, barg, needle, bf_F, bf_E, bf_S);
    printf("XPv4: %.1f ms | hits=%d/1 (arg=%u) | cos=%.6f | dF=%.6f dE=%.6f dS=%.6f | chunks %llu/%d (%.3f%%)\n",
           dt_xp, xp_arg == barg ? 1 : 0, xp_arg, cos, fabsf(xp_F - bf_F), fabsf(xp_E - bf_E), fabsf(xp_S - bf_S),
           (unsigned long long)ck, N_CHUNKS, 100.0 * (double)ck / N_CHUNKS);
    printf("Bound check (UB >= true max): %ld violations over %d blocks\n", viol, N_PAGES + N_CHUNKS);
    return (viol == 0 && xp_arg == barg) ? 0 : 1;
}
