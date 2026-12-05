# XPv4 D=128 on a Hopfield / thermodynamic-oracle lifting

**Exact thermodynamic oracle over 2^20 patterns at D = 128**, with the XPv4
dual AABB/ball page hierarchy and a brute-force FP32 oracle.

Patterns `x_t in R^128`, query `q`, score `s_t = <q,x_t>/sqrt(D)`, energy
`E_t = -s_t`. For inverse temperature `beta`:

```
max_s = max_t s_t
lnZ   = beta*max_s + log sum_t exp(beta(s_t - max_s))
F     = -lnZ / beta
<E>   = sum_t w_t E_t / sum_t w_t          (w_t = exp(beta(s_t - max_s)))
S     = beta(<E> - F)
```

plus the posterior mean `sum w_t x_t / sum w_t`. Keys are indexed into pages
of 256 and chunks of 16; each block stores the float box `[L,U]`, the centroid
`mu` and the exact radius `R = max_t ||x_t-mu||`. Pruning uses

```
UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B ) / sqrt(D)
```

both provably `>= max_t s_t` (Hölder for the box, Cauchy-Schwarz for the ball).
Pages below `m_best - DP` contribute through their mean, chunks below
`m_best - DC` through theirs, the rest are evaluated exactly.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

`SIGMA=0.1 BETA=2`:

```
Build+index: 5032.1 ms (D=128, N=1048576, sigma=0.100, beta=2.00)
Brute force FP32: 316.9 ms  max=11.60703 arg=123643 (needle=123456) F=-14.30179 E=-11.53011 S=5.54336
XPv4: 2.5 ms | hits=1/1 (arg=123643) | cos=1.000000 | dF=0.000000 dE=0.000000 dS=0.000000 | chunks 16/65536 (0.024%)
Bound check (UB >= true max): 0 violations over 69632 blocks
exit 0
```

- **argmax exact**: XPv4 returns the same token as the exhaustive scan (the
  exact needle is not the argmax: a noisy neighbour in its page has a slightly
  higher overlap; both paths agree on `123643`).
- **Thermodynamics**: `F`, `<E>` and `S` agree with the brute-force softmax to
  6 decimals.
- **Bound safety**: 0 violations over 4,096 pages + 65,536 chunks.
- **Pruning**: 0.024% of chunks opened (16 chunks).

## Honest limits

- The bounds are evaluated in exact FP32 real arithmetic. This is the XPv4
  *algebra* (dual bound + hierarchy), not the int8 quantized production kernel.
- `DP`/`DC` are heuristic pruning margins, not a fidelity guarantee. With this
  data the needle page dominates, so the agreement to 6 decimals is easy; lower
  `DP`/`DC` or raise `SIGMA` to stress it.
- One synthetic dataset: page-clustered Gaussian patterns. It is not a claim
  about a trained Hopfield network or a physics ensemble.
- D = 128 is where the ball radius grows; clustering is what keeps the
  hierarchy useful.

## Build and run

Linux or WSL (POSIX):

```bash
gcc -O3 -march=native xp_hopfield_d128.c -o xp_hopfield_d128 -lm
./xp_hopfield_d128                 # DP=2 DC=1 SIGMA=0.1 BETA=2
BETA=5 SIGMA=0.3 DP=1 DC=0.5 ./xp_hopfield_d128
```

or `./run.sh` / `make run`.

## License

MIT.
