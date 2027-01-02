# Repair before the deadline: model and proofs

## Model

Token t is consumed at its due time `d_t = S + tP` (period P, start-up delay S >= 0, clock starting
when the prompt has been processed). Token 0 comes from the full model's prompt pass.

- **Drafter.** A compressed model resident in RAM produces the next token in at most `m` seconds of
  compute, split into L layer jobs of at most m/L. (After a sweep supplies a token that was not drafted, the
  next draft step takes two tokens in, so m must cover a two-token step.)
- **Verifier.** The full model. A *sweep* over a window of W drafted tokens runs its L layers in order.
  Layer jobs need the layer's weights, which are read from flash into one of K >= 1 RAM slots. Each
  layer job lasts at most `q`; a whole sweep computes for at most `V = v0 + v1(W+1)`.
- **Resources.** One compute unit runs layer jobs of both models; a job is never interrupted, but a
  sweep's job may run between two jobs of a draft step. One flash device serves the verifier only. All
  sweeps read the same weights in the same order, so flash reads ahead into free slots, even before
  the next sweep's window is known.

When a sweep ends at time x, it gives the full model's (greedy) choice at each window position, given
the tokens before it. Walk the window from the oldest position i:

- the choice equals token i: i is **certified** if x <= d_i, otherwise **late-confirmed**;
- it differs and d_i >= x (not consumed): token i is replaced, later drafts are dropped, i is certified;
- it differs and d_i < x (consumed): i is a **deviation**, and the walk goes on, because the next
  choices were already conditioned on the token that was shown.

So each certified token is exactly what the full model would write after the text the reader saw.

## The gate

Let n be the next token without a finished draft and m' <= m the compute its draft still needs. A
sweep job of length at most q may start at time x only if `x + q + m' <= d_n`. When the gate is closed,
the drafter runs. When it is open, sweep jobs whose weights have arrived go first.

**Theorem 1 (no stalls).** If m <= P and m, q are true upper bounds, every token has a value by its
due time, for any flash behaviour, including reads that never return, and for any draft errors.

*Proof.* Invariant: `x + m' <= d_n` at every scheduling point x with a token n left to draft. At x = 0,
n = 1 and m' = m <= P <= d_1. *Draft job:* x and m' change by the same amount or better; when the
draft of n finishes, x <= d_n, so n is on time, and x + m <= d_n + P = d_{n+1}. *Sweep job:* by the
gate, x' + m' <= x + q + m' <= d_n. *Idle:* the runtime waits for flash no later than d_n - m'.
*Repair of token i at x:* it happens only if d_i >= x, so the new value is on time; the next token to
draft is i + 1 with m' = m, and x + m <= d_i + P = d_{i+1}. *Token n supplied by a sweep:* the
invariant gives x <= d_n, and the same step applies. No step uses the flash timing. □

## When is every token certified?

**Lemma 1 (rejections do not depend on the schedule).** While no token has deviated, the verifier
rejects only at positions in R = {i : draft(y_<i) != y_i}, where y is the full model's own output.
*Proof.* Every kept token equals y, so a rejection at i means draft(y_<i) != y_i. (A position in R
is not rejected if the sweep itself supplied that token before it was drafted.) □

So R can be measured offline with one teacher-forced draft pass per response. Describe it by a
**rejection curve** α, nondecreasing, with |R ∩ {1..n}| <= α(n) for all n. (It bounds prefixes of a
response, not every interval as an arrival curve would.) Describe flash by F and J: a sweep reads for at
most F seconds, apart from excesses that add up to at most J over the response.

**Policy used in the analysis.** With v the first uncertified token, a sweep starts when W tokens
from v on are drafted and checks exactly those; the drafter runs ahead to at most v + 2W + 1.

**Theorem 2 (exact streaming).** Assume m <= P, q + m <= WP, and let V = v0 + v1(W+1),

    A = V + max(F + m, (W+1) m)          (cycle without a rejection)
    B = V + F + (W+1) m                  (cycle with a rejection)

If for every token n >= 1

    W m + (n/(W+1) + 1) A + α(n) B + J  <=  S + nP

then every token is certified before it is consumed: the reader sees exactly the full model's text.

*Proof.* Suppose not, and let n be the first token not certified by d_n. Until d_n, all tokens before n
are certified on time, so Lemma 1 applies. *The gate stays open for sweeps:* when a sweep is running or
ready, the next token to draft is at least v + W, and d_v >= x since v is not yet due (v <= n), so
x + q + m <= d_v + WP = d_{v+W}. *Sweep length.* Follow the last job of a sweep back through what it waited
for: a read of this sweep, the previous job of this sweep, or the rest of one draft job. Each read and
each sweep job appears once, and each sweep job waits for at most one draft job of length m/L. So the
sweep lasts at most R + V + m, where R is its reading time. (Reads of later sweeps start only after this
sweep's reads. A read that waits for a free slot waits for a job of this or the previous sweep; the
latter ended before launch.) *Launch to launch.* Without a rejection, v moves by W+1, and the next sweep
needs W+1 more drafts than existed at launch. The compute unit gives the drafter all time not used by
the sweep, so they exist at most V + (W+1)m after launch, and the next launch comes at most
V + max(R + m, (W+1)m) <= A + (R-F)^+ after this one. With a rejection, W new drafts are needed after the
sweep ends: at most R + V + m + Wm <= B + (R-F)^+. *Counting.* The first launch is at most Wm after time 0.
A sweep without rejection certifies W+1 tokens, so n is certified within n/(W+1) + 1 such sweeps plus
at most α(n) sweeps with a rejection. Adding up, n is certified by the left side, which is at most
d_n, a contradiction. □

At the end of the text, windows are cut to the tokens that remain, which only shortens a cycle.

**Theorem 3 (replay test).** Take one response with rejection set R and a window W with m <= P and q + m <= WP.
Let v_1 = 1 and T_1 = Wm. If R has an element in {v_k .. v_k + W - 1}, let i be the smallest and set
v_{k+1} = i + 1, T_{k+1} = T_k + B. Otherwise v_{k+1} = v_k + W + 1 and T_{k+1} = T_k + A. If

    S >= max_k (T_k + V + F + m + J - v_k P)

then every token of this response is certified before it is consumed.

*Proof.* Let n be the first token not certified by d_n. Until d_n Lemma 1 applies, so sweep k checks the window that
starts at v_k. By the cycle bounds above it starts by T_k plus the excess of earlier sweeps, and ends at most F + V + m
plus its own excess later. All excesses add up to at most J. The sweep that covers n ends by
T_k + V + F + m + J <= S + v_k P <= d_n and certifies n, a contradiction. □

**Corollary (conformal start-up delay).** Fix W independently of N calibration responses and let S be the
ceil((N + 1)(1 - delta))-th smallest of their Theorem 3 delays. If a new response is exchangeable with them and the
bounds on compute and flash hold, all its tokens are certified in time with probability at least 1 - delta. The
probability is over calibration and new responses together, not for one given prompt. When it fails, Theorem 1 still
rules out stalls.

**Theorem 4 (replay with measured times).** Let r_k be the reading time of sweep k of a served response, V its longest
sweep compute, and m the larger of its longest draft step and the longest total time one sweep waited for draft jobs.
Replay with T_{k+1} = T_k + V + r_k + (W + 1) m after a rejection and T_k + V + max(r_k + m, (W + 1) m) otherwise. If the
gate's configured values satisfy q + m <= W P and S >= max_k (T_k + V + r_k + m - v_k P), every token is certified in
time. *Proof.* The cycle bounds of Theorem 2 are derived for one sweep at a time from its own reading time, so they
hold with r_k in place of F and J. The rest is the proof of Theorem 3. □

**Corollary (joint guarantee).** With S the ceil((N + 1)(1 - delta))-th smallest Theorem 4 delay of N served responses, a
new response that is exchangeable with them together with its timing is exact with probability at least 1 - delta. No
bound on flash or compute is assumed. The no-stall guarantee of Theorem 1 still needs true compute bounds.

**Corollary (how slow can flash be?).** Let α(n) = b + ρn, treat W as continuous, and let drafting hide behind reading,
F >= Wm. With x = F + v0 + m and c = m + v1, the window that minimises the time per token is
W* = sqrt(x/(ρc)) - 1, and with it the condition of Theorem 2 can be met by a finite S iff

    sqrt(ρx) + sqrt(c)  <=  sqrt(P + m(1 + ρ)),    i.e.   F <= (sqrt(P + m(1+ρ)) - sqrt(c))^2 / ρ - v0 - m

(when the right side of the first form exceeds sqrt(c)).

*Proof.* With w = W + 1, the left side of the condition grows per token by A/w + ρB
= x/w + v1 + ρ(x - m) + ρcw. Its minimum over w is ρx + v1 - ρm + 2 sqrt(ρcx)
= (sqrt(ρx) + sqrt(c))^2 - m(1 + ρ). It must be at most P. □

`max_flash_time` searches integer windows and does not need F >= Wm; the closed form is within 2% of it in
our settings. This is the slowest flash the *test* admits. The test is sufficient, not necessary. Decoding each token
with the streamed full model needs about F <= P; the limit above grows roughly as 1/ρ.

## What is not covered

- Theorem 2 is an assume-guarantee result. α is measured on sample responses, so a new prompt can exceed it.
  Then tokens may be late-confirmed or deviate, but the stream still never stalls (Theorem 1).
- m, q, v0, v1 must be bounds on the device. If a job overruns by x seconds, a token can be late by x.
- Greedy decoding. For sampling, give both models the same Gumbel noise per position; the full model's
  choice is then a deterministic function of prefix and noise. α must then cover the noise too.
- Numerical ties: a window pass and a one-token pass can round differently in half precision.
