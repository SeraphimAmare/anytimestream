# Repair before the deadline: model and proofs

## Model

Token t is consumed at its due time `d_t = S + tP` (period P, start-up delay S >= 0, clock starting
when the prompt has been processed). Token 0 comes from the full model's prompt pass.

- **Drafter.** A compressed model resident in RAM produces the next token in at most `m` seconds.
- **Verifier.** The full model. A *sweep* over a window of W drafted tokens runs its L layers in order.
  Layer jobs need the layer's weights, which are read from flash into one of K RAM slots. Each layer
  job is non-preemptive and lasts at most `q`; a whole sweep computes for at most `v0 + v1(W+1)`.
- **Resources.** One compute unit shared by both; one flash device used by the verifier only. All
  sweeps read the same weights in the same order, so flash reads ahead into free slots, even before the
  next sweep's window is known.

When a sweep ends at time x, it gives the full model's (greedy) choice at each window position, given
the tokens before it. Walk the window from the oldest position i:

- the choice equals token i: i is **certified** if x <= d_i, otherwise **late-confirmed**;
- it differs and d_i >= x (not consumed): token i is replaced, later drafts are dropped, i is certified;
- it differs and d_i < x (consumed): i is a **deviation**, and the walk goes on, because the next
  choices were already conditioned on the token that was shown.

So each certified token is exactly what the full model would write after the text the reader saw.

## The gate

Let n be the next token not drafted yet. A layer job of length at most q may start at time x only if
`x + q + m <= d_n`. If a job is not allowed, or there is none, the drafter may run. It must run when
the gate has closed.

**Theorem 1 (no stalls).** If m <= P, every token has a value by its due time, for any flash
behaviour, including reads that never return, and for any draft errors.

*Proof.* We keep the invariant `x + m <= d_n` at every scheduling point x with a token n left to
draft. At x = 0, n = 1 and m <= P <= d_1. *Draft:* it ends at x' <= x + m <= d_n, on time, and
x' + m <= d_n + m <= d_{n+1}. *Layer job:* the gate gives x' + m <= x + q + m <= d_n. *Idle:* the
runtime wakes no later than d_n - m. *Repair of token i at x:* it happens only if d_i >= x; the
replacement is available at x <= d_i, and the next token to draft is i + 1, with
x + m <= d_i + P = d_{i+1}. No step uses the flash timing. □

Tokens that are ready stay ready, except those dropped by a repair, which the last case covers.

## When is every token certified?

**Lemma 1 (rejections do not depend on the schedule).** While no token has deviated, the verifier
rejects exactly at the positions R = {i : draft(y_<i) != y_i}, where y is the full model's own output.
*Proof.* Every kept token equals y, so a rejection at i compares draft(y_<i) with y_i. □

So R can be measured offline with one teacher-forced draft pass per response. Describe it by a
**rejection curve** α: |R ∩ {1..n}| <= α(n) for all n. Describe flash by a **read curve**: any k
consecutive sweeps need at most kF + J seconds of reading.

**Policy used in the analysis.** With v the first uncertified token, a sweep starts when W tokens
from v on are drafted and checks exactly those; the drafter runs ahead to at most v + 2W.

**Theorem 2 (exact streaming).** Let G = F + v0 + v1(W+1). If for every n

    (n/(W+1) + 1 + α(n)) G + J + m (n + 2W(1 + α(n)))  <=  S + nP

then every token is certified before it is consumed: the reader sees exactly the full model's text.

*Proof.* Suppose not, and let n be the first token not certified by d_n. Up to d_n, Lemma 1 applies
to tokens before n. (i) *Work conservation.* While token n is uncertified, either the compute unit is
busy or flash is reading a layer that the current sweep needs: if the needed layer is in RAM, the
layer job runs, or the gate is closed and a draft runs; if a sweep is waiting for its window, a draft
runs. (ii) *Sweeps.* A sweep without rejection certifies W+1 tokens (the W drafts and the full model's
own next token), so certifying token n takes at most n/(W+1) + 1 + α(n) sweeps. (iii) *Drafts.* Each
drafted token is certified, dropped by a rejection (at most 2W per rejection), or outstanding (at most
2W), so there are at most n + 2W(1 + α(n)). Adding reading, sweep compute and drafting, token n is
certified by the left-hand side, which is at most S + nP = d_n, a contradiction. □

(In (iii), the closed gate never forces drafts past v + 2W while tokens are certified on time: then
d_v >= x, so the gate at token v + 2W is open as soon as q + m <= 2WP.)

**Corollary (how slow can flash be?).** Let α(n) <= b + ρn, a = m + v1 - 2ρm and c = 2m + v1. The
window that minimises the time per token is W* = sqrt((F + v0)/(ρc)) - 1, and with it the condition
holds for a large enough S iff

    F  <=  (sqrt(P - a + c) - sqrt(c))^2 / ρ  -  v0.

*Proof.* The left side grows per token by (1/(W+1) + ρ)G + (1 + 2ρW)m. With w = W + 1 and x = F + v0
this is ρx + a + x/w + ρcw, whose minimum over w is ρx + a + 2 sqrt(ρxc) = (sqrt(ρx) + sqrt(c))^2 + a - c.
Setting it to at most P and solving for x gives the claim. □

Decoding each token with the streamed full model needs about F <= P. The limit above scales as 1/ρ:
halving the draft's error rate doubles the flash time that can be hidden from the reader.

## What is not covered

- Theorem 2 is an assume-guarantee result. A response whose errors or reads exceed the curves may contain
  late-confirmed or deviating tokens. It still never stalls (Theorem 1).
- m, q and v0, v1 must be bounds on the device. If a job overruns by x seconds, a token can be late by x.
- Greedy decoding. For sampling, give both models the same Gumbel noise per position; the full model's
  choice is then a deterministic function of prefix and noise, and all statements carry over.
- Numerical ties: a window pass and a one-token pass can round differently in half precision.
