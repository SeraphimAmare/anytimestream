# AnytimeStream

**Repair before the deadline: stall-free decoding of flash-resident language models.**
Undergraduate research by Seraphim Amare at George Mason University, with Prof. Shuochao Yao.
It builds on the lab's LeanStream (MobiCom 2026) and on Yao et al.'s real-time DNNs as imprecise
computations.

People read generated text at a steady pace, so a token only has to be ready, and correct, when the
person reaches it. Phones cannot hold a full LLM in RAM and must stream weights from flash, which is slow
and uneven. AnytimeStream splits the work in two:

- **draft (always on time):** a compressed copy of the model in RAM writes ahead of the reader
- **verify and repair (as time allows):** the full model, streamed from flash, checks a window of drafts per
  pass and replaces the first wrong token, if the reader has not reached it yet

The paper is in [`paper/main.pdf`](paper/main.pdf); model and proofs are in [`docs/REPAIR.md`](docs/REPAIR.md).

## What is new, and what is not

1. **A schedulability test for exact text** (`anytimestream/analysis.py`). Where the draft errs does not depend
   on timing, so errors can be measured offline as a *rejection curve*. With a bound on flash reads, the test
   certifies that every token is verified before it is read, and gives the start-up delay and window.
2. **A short start-up delay with a statistical guarantee** (`trace_startup`, `conformal_startup`). Replaying the sweeps
   of recorded responses gives a sharper test, and conformal calibration turns it into a delay with which a new response
   is exact with a chosen probability, for example 90%.
3. **The same guarantee without worst-case times** (`measured_startup`). Replaying each served response with its own
   measured times and calibrating text and timing together needs no bound on flash or compute.
4. **A gate that rules out stalls** (`anytimestream/repair.py`), for any flash behaviour, while still allowing
   repairs of unread tokens.

Not new: drafting in RAM and verifying a flash- or disk-resident model (LLMCad, SubSpec, Lever), reading speed
as a deadline (Andes, Etalon, TokenFlow), releasing unverified drafts as a fallback (SLED).

## Results

**Real disk reads, tokens due in real time** (Qwen2.5-1.5B, 5 tokens per second, Colab T4, 6 prompts x 160 tokens per row).
"Hold" shows a token only once it is verified.

| Draft | Disk | Hold: pauses per response | AnytimeStream: pauses | Verified before read | Differs from full model |
|---|---|---|---|---|---|
| 4 bit | quiet | 3.8 s | 0 | 88% | 1.6% |
| 4 bit | interference | 9.3 s | 0 | 76% | 3.2% |
| 3 bit | quiet | 16.9 s | 0 | 64% | 7.8% |
| 3 bit | interference | 31.6 s | 0 | 45% | 12.8% |

**Settings chosen by the schedulability test:** all 16 responses (0.5B and 1.5B models) were verified token by token
before their due times. The price is a start-up delay of 6.8 s (0.5B) and 30.2 s (1.5B).

**Shorter start-up delay, trace-driven** (responses of up to 256 tokens, same settings as above, 1,000 random splits):

| Method | 0.5B | 1.5B |
|---|---|---|
| Worst-case curve | 8.2 s | 51.4 s |
| Replay, worst known response | 2.3 s | 25.2 s |
| Conformal, 90% target | 1.6 s (covers 92.1%) | 12.5 s (covers 90.2%) |

**Shorter start-up delay, on the GPU prototype** (40 new prompts per model, 90% target, calibrated in the same run):

| Model | Worst-case curve | Delay used | Exact responses | Stalls |
|---|---|---|---|---|
| 0.5B | 3.1 s | 1.0 s | 40 / 40 | 0 |
| 1.5B | 30.4 s | 7.1 s | 40 / 40 | 0 |

The timing bounds were measured before serving and were exceeded under load (19% and 16% of sweep reads, and the slowest
draft step of every response), so this shows that the method has slack, not that the guarantee was met. With bounds
set to the slowest times seen while serving, the same procedure would ask for 4.1 s and 20.0 s.

**Without worst-case times** (Theorem 4, second analysis of the same run, 90% target). Each calibration response is
replayed with the read and compute times it really saw, so text and timing are calibrated together:

| Times used | 0.5B | 1.5B |
|---|---|---|
| Slowest of the whole run | 2.9 s (covers 90.3%) | 20.1 s (covers 90.5%) |
| Measured, per response | 0.6 s (covers 90.3%) | 4.7 s (covers 90.4%) |

These two delays have not been served live. The replay predicts the exact number of sweeps of all 80 responses.

**Test vs simulation:** never wrong on held-out responses, and it admits 47 to 79% of the flash slowdown that works in
simulation. **Overload:** repairing beats refining each token before release up to about 4 periods per sweep, is on par
at 8 to 16, and loses at 32.

**Draft error rates** (4 bit / 3 bit): 6.7% / 14.4% for 0.5B, 4.8% / 10.5% for 1.5B, 6.1% / 43.6% for 3B. Simple rounding
breaks down at 3 bits on the 3B model.

Caveats: cloud GPU and disk, not a phone; compute bounds are measured, and 5 to 7% of layer jobs exceeded them; simple
round-to-nearest drafts; few prompts. See the paper's limitations section.

## Reproduce

```bash
python -m pip install torch transformers datasets numpy scipy matplotlib pytest
python -m pytest -q tests                      # guarantee and exactness, random and adversarial timings
sh experiments/repair/run_all.sh               # all GPU experiments (a free Colab T4 is enough)
python experiments/repair/exact.py results/repair/calib_1.5b.json results/repair/exact_1.5b.json
python experiments/repair/conformal.py results/repair/conformal.json
sh experiments/repair/run_conformal.sh         # needs a GPU; about 70 minutes on a T4
python experiments/repair/joint.py results/repair/joint.json
python experiments/repair/paper_numbers.py
python experiments/repair/figures.py paper/figs
```

| Path | What it is |
|---|---|
| `anytimestream/repair.py`, `analysis.py` | Scheduler simulator and schedulability test |
| `experiments/repair/runtime.py` | Wall-clock runtime with real O_DIRECT disk reads |
| `experiments/repair/calibrate.py`, `overload.py`, `conformal.py`, `exact.py` | Experiments in the paper |
| `results/repair/` | Every number in the paper |
| `paper/` | LaTeX source and PDF |

## Earlier version (October 2026)

The first design refined each token before release (`stream.py`, `scheduler.py`, `docs/GUARANTEE.md`,
`experiments/scripts/`, `results/` outside `repair/`). Its guaranteed floor was too weak on a real model
(KL 5 to 8.5 on Qwen2.5-0.5B with only RAM-resident neurons), which is what led to the current design.
The old README is in the git history (commit `a24be9d`).
