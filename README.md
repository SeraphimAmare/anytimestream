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
2. **A gate that rules out stalls** (`anytimestream/repair.py`), for any flash behaviour, while still allowing
   repairs of unread tokens.

Not new: drafting in RAM and verifying a flash- or disk-resident model (LLMCad, SubSpec, Lever), reading speed
as a deadline (Andes, Etalon, TokenFlow), releasing unverified drafts as a fallback (SLED).

## Results

RESULTS_TABLE

## Reproduce

```bash
python -m pip install torch transformers datasets numpy scipy matplotlib pytest
python -m pytest -q tests                      # guarantee and exactness, random and adversarial timings
sh experiments/repair/run_all.sh               # all GPU experiments (a free Colab T4 is enough)
python experiments/repair/exact.py results/repair/calib_1.5b.json results/repair/exact_1.5b.json
python experiments/repair/figures.py paper/figs
```

| Path | What it is |
|---|---|
| `anytimestream/repair.py`, `analysis.py` | Scheduler simulator and schedulability test |
| `experiments/repair/runtime.py` | Wall-clock runtime with real O_DIRECT disk reads |
| `experiments/repair/calibrate.py`, `overload.py`, `gsm8k.py`, `exact.py` | Experiments in the paper |
| `results/repair/` | Every number in the paper |
| `paper/` | LaTeX source and PDF |

## Earlier version (October 2026)

The first design refined each token before release (`stream.py`, `scheduler.py`, `docs/GUARANTEE.md`,
`experiments/scripts/`, `results/` outside `repair/`). Its guaranteed floor was too weak on a real model
(KL 5 to 8.5 on Qwen2.5-0.5B with only RAM-resident neurons), which is what led to the current design.
The old README is in the git history (commit `0befecd`).
