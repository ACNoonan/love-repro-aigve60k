# Claim 5 — Zero-shot cross-dataset generalization (Table 4)

**Paper (Table 4):** LOVE generalizes zero-shot to video-quality benchmarks beyond
AIGVE-60K — reported SRCC e.g. FETV 0.724, LGVQ 0.602, AIGVQA-DB 0.552,
GenAI-Bench 0.682, **T2VQA-DB 0.363**.

**Verdict: ✅ REPRODUCED on T2VQA-DB (near-exact).** The other four Table-4 benchmarks
were not run — for lack of clean released alignment labels, not because the mechanism
failed.

---

## Result

Ran the released **`IntMeGroup/LOVE-Corrrespondence`** 9B checkpoint — trained on
AIGVE-60K — **zero-shot** on the external **T2VQA-DB** benchmark, with no fine-tuning,
and correlated its predicted correspondence score against T2VQA-DB's human MOS.
1× A100-80GB, n=1,500. Harness: [`scripts/job_driver_zeroshot.py`](../scripts/job_driver_zeroshot.py)
(same repo and eval as Claim 4; builds a correspondence prompt from T2VQA-DB's
`(video_id, prompt, mos)` labels).

| Benchmark | n | Repro SRCC | Repro KRCC | Paper SRCC | Paper KRCC | Δ SRCC |
|---|---|---|---|---|---|---|
| **T2VQA-DB** | 1,500 | **0.3577** | **0.2470** | 0.363 | 0.252 | **−0.005** |

**Near-exact.** SRCC 0.3577 vs the paper's 0.363 and KRCC 0.2470 vs 0.252 — both within
0.005. This confirms the paper's zero-shot data point with the real model on real
external videos: LOVE's correspondence score transfers to T2VQA-DB at the (modest) level
reported. T2VQA-DB is a quality-dominated MOS, so a low-but-real ~0.36 correlation is
what you would expect, and it reproduces cleanly.

This result also does useful work for [Claim 4](claim4-love-metric.md): the same
checkpoint that *fails* to reproduce Table 2's in-domain correspondence number (0.649 vs
0.747) *does* reproduce this out-of-domain one almost exactly. The checkpoint and the
harness are behaving correctly — which is what points the in-domain gap at checkpoint
identity rather than at the pipeline.

GPU Job: `6a58ce2785d9643ce16d635d`. Result CSV + metrics: `zeroshot_t2vqa_N1500/` in
[`adamcnoonan/love-repro-aigve60k`](https://huggingface.co/datasets/adamcnoonan/love-repro-aigve60k).

---

## Why only T2VQA-DB (1 of 5 Table-4 benchmarks)

The other four don't ship a clean per-video alignment MOS that can be loaded:

| Benchmark | Blocker |
|---|---|
| FETV (`lyx97/FETV`) | Ships prompts + YouTube URLs; the manual alignment scores aren't in the release (figures only) |
| GenAI-Bench | Pairwise preference votes — no per-video MOS |
| AIGVQA-DB | Four unlabeled MOS columns *and* no recoverable video→prompt map (sequential filenames) |
| LGVQ | Not found on the Hub |

T2VQA-DB is the one benchmark with an unambiguous `(video, prompt, MOS)` table, making
it the clean, defensible anchor. The same harness closes the remaining four given each
benchmark's alignment labels.

---

## Verdict

Reproduced for T2VQA-DB (SRCC 0.358 vs 0.363, near-exact). The remaining four Table-4
benchmarks are untested here — a data-availability limitation, not a negative result.
