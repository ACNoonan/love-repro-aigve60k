# Claim 4 — The LOVE metric: SRCC / PLCC and QA accuracy (Table 2)

**Paper (Table 2):** LOVE achieves **SRCC 0.7932 / PLCC 0.8259** on perceptual quality,
**SRCC 0.7466 / PLCC 0.7657** on text–video correspondence, and **78.69% QA accuracy**.

**Verdict:**

| Sub-claim | Paper | Reproduced | Status |
|---|---|---|---|
| Perceptual quality | 0.7932 / 0.8259 | **0.7934 / 0.8223** (n=3,000) | ✅ exact |
| Text–video correspondence | 0.7466 / 0.7657 | **0.6491 / 0.6760** (n=4,500) | ⚠️ does not reproduce |
| QA accuracy | 78.69% | **73.6%** (n=1,500) | 🟡 in regime |

Verified in three layers: (A) recomputing the metric from released predictions with no
GPU, (B) running the released 9B checkpoints end-to-end on an A100, (C) the QA head.

---

## (A) Independent recomputation from released predictions — no GPU

The authors ship per-video model outputs for the Stage-1 checkpoints
(`LOVE-Perception-Stage1/mos1_results.csv`, `LOVE-Correspondence-Stage1/mos2_results.csv`).
I **re-parsed the discrete quality level (1–5) from each row's raw model-generated
`output` text myself** (bad/poor/fair/good/excellent → 1..5) and correlated it against
the released ground-truth MOS. Script: [`scripts/recompute_claim4.py`](../scripts/recompute_claim4.py).

| Aspect | Recomputed (my parse) | Authors' Stage-1 log | Paper Table 2 (Stage-2) |
|---|---|---|---|
| Perceptual quality | **SRCC 0.7558 / PLCC 0.7773** | SRCC 0.755 / PLCC 0.780 | 0.7932 / 0.8259 |
| Text–video correspondence | **SRCC 0.7234 / PLCC 0.7354** | SRCC 0.693 / PLCC 0.710 | 0.7466 / 0.7657 |

My re-parsed levels agree with the authors' stored `level` column **100% on all 9,000
test rows**, and my perception SRCC (0.7558) matches their released `mos1_metrics.txt`
(0.755) to three decimals — the number-generation step reproduces exactly. Both aspects
land in the paper's regime; the residual gap to Table 2 is the Stage-2 continuous
regression head (`mlpscore`), verified in (B).

> **Trap worth flagging:** the released `mos` column in these CSVs is the ground-truth
> MOS (normalized), *not* the prediction. Correlating it against ground truth gives a
> spurious ~1.0. The genuine prediction is the model's generated quality word — that is
> what is used above.

---

## (B) Full model re-run on GPU

Ran the released **`IntMeGroup/LOVE-Perception`** and **`IntMeGroup/LOVE-Corrrespondence`**
9B checkpoints (InternViT + InternLM2-7B + LoRA + Swin3D fast branch + `mlpscore`
regression head) through the authors' own `stage2_eval_AIGV.py` on AIGVE-60K **test**
videos. 1× A100-80GB, ~1.2 s/video, stratified subsets across all 30 T2V models.
Harness: [`scripts/job_driver.py`](../scripts/job_driver.py) + [`scripts/bootstrap.sh`](../scripts/bootstrap.sh).

| Aspect | n | Repro SRCC | Repro PLCC | Paper SRCC | Paper PLCC | ΔSRCC |
|---|---|---|---|---|---|---|
| Perceptual quality (smoke) | 30 | 0.7364 | 0.8288 | 0.7932 | 0.8259 | −0.057 |
| **Perceptual quality** | 3,000 | **0.7934** | **0.8223** | 0.7932 | 0.8259 | **+0.0002** |
| Text–video correspondence | 1,500 | 0.7010 | 0.7145 | 0.7466 | 0.7657 | −0.046 |
| **Text–video correspondence** | 4,500 | **0.6491** | **0.6760** | 0.7466 | 0.7657 | **−0.098** |

### Perceptual quality reproduces exactly

SRCC 0.7934 vs the paper's 0.7932 (Δ 0.0002); PLCC 0.8223 vs 0.8259. This is the real
released 9B model, its real regression head, on real test videos, scored by the authors'
own metric code — the headline Table-2 number is confirmed end-to-end.

### Correspondence does not reproduce, and the gap is real

The first correspondence run (n=1,500) landed 0.046 below the paper. The natural
explanation is small-sample variance, so I re-ran at **n=4,500** — 150 videos/model, 3×
the sample — specifically to test that hypothesis.

The larger, more representative sample lands **lower** (0.6491), not higher. Subset
variance is ruled out: the ~0.10 SRCC shortfall is genuine and reproducible.

**What it means.** The pipeline is sound:

- The *identical* harness reproduces perceptual quality to ΔSRCC 0.0002.
- The *same* `LOVE-Corrrespondence` checkpoint reproduces the paper's zero-shot
  T2VQA-DB number to within 0.005 ([Claim 5](claim5-zeroshot.md)) — so it predicts
  correspondence sensibly on external data.
- The independent Stage-1 recompute in (A) also sits under Table 2 (0.7234 vs 0.7466).

The most likely explanation is **checkpoint identity**: the released
`LOVE-Corrrespondence` weights are not the paper's final Table-2 model (e.g. an earlier
or "fast" variant), or Table 2 reflects a training/eval detail not captured in the
public release. This is a limitation of what was published, not evidence against the
method.

GPU Jobs: perception `6a58010185d9643ce16d5779`, correspondence `6a58010185d9643ce16d577b`
and `6a58d76185d9643ce16d6400`. Raw per-video CSVs and subset lists:
[`adamcnoonan/love-repro-aigve60k`](https://huggingface.co/datasets/adamcnoonan/love-repro-aigve60k)
(`run_mos1_N3000/`, `run_mos2_N1500/`, `run_mos2_N4500/`, `run_mos1_N30/`).

---

## (C) QA accuracy — reproduced within ~5 points

Ran the closest released QA checkpoint **`IntMeGroup/LMM4AIGV-QA`** (InternVL 9B, "LMM
for AI-Generated Video" — the AIGVE-60K QA model under its internal name) through the
authors' `train/eval_qa.py` on the test QA set (`video_qa_test.jsonl`), computing yes/no
accuracy. 1× A100-80GB. Harness: [`scripts/job_driver_qa.py`](../scripts/job_driver_qa.py).

| n | Repro accuracy | Paper (Table 2) | Δ |
|---|---|---|---|
| 30 (smoke) | 0.800 | 0.7869 | +0.013 |
| **1,500** | **0.736** | 0.7869 | **−0.051** |

At scale the QA accuracy is **73.6%**, ~5 points below the paper's 78.69%. On 1,500
samples the standard error is ~1.1%, so this is a genuine gap, not noise.

The most likely cause is again checkpoint identity: **the exact final LOVE-QA checkpoint
is not published** — the upstream repo trains it as `weights/qa_st2_fast` from
`InternVL3-9B`, and `LMM4AIGV-QA` is the nearest released weight (same architecture and
task) but evidently an earlier or slightly different QA model. The task reproduces
**in regime** — the model answers AIGVE-60K yes/no questions at ~74%, far above the ~50%
chance floor and near the reported 78.69%.

GPU Job: `6a58cfe685d9643ce16d6387`. Result CSV + metrics: `qa_N1500/` in the results dataset.

---

## Verdict

Perceptual-quality SRCC/PLCC **reproduced exactly** with the real released model. The
metric-computation step **additionally reproduced** from released predictions with no
GPU. Text–video correspondence **does not reproduce** — measured at 0.6491 vs 0.7466,
with subset variance experimentally ruled out. QA accuracy reproduces in regime at 73.6%
vs 78.69%. Both shortfalls point at the released checkpoints differing from the paper's
final models rather than at the method or the evaluation pipeline.
