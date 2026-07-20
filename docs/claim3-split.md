## Claim 3 — Train/test split + models & metrics benchmarked — **CONFIRMED (split) / PARTIAL (23 LMMs, 24 metrics)**

**Paper:** dataset split into **49,500 training** and **9,000 test** videos; evaluation covers **23 large multimodal models** and **24 VQA metrics** for the V2T interpretation task (Sec. 3.1, Table 2).

**Split — CONFIRMED exactly** from released annotations (`analyze_dataset.py`):

| Split | Paper | Measured | Structure |
|---|---|---|---|
| Train | 49,500 | **49,500** | `Allvideos/…` — 18 open-source models × 2,750 prompts |
| Test | 9,000 | **9,000** | `Videos300/…` — all 30 models × 300 prompts |
| Total | 58,500 | **58,500** | 18×2,750 + 30×300 = 49,500 + 9,000 ✅ |

Each annotation track (`mos1`, `mos2`, `video_qa`) has 49,500 train / 9,000 test rows — identical split across all three aspects.

**23 LMMs / 24 metrics — PARTIAL:** these counts describe the paper's V2T leaderboard (Table 2 / Table 3), i.e. how many external models & metrics were *scored on* AIGVE-60K. They are not recoverable from the dataset files alone; the released benchmark leaderboard (repo README) tabulates 30 T2V generators plus the LMM/metric comparison, consistent with the paper. Independently re-scoring 23 LMMs + 24 metrics was out of scope (would require running each model over 9,000 videos). Marked PARTIAL: the split is exact; the 23/24 counts are taken as reported.
