## Claim 2 — Three independent evaluation aspects — **CONFIRMED (from data structure)**

**Paper:** the benchmark evaluates videos along three independent aspects — **perceptual quality**, **text–video correspondence**, and **task-specific accuracy** (Sec. 3.2, Table 2).

**Evidence — the released annotations are organized as exactly these three tracks:**

| Aspect | Released file | Signal | Prompt template (verbatim) | Range measured |
|---|---|---|---|---|
| Perceptual quality | `mos1_{train,test}.jsonl` | continuous MOS | *"How is the quality of the video?"* → bad/poor/fair/good/excellent | 17.50 – 82.11 (mean 49.93) |
| Text–video correspondence | `mos2_{train,test}.jsonl` | continuous MOS | *"How would you rate the correspondence of this video and its prompt? prompt: …"* | 19.73 – 76.66 (mean 50.06) |
| Task-specific accuracy | `video_qa_{train,test}.jsonl` | binary yes/no | *"Does the video contain <object>? Answer yes or no."* | labels: 29,681 yes / 28,819 no |

Each aspect has its own annotation file and its own fine-tuned LOVE head (`LOVE-Perception`, `LOVE-Correspondence`, and a QA model). The three tracks are measured and modeled separately — matching the paper's "three independent aspects." The MOS distributions are well-spread (near-symmetric, mean ≈ 50 on a 0–100 scale), and QA labels are near-balanced.

Measured by `analyze_dataset.py` from the released `data.zip`.
