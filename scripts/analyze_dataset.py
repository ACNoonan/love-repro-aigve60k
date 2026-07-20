"""Verify AIGVE-60K dataset-composition claims (LOVE paper, claims 1,2,3,6)
from the released metadata (data.zip + prompt_video3050.jsonl + questions_AIGV.xlsx).
Outputs a JSON summary and prints a claim-by-claim verdict table.
"""
import json, os, collections, sys

DATA = "data_meta/data_unzipped/data"
OUT = {}

def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def model_of(video_path):
    # e.g. "Allvideos/Allegro/00001.mp4" -> "Allegro"
    parts = video_path.split("/")
    return parts[1] if len(parts) >= 2 else parts[0]

files = {
    "mos1_train": "mos1_train.jsonl",   # perceptual quality
    "mos1_test":  "mos1_test.jsonl",
    "mos2_train": "mos2_train.jsonl",   # text-video correspondence
    "mos2_test":  "mos2_test.jsonl",
    "qa_train":   "video_qa_train.jsonl",
    "qa_test":    "video_qa_test.jsonl",
}
data = {k: load_jsonl(os.path.join(DATA, v)) for k, v in files.items()}
counts = {k: len(v) for k, v in data.items()}
OUT["record_counts"] = counts

# ---- Claim 3: train/test split sizes ----
train_videos = {r["video"] for r in data["mos1_train"]}
test_videos  = {r["video"] for r in data["mos1_test"]}
all_videos   = train_videos | test_videos
OUT["train_unique_videos"] = len(train_videos)
OUT["test_unique_videos"]  = len(test_videos)
OUT["total_unique_videos"] = len(all_videos)

# ---- Claim 1: 30 T2V models ----
models_train = sorted({model_of(r["video"]) for r in data["mos1_train"]})
models_test  = sorted({model_of(r["video"]) for r in data["mos1_test"]})
models_all   = sorted(set(models_train) | set(models_test))
OUT["n_models_train"] = len(models_train)
OUT["n_models_test"]  = len(models_test)
OUT["n_models_all"]   = len(models_all)
OUT["models"] = models_all

# ---- Claim 1: MOS count (120K) = perceptual + correspondence MOS ----
n_mos = counts["mos1_train"]+counts["mos1_test"]+counts["mos2_train"]+counts["mos2_test"]
OUT["total_MOS_annotations"] = n_mos
# ---- Claim 1: QA pairs (60K) ----
OUT["total_QA_pairs"] = counts["qa_train"]+counts["qa_test"]

# ---- Claim 1: 3050 prompts ----
prompts = load_jsonl("data_meta/prompt_video3050.jsonl")
OUT["n_prompts"] = len(prompts)
prompt_tags = collections.Counter(p.get("tag","?") for p in prompts)
OUT["prompt_tags"] = dict(prompt_tags)
OUT["n_prompt_tags"] = len(prompt_tags)

# ---- Claim 2 / mos values sanity (three aspects) ----
def stat(vals):
    vals = [v for v in vals if isinstance(v,(int,float))]
    return {"n":len(vals),"min":round(min(vals),2),"max":round(max(vals),2),
            "mean":round(sum(vals)/len(vals),2)}
OUT["mos1_perceptual_stats"] = stat([r["mos"] for r in data["mos1_train"]]+[r["mos"] for r in data["mos1_test"]])
OUT["mos2_correspondence_stats"] = stat([r["mos"] for r in data["mos2_train"]]+[r["mos"] for r in data["mos2_test"]])
# QA labels are binary yes/no (mos field 0/1)
qa_labels = collections.Counter(r["mos"] for r in data["qa_train"]+data["qa_test"])
OUT["qa_label_distribution"] = dict(qa_labels)

# videos per model
vpm = collections.Counter(model_of(r["video"]) for r in data["mos1_train"]+data["mos1_test"])
OUT["videos_per_model"] = dict(sorted(vpm.items()))

print(json.dumps(OUT, indent=2))
with open("outputs/dataset_composition.json","w") as f:
    json.dump(OUT, f, indent=2)
