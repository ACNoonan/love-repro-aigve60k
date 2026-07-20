"""Independent recomputation of Claim 4 correlations (LOVE, Table 2) from the
authors' RELEASED per-video model outputs, WITHOUT re-running the 9B model
(HF GPU Jobs blocked by payment).

Released CSVs (LOVE-*-Stage1/mos{1,2}_results.csv) columns:
  video_name, answer(GT text), output(model text), mos(GT MOS 0-1), level(pred 1-5)

The genuine prediction is the discrete quality LEVEL the model generated in its
`output` text. To be maximally independent we RE-PARSE the level from the raw
`output` text ourselves (same bad/poor/fair/good/excellent -> 1..5 rule as the
repo) and correlate it against the ground-truth MOS. We compare to the authors'
own Stage-1 metrics.txt (perception SRCC 0.755 / PLCC 0.780; correspondence
SRCC 0.693 / PLCC 0.710) and to paper Table 2 final Stage-2 (0.793/0.826,
0.747/0.766).
"""
import json, csv, re
from scipy.stats import spearmanr, pearsonr, kendalltau

ORDER = ["bad","poor","fair","good","excellent"]  # 1..5
def parse_level(text):
    t = text.lower()
    for i,w in enumerate(ORDER,1):
        if w in t:
            return i
    return 0

def load_pred(path):
    rows=[]
    with open(path) as f:
        for row in csv.DictReader(f):
            if not row.get("video_name"): continue
            rows.append(row)
    return rows

def evaluate(path, name, authors_srcc, authors_plcc, paper_srcc, paper_plcc):
    rows = load_pred(path)
    gt=[]; pred_reparsed=[]; pred_theirlevel=[]
    used=0
    for r in rows:
        lvl = parse_level(r["output"])          # OUR independent parse
        if lvl==0:      # unparseable model output -> skip (matches level 0 edge)
            continue
        try:
            gtmos=float(r["mos"]); theirs=float(r["level"])
        except (ValueError,TypeError):
            continue
        gt.append(gtmos); pred_reparsed.append(lvl); pred_theirlevel.append(theirs); used+=1
    srcc=spearmanr(gt,pred_reparsed).correlation
    plcc=pearsonr(gt,pred_reparsed)[0]
    krcc=kendalltau(gt,pred_reparsed).correlation
    # sanity: our reparse vs their stored level
    agree=sum(1 for a,b in zip(pred_reparsed,pred_theirlevel) if a==b)/len(pred_reparsed)
    print(f"\n== {name} ==")
    print(f"  rows={len(rows)} used={used}  (our-reparse vs their 'level' agreement: {agree*100:.2f}%)")
    print(f"  RECOMPUTED  SRCC {srcc:.4f}  PLCC {plcc:.4f}  KRCC {krcc:.4f}")
    print(f"  authors' Stage-1 metrics.txt: SRCC {authors_srcc}  PLCC {authors_plcc}")
    print(f"  paper Table 2 (final Stage-2): SRCC {paper_srcc}  PLCC {paper_plcc}")
    return {"name":name,"rows":len(rows),"used":used,"reparse_agreement":round(agree,4),
            "recomputed_SRCC":round(srcc,4),"recomputed_PLCC":round(plcc,4),"recomputed_KRCC":round(krcc,4),
            "authors_stage1_SRCC":authors_srcc,"authors_stage1_PLCC":authors_plcc,
            "paper_stage2_SRCC":paper_srcc,"paper_stage2_PLCC":paper_plcc}

out=[]
out.append(evaluate("ref_metrics/mos1_results.csv",
    "Perceptual quality", 0.755, 0.780, 0.7932, 0.8259))
out.append(evaluate("ref_metrics_corr/mos2_results.csv",
    "Text-video correspondence", 0.693, 0.710, 0.7466, 0.7657))

import os; os.makedirs("outputs",exist_ok=True)
with open("outputs/claim4_recompute.json","w") as f:
    json.dump(out,f,indent=2)
print("\nSaved outputs/claim4_recompute.json")
