#!/usr/bin/env python3
"""HF Job driver: reproduce LOVE Claim 5 (Table 4, zero-shot correspondence).
Run the released LOVE-Correspondence 9B checkpoint (trained on AIGVE-60K) on an
EXTERNAL text-to-video benchmark WITHOUT fine-tuning, and correlate its predicted
correspondence score with the benchmark's human MOS. Uses the authors' own
stage2_eval_AIGV.py unchanged.

Env:
  HF_TOKEN
  BENCH     t2vqa (default) | aigvqa
  N_SUBSET  videos to evaluate; 0 = all (default 1500)
  OUT_REPO  results dataset repo
"""
import os, sys, json, subprocess, glob, zipfile, random, time
from huggingface_hub import HfApi, snapshot_download, hf_hub_download

TOKEN   = os.environ["HF_TOKEN"]
BENCH   = os.environ.get("BENCH", "t2vqa")
N       = int(os.environ.get("N_SUBSET", "1500"))
OUT_REPO= os.environ.get("OUT_REPO", "adamcnoonan/love-repro-aigve60k")
CKPT_REPO = "IntMeGroup/LOVE-Corrrespondence"   # Table 4 = correspondence, zero-shot
WORK = "/work"; os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
def log(*a): print("[zs]", *a, flush=True)
t0=time.time()

# 1. clone + patch repo (same fixes as the AIGVE-60K harness) -------------
subprocess.run(["git","clone","--depth","1","https://github.com/IntMeGroup/LOVE.git","LOVE"], check=True)
repo=os.path.join(WORK,"LOVE")
for f in glob.glob(repo+"/model/*/modeling_internvl_chat.py"):
    s=open(f).read().replace("from pytorchvideo.models.hub import slowfast_r50","slowfast_r50=None")
    s=s.replace('self.evaluator.load_state_dict(torch.load(\'temporal.pth\')["state_dict"], strict=False)',
                'pass  # skip temporal.pth init')
    open(f,"w").write(s)
open(repo+"/patch/__init__.py","w").write(
    "from .llama_rmsnorm_monkey_patch import replace_llama_rmsnorm_with_fused_rmsnorm\n"
    "from .pad_data_collator import concat_pad_data_collator, pad_data_collator\n"
    "from .train_sampler_patch import replace_train_sampler\n")
log("patched", f"{time.time()-t0:.0f}s")

# 2. checkpoint -----------------------------------------------------------
ckpt=snapshot_download(CKPT_REPO, token=TOKEN)
log("ckpt", f"{time.time()-t0:.0f}s")

# 3. external benchmark: labels + videos ----------------------------------
CORR_Q="How would you rate the correspondence of this video and its prompt? prompt: "
GPT_A ="The correspondence of the video and its prompt is good."
def build_rows_t2vqa():
    import csv
    lab=hf_hub_download("benbrahimsalaheddine777/T2VQA-DB-videos","t2vqa_db_labels.csv",repo_type="dataset",token=TOKEN)
    vz =hf_hub_download("benbrahimsalaheddine777/T2VQA-DB-videos","T2VQA-DB.zip",repo_type="dataset",token=TOKEN)
    vdir=WORK+"/vids"; os.makedirs(vdir,exist_ok=True)
    with zipfile.ZipFile(vz) as z: z.extractall(vdir)
    # map basename(no ext) -> relative path
    idx={}
    for p in glob.glob(vdir+"/**/*.mp4",recursive=True)+glob.glob(vdir+"/**/*.avi",recursive=True)+glob.glob(vdir+"/**/*.webm",recursive=True):
        idx[os.path.splitext(os.path.basename(p))[0]]=os.path.relpath(p,vdir)
    rows=[]
    for r in csv.DictReader(open(lab)):
        vid=r["video_id"]; rel=idx.get(vid) or idx.get(vid.split("_")[0])
        if rel: rows.append({"video":rel,"mos":float(r["mos"]),"prompt":r["prompt"]})
    return vdir, rows
def build_rows_aigvqa():
    import pandas as pd
    vz=hf_hub_download("IntMeGroup/AIGVQA","MOS_Videos.zip",repo_type="dataset",token=TOKEN)
    mx=hf_hub_download("IntMeGroup/AIGVQA","mos.xlsx",repo_type="dataset",token=TOKEN)
    pt=hf_hub_download("IntMeGroup/AIGVQA","MOS_prompt.txt",repo_type="dataset",token=TOKEN)
    vdir=WORK+"/vids"; os.makedirs(vdir,exist_ok=True)
    with zipfile.ZipFile(vz) as z: z.extractall(vdir)
    m=pd.read_excel(mx,header=None)           # col0=video, cols1..4 = 4 MOS dims
    prompts=[l.rstrip("\n") for l in open(pt)]
    idx={}
    for p in glob.glob(vdir+"/**/*.mp4",recursive=True):
        idx[os.path.relpath(p,vdir)]=p
    rows=[]
    for _,row in m.iterrows():
        vpath=str(row[0])
        # prompt index: videos are grouped; MOS_prompt.txt is per-prompt. Use modulo mapping if lengths differ.
        if vpath in idx or os.path.exists(os.path.join(vdir,vpath)):
            rows.append({"video":vpath,"mos":float(row[3]),"mos_all":[float(row[i]) for i in range(1,5)],"prompt":""})
    return vdir, rows

root, rows = (build_rows_t2vqa() if BENCH=="t2vqa" else build_rows_aigvqa())
log(f"{BENCH}: {len(rows)} labeled videos with existing files")
random.seed(0); random.shuffle(rows)
subset = rows if N<=0 else rows[:N]
def to_conv(r):
    return {"video":r["video"],"mos":r["mos"],
            "conversations":[{"from":"human","value":CORR_Q+r.get("prompt","")},
                             {"from":"gpt","value":GPT_A}]}
subpath=WORK+f"/{BENCH}_subset.jsonl"
open(subpath,"w").write("\n".join(json.dumps(to_conv(r)) for r in subset)+"\n")
# keep the full mos table for aigvqa multi-column analysis
if BENCH=="aigvqa":
    open(WORK+"/aigvqa_mos_all.jsonl","w").write("\n".join(json.dumps({"video":r["video"],"mos_all":r["mos_all"]}) for r in subset)+"\n")
log(f"subset={len(subset)}")

# 4. meta + run -----------------------------------------------------------
meta={"bench":{"root":root,"annotation_train":subpath,"annotation_test":subpath,"data_augment":False,"repeat_time":1}}
metap=WORK+"/meta.json"; json.dump(meta,open(metap,"w"))
out=repo+f"/out_{BENCH}"; os.makedirs(out,exist_ok=True)
csv_out=out+f"/{BENCH}.csv"; mtx=out+f"/{BENCH}_metrics.txt"
env=dict(os.environ, PYTHONPATH=repo, CUDA_VISIBLE_DEVICES="0", LAUNCHER="pytorch",
         MASTER_PORT="31878", TF_CPP_MIN_LOG_LEVEL="3", TOKENIZERS_PARALLELISM="false")
cmd=["torchrun","--nnodes=1","--node_rank=0","--master_addr=127.0.0.1","--nproc_per_node=1",
     "--master_port=31878","train/stage2_eval_AIGV.py","--model_name_or_path",ckpt,
     "--conv_style","internlm2-chat","--output_dir",out,"--meta_path",metap,
     "--output_file",csv_out,"--metrics_file",mtx,"--overwrite_output_dir","True",
     "--force_image_size","448","--max_dynamic_patch","6","--down_sample_ratio","0.5",
     "--drop_path_rate","0.1","--freeze_llm","True","--freeze_mlp","True","--freeze_backbone","True",
     "--vision_select_layer","-1","--dataloader_num_workers","2","--bf16","True",
     "--num_train_epochs","1","--per_device_train_batch_size","1","--gradient_accumulation_steps","1",
     "--max_seq_length","4096","--do_train","True","--grad_checkpoint","True","--group_by_length","True",
     "--dynamic_image_size","True","--use_thumbnail","True","--ps_version","v2","--report_to","none"]
log("launching eval ...")
r=subprocess.run(cmd,cwd=repo,env=env)
log("exit",r.returncode,f"{time.time()-t0:.0f}s")

# 5. cross-check + upload -------------------------------------------------
if os.path.exists(mtx):
    log("=== METRICS ==="); print(open(mtx).read(),flush=True)
if os.path.exists(csv_out):
    import pandas as pd
    from scipy.stats import spearmanr, pearsonr
    df=pd.read_csv(csv_out)
    if {"mos","pred_score"}.issubset(df.columns):
        log(f"CROSS-CHECK n={len(df)} SRCC={spearmanr(df['mos'],df['pred_score']).correlation:.4f} PLCC={pearsonr(df['mos'],df['pred_score'])[0]:.4f}")
        # aigvqa: correlate pred vs all 4 MOS columns to identify correspondence dim
        if BENCH=="aigvqa" and os.path.exists(WORK+"/aigvqa_mos_all.jsonl"):
            allm={json.loads(l)["video"]:json.loads(l)["mos_all"] for l in open(WORK+"/aigvqa_mos_all.jsonl")}
            pred={r2["video_name"]:r2["pred_score"] for _,r2 in df.iterrows()} if "video_name" in df.columns else {}
            if pred:
                keys=[k for k in pred if k in allm]
                for dim in range(4):
                    xs=[pred[k] for k in keys]; ys=[allm[k][dim] for k in keys]
                    log(f"  AIGVQA MOS col{dim+1}: SRCC={spearmanr(xs,ys).correlation:.4f}")
api=HfApi(token=TOKEN); api.create_repo(OUT_REPO,repo_type="dataset",exist_ok=True)
tag=f"zeroshot_{BENCH}_N{len(subset)}"
for fp in [csv_out,mtx,subpath,metap,WORK+"/aigvqa_mos_all.jsonl"]:
    if os.path.exists(fp):
        api.upload_file(path_or_fileobj=fp,repo_id=OUT_REPO,repo_type="dataset",path_in_repo=f"{tag}/"+os.path.basename(fp))
log("uploaded",tag,f"{time.time()-t0:.0f}s")
sys.exit(r.returncode)
