#!/usr/bin/env python3
"""HF Job driver: reproduce LOVE Claim 4 (Table 2 SRCC/PLCC) by running the
authors' released LOVE checkpoint through their own stage2_eval_AIGV.py eval on
the AIGVE-60K test set (or a stratified subset). Uploads results to a dataset repo.

Env:
  HF_TOKEN   (via --secrets HF_TOKEN)
  ASPECT     mos1 (perceptual quality, default) | mos2 (correspondence)
  N_SUBSET   videos to evaluate; 0 = full 9000 test set (default 30 = 1/model)
  OUT_REPO   dataset repo to upload results (default adamcnoonan/love-repro-aigve60k)
"""
import os, sys, json, subprocess, glob, zipfile, random, time
from huggingface_hub import HfApi, snapshot_download, hf_hub_download

TOKEN   = os.environ["HF_TOKEN"]
ASPECT  = os.environ.get("ASPECT", "mos1")
N       = int(os.environ.get("N_SUBSET", "30"))
OUT_REPO= os.environ.get("OUT_REPO", "adamcnoonan/love-repro-aigve60k")
CKPT_REPO = "IntMeGroup/LOVE-Perception" if ASPECT == "mos1" else "IntMeGroup/LOVE-Corrrespondence"
WORK = "/work"; os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
def log(*a): print("[driver]", *a, flush=True)

t0=time.time()
# 1. clone repo -----------------------------------------------------------
subprocess.run(["git","clone","--depth","1","https://github.com/IntMeGroup/LOVE.git","LOVE"], check=True)
repo=os.path.join(WORK,"LOVE")

# 2. patch: stub the (unused) pytorchvideo import + trim patch/__init__ to
#    the 3 symbols the eval actually uses (drops flash_attn monkey-patches).
for f in glob.glob(repo+"/model/*/modeling_internvl_chat.py"):
    s=open(f).read().replace("from pytorchvideo.models.hub import slowfast_r50","slowfast_r50=None  # stubbed (unused)")
    # temporal.pth is a FAST-VQA init loaded strict=False; it is NOT shipped and is
    # overwritten by the checkpoint's evaluator.* weights via from_pretrained. Skip it.
    s=s.replace('self.evaluator.load_state_dict(torch.load(\'temporal.pth\')["state_dict"], strict=False)',
                'pass  # skip temporal.pth init (overwritten by checkpoint)')
    open(f,"w").write(s)
open(repo+"/patch/__init__.py","w").write(
    "from .llama_rmsnorm_monkey_patch import replace_llama_rmsnorm_with_fused_rmsnorm\n"
    "from .pad_data_collator import concat_pad_data_collator, pad_data_collator\n"
    "from .train_sampler_patch import replace_train_sampler\n")
log("patched repo", f"{time.time()-t0:.0f}s")

# 3. checkpoint -----------------------------------------------------------
ckpt=snapshot_download(CKPT_REPO, token=TOKEN)
log("ckpt", ckpt, f"{time.time()-t0:.0f}s")

# 4. annotations + test videos -------------------------------------------
data_zip=hf_hub_download("IntMeGroup/AIGVE-60K","data.zip",repo_type="dataset",token=TOKEN)
with zipfile.ZipFile(data_zip) as z: z.extractall(WORK+"/ann")
vids_zip=hf_hub_download("IntMeGroup/AIGVE-60K","test_videos.zip",repo_type="dataset",token=TOKEN)
vdir=WORK+"/videos"; os.makedirs(vdir,exist_ok=True)
with zipfile.ZipFile(vids_zip) as z: z.extractall(vdir)
found=glob.glob(vdir+"/**/Videos300",recursive=True)
root=os.path.dirname(found[0]) if found else vdir
log("video root", root, f"{time.time()-t0:.0f}s")

# 5. build stratified subset (existing files only) ------------------------
ann=WORK+f"/ann/data/{ASPECT}_test.jsonl"
rows=[json.loads(l) for l in open(ann) if l.strip()]
by_model={}
for r in rows: by_model.setdefault(r["video"].split("/")[1],[]).append(r)
random.seed(0)
if N>0:
    per=max(1,N//len(by_model))
    subset=[]
    for m,rs in sorted(by_model.items()):
        subset+= [r for r in rs if os.path.exists(os.path.join(root,r["video"]))][:per]
else:
    subset=[r for r in rows if os.path.exists(os.path.join(root,r["video"]))]
subpath=WORK+f"/{ASPECT}_test_subset.jsonl"
open(subpath,"w").write("\n".join(json.dumps(r) for r in subset)+"\n")
log(f"subset={len(subset)} across {len(by_model)} models (of {len(rows)} test rows)")

# 6. meta json ------------------------------------------------------------
meta={"aigve":{"root":root,"annotation_train":subpath,"annotation_test":subpath,
               "data_augment":False,"repeat_time":1}}
metap=WORK+"/meta.json"; json.dump(meta,open(metap,"w"))

# 7. run the authors' eval verbatim (torchrun, single GPU) ----------------
out=repo+f"/out_{ASPECT}"; os.makedirs(out,exist_ok=True)
csv=out+f"/{ASPECT}.csv"; mtx=out+f"/{ASPECT}_metrics.txt"
env=dict(os.environ, PYTHONPATH=repo, CUDA_VISIBLE_DEVICES="0", LAUNCHER="pytorch",
         MASTER_PORT="31877", TF_CPP_MIN_LOG_LEVEL="3", TOKENIZERS_PARALLELISM="false")
cmd=["torchrun","--nnodes=1","--node_rank=0","--master_addr=127.0.0.1",
     "--nproc_per_node=1","--master_port=31877","train/stage2_eval_AIGV.py",
     "--model_name_or_path",ckpt,"--conv_style","internlm2-chat","--output_dir",out,
     "--meta_path",metap,"--output_file",csv,"--metrics_file",mtx,
     "--overwrite_output_dir","True","--force_image_size","448","--max_dynamic_patch","6",
     "--down_sample_ratio","0.5","--drop_path_rate","0.1","--freeze_llm","True",
     "--freeze_mlp","True","--freeze_backbone","True","--vision_select_layer","-1",
     "--dataloader_num_workers","2","--bf16","True","--num_train_epochs","1",
     "--per_device_train_batch_size","1","--gradient_accumulation_steps","1",
     "--max_seq_length","4096","--do_train","True","--grad_checkpoint","True",
     "--group_by_length","True","--dynamic_image_size","True","--use_thumbnail","True",
     "--ps_version","v2","--report_to","none"]
log("launching eval ...")
r=subprocess.run(cmd,cwd=repo,env=env)
log("eval exit code", r.returncode, f"{time.time()-t0:.0f}s")

# 8. cross-check + upload -------------------------------------------------
if os.path.exists(mtx):
    log("=== METRICS FILE ==="); print(open(mtx).read(), flush=True)
if os.path.exists(csv):
    import pandas as pd
    from scipy.stats import spearmanr, pearsonr
    df=pd.read_csv(csv)
    # stage2 eval csv columns: video_name, mos, pred_score
    if {"mos","pred_score"}.issubset(df.columns):
        s=spearmanr(df["mos"],df["pred_score"]).correlation
        p=pearsonr(df["mos"],df["pred_score"])[0]
        log(f"CROSS-CHECK n={len(df)} SRCC={s:.4f} PLCC={p:.4f}")

api=HfApi(token=TOKEN)
api.create_repo(OUT_REPO,repo_type="dataset",exist_ok=True)
tag=f"run_{ASPECT}_N{len(subset)}"
for fp in [csv,mtx,subpath,metap]:
    if os.path.exists(fp):
        api.upload_file(path_or_fileobj=fp,repo_id=OUT_REPO,repo_type="dataset",
                        path_in_repo=f"{tag}/"+os.path.basename(fp))
log("uploaded to", OUT_REPO, tag, f"total {time.time()-t0:.0f}s")
sys.exit(r.returncode)
