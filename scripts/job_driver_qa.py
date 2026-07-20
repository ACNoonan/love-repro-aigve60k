#!/usr/bin/env python3
"""HF Job driver: reproduce LOVE Claim 4 QA accuracy (paper 78.69%).
Runs the released QA checkpoint (IntMeGroup/LMM4AIGV-QA) through the authors'
train/eval_qa.py on the AIGVE-60K test QA set (video_qa_test.jsonl), computing
yes/no accuracy. Env: HF_TOKEN, N_SUBSET (0=all 9000, default 1500), OUT_REPO.
"""
import os, sys, json, subprocess, glob, zipfile, random, time
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
TOKEN=os.environ["HF_TOKEN"]; N=int(os.environ.get("N_SUBSET","1500"))
OUT_REPO=os.environ.get("OUT_REPO","adamcnoonan/love-repro-aigve60k")
CKPT_REPO=os.environ.get("QA_CKPT","IntMeGroup/LMM4AIGV-QA")
WORK="/work"; os.makedirs(WORK,exist_ok=True); os.chdir(WORK)
def log(*a): print("[qa]",*a,flush=True)
t0=time.time()
subprocess.run(["git","clone","--depth","1","https://github.com/IntMeGroup/LOVE.git","LOVE"],check=True)
repo=os.path.join(WORK,"LOVE")
for f in glob.glob(repo+"/model/*/modeling_internvl_chat.py"):
    s=open(f).read().replace("from pytorchvideo.models.hub import slowfast_r50","slowfast_r50=None")
    s=s.replace('self.evaluator.load_state_dict(torch.load(\'temporal.pth\')["state_dict"], strict=False)','pass')
    open(f,"w").write(s)
open(repo+"/patch/__init__.py","w").write(
    "from .llama_rmsnorm_monkey_patch import replace_llama_rmsnorm_with_fused_rmsnorm\n"
    "from .pad_data_collator import concat_pad_data_collator, pad_data_collator\n"
    "from .train_sampler_patch import replace_train_sampler\n")
ckpt=snapshot_download(CKPT_REPO,token=TOKEN); log("ckpt",f"{time.time()-t0:.0f}s")
data_zip=hf_hub_download("IntMeGroup/AIGVE-60K","data.zip",repo_type="dataset",token=TOKEN)
with zipfile.ZipFile(data_zip) as z: z.extractall(WORK+"/ann")
vids_zip=hf_hub_download("IntMeGroup/AIGVE-60K","test_videos.zip",repo_type="dataset",token=TOKEN)
vdir=WORK+"/videos"; os.makedirs(vdir,exist_ok=True)
with zipfile.ZipFile(vids_zip) as z: z.extractall(vdir)
found=glob.glob(vdir+"/**/Videos300",recursive=True); root=os.path.dirname(found[0]) if found else vdir
ann=WORK+"/ann/data/video_qa_test.jsonl"
rows=[json.loads(l) for l in open(ann) if l.strip()]
import collections; by_model=collections.defaultdict(list)
for r in rows: by_model[r["video"].split("/")[1]].append(r)
random.seed(0)
if N>0:
    per=max(1,N//len(by_model)); subset=[]
    for m,rs in sorted(by_model.items()):
        subset+=[r for r in rs if os.path.exists(os.path.join(root,r["video"]))][:per]
else:
    subset=[r for r in rows if os.path.exists(os.path.join(root,r["video"]))]
subpath=WORK+"/qa_subset.jsonl"; open(subpath,"w").write("\n".join(json.dumps(r) for r in subset)+"\n")
log(f"subset={len(subset)} across {len(by_model)} models")
meta={"qa":{"root":root,"annotation_train":subpath,"annotation_test":subpath,"data_augment":False,"repeat_time":1}}
metap=WORK+"/meta.json"; json.dump(meta,open(metap,"w"))
out=repo+"/out_qa"; os.makedirs(out,exist_ok=True)
csv=out+"/qa.csv"; mtx=out+"/qa_metrics.txt"
env=dict(os.environ,PYTHONPATH=repo,CUDA_VISIBLE_DEVICES="0",LAUNCHER="pytorch",MASTER_PORT="31879",TF_CPP_MIN_LOG_LEVEL="3",TOKENIZERS_PARALLELISM="false")
cmd=["torchrun","--nnodes=1","--node_rank=0","--master_addr=127.0.0.1","--nproc_per_node=1","--master_port=31879",
     "train/eval_qa.py","--model_name_or_path",ckpt,"--conv_style","internlm2-chat","--output_dir",out,
     "--meta_path",metap,"--output_file",csv,"--metrics_file",mtx,"--overwrite_output_dir","True",
     "--force_image_size","448","--max_dynamic_patch","6","--down_sample_ratio","0.5","--drop_path_rate","0.1",
     "--freeze_llm","True","--freeze_mlp","True","--freeze_backbone","True","--vision_select_layer","-1",
     "--dataloader_num_workers","2","--bf16","True","--num_train_epochs","1","--per_device_train_batch_size","1",
     "--gradient_accumulation_steps","1","--max_seq_length","4096","--do_train","True","--grad_checkpoint","True",
     "--group_by_length","True","--dynamic_image_size","True","--use_thumbnail","True","--ps_version","v2","--report_to","none"]
log("launching QA eval ...")
r=subprocess.run(cmd,cwd=repo,env=env); log("exit",r.returncode,f"{time.time()-t0:.0f}s")
if os.path.exists(mtx): log("=== METRICS ==="); print(open(mtx).read(),flush=True)
api=HfApi(token=TOKEN); api.create_repo(OUT_REPO,repo_type="dataset",exist_ok=True)
tag=f"qa_N{len(subset)}"
for fp in [csv,mtx,subpath,metap]:
    if os.path.exists(fp): api.upload_file(path_or_fileobj=fp,repo_id=OUT_REPO,repo_type="dataset",path_in_repo=f"{tag}/"+os.path.basename(fp))
log("uploaded",tag,f"{time.time()-t0:.0f}s"); sys.exit(r.returncode)
