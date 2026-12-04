"""Rank archived LoRA candidates on held-out episodes using native SFT loss."""
import argparse,json,math,os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from transformers import AutoTokenizer
from peft import PeftModel
from verl_vla.models.pi0_torch import PI0TrainableModel
from verl_vla.utils.dataloader import LeRobotDataLoaderConfig
from verl_vla.utils.dataloader.lerobot import build_lerobot_sft_dataset
from verl_vla.utils.data import dataloader_batch_to_dataproto

p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--candidate',required=True,type=Path)
a=p.parse_args();r=a.root;out=a.candidate/'validation';out.mkdir(parents=True,exist_ok=True)
split=json.loads((r/'runs/data_audit/vla/split.json').read_text())
assert not(set(split['train_episodes'])&set(split['validation_episodes']))
cfg=LeRobotDataLoaderConfig(repo_id='lerobot/libero_spatial_image',root=str(r/'datasets/lerobot/libero_spatial_image'),
 revision='d86c0b94922572b3b657e1d1a3d01f0952ddeb46',episodes=split['validation_episodes'],
 action_delta_steps=10,num_workers=0,cache_videos=False)
ds=build_lerobot_sft_dataset(cfg)
episodes=[int(x) for x in ds.hf_dataset['episode_index']]
windows=[]
for episode in sorted(set(episodes)):
 positions=[i for i,x in enumerate(episodes) if x==episode]
 assert positions==list(range(positions[0],positions[-1]+1))
 start,end=positions[0],positions[-1]+1
 assert end-start>=10
 for index in [start,(start+end-10)//2,end-10]:
  windows.append({'episode':episode,'index':index,'task':int(ds.hf_dataset[index]['task_index'])})
assert len(windows)==3*len(split['validation_episodes'])
protocol={'selection':'minimum mean native SFT flow-matching loss; final test excluded',
 'candidate_steps':[250,500,1000,1500,1860],'windows':windows,'noise_seed_base':20261203,
 'train_episodes':split['train_episodes'],'validation_episodes':split['validation_episodes'],
 'model_dtype':'bfloat16','adapter_evaluation':'merged on GPU using native PEFT merge; same weight precision as rollout','action_horizon':10,'native_padding_mask':True,
 'scope':'3 fixed nonpadding windows per held-out episode; one fixed noise draw per window'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
base=r/'models/Miical/pi05-base'
model=PI0TrainableModel.from_pretrained(str(base),torch_dtype=torch.bfloat16,
 adapter_config={'embodiment':'libero','norm_stats_path':str(r/'runs/data_audit/vla/norm_stats_train_only.json'),
                 'critic':{'enabled':False}},policy_config_overrides={'n_action_steps':10})
model=model.to('cuda')
model.policy=PeftModel.from_pretrained(model.policy,str(a.candidate/'lora_adapter'),is_trainable=False,
 autocast_adapter_dtype=False).merge_and_unload(safe_merge=True)
model.eval()
tokenizer=AutoTokenizer.from_pretrained(str(base),trust_remote_code=True)
rows=[]
with torch.no_grad():
 for j,window in enumerate(windows):
  sample=ds[window['index']]
  assert int(sample['episode_index'])==window['episode']
  batch=dataloader_batch_to_dataproto(default_collate([sample])).to('cuda')
  assert not batch.batch['action_is_pad'].any()
  torch.manual_seed(20261203+j);torch.cuda.manual_seed_all(20261203+j);np.random.seed(20261203+j)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   value=model.sft_loss(obs=batch,tokenizer=tokenizer,actions={'action':batch.batch['action']},
    valids=torch.ones(1,device='cuda'),action_mask=(~batch.batch['action_is_pad'].bool()).float())
  loss=float(value);assert math.isfinite(loss)
  rows.append({**window,'loss':loss,'seed':20261203+j})
  with (out/'per_window.jsonl').open('a') as f:f.write(json.dumps(rows[-1])+'\n')
summary={'complete':True,'candidate':str(a.candidate),'windows':len(rows),'episodes':len(set(episodes)),
 'mean_loss':float(np.mean([x['loss'] for x in rows])),
 'per_task':{str(t):float(np.mean([x['loss'] for x in rows if x['task']==t])) for t in sorted({x['task'] for x in rows})},
 'gpu':torch.cuda.get_device_name(0),'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
