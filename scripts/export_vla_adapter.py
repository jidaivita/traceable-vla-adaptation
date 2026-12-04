"""Merge an archived adapter at training precision and export the native policy."""
import argparse,hashlib,json,os
from pathlib import Path
import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoTokenizer
from verl_vla.models.pi0_torch import PI0TrainableModel

p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--output',type=Path);p.add_argument('--check-only',action='store_true');a=p.parse_args();r=a.root
assert a.check_only or a.output is not None
adapter_sha256=hashlib.sha256((a.candidate/'lora_adapter/adapter_model.safetensors').read_bytes()).hexdigest()
if not a.check_only:
 audit=json.loads((a.candidate/'corrected_native_merge_check.json').read_text())
 assert audit['passed'] and audit['lora_layers_checked']==456
 assert audit['adapter_sha256']==adapter_sha256,'Run the real-model merge audit for this exact selected adapter before export'
base=r/'models/Miical/pi05-base'
model=PI0TrainableModel.from_pretrained(str(base),torch_dtype=torch.bfloat16,
 adapter_config={'embodiment':'libero','norm_stats_path':str(r/'runs/data_audit/vla/norm_stats_train_only.json'),
 'critic':{'enabled':False}},policy_config_overrides={'n_action_steps':10}).to('cuda')
model.policy=PeftModel.from_pretrained(model.policy,str(a.candidate/'lora_adapter'),is_trainable=False,
 autocast_adapter_dtype=False).merge_and_unload(safe_merge=True)
reference=a.candidate/'native_merge_reference.safetensors';checks=[]
if reference.exists():
 saved=load_file(str(reference));state=model.policy.state_dict()
 for key,expected in saved.items():
  actual=state[key].detach().cpu();expected=expected.to(actual.dtype)
  checks.append({'key':key,'equal':torch.equal(actual,expected),'max_absolute_delta':float((actual.float()-expected.float()).abs().max())})
 (a.candidate/'merge_check.json').write_text(json.dumps({'checks':checks,'all_checked_equal':all(x['equal'] for x in checks)},indent=2))
 assert all(x['equal'] for x in checks),'Merged adapter does not match the native export; investigate before deployment'
if not a.check_only:
 assert not a.output.exists(),'Use a new native export path'
 a.output.mkdir(parents=True)
 model.export_policy(str(a.output))
 AutoTokenizer.from_pretrained(str(base),trust_remote_code=True).save_pretrained(str(a.output))
 (a.output/'portfolio_export.json').write_text(json.dumps({'candidate':str(a.candidate),'base':str(base),
  'adapter_sha256':adapter_sha256,
  'precision':'base and LoRA BF16 before native PEFT GPU merge; BF16 native checkpoint export',
  'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'native_format':True},indent=2))
print('VLA_MERGE_CHECK_PASSED' if a.check_only else 'VLA_NATIVE_EXPORT_COMPLETE',flush=True)
