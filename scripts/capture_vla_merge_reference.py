"""Keep a small exact native-export reference before rolling checkpoint deletion."""
import json,shutil,sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

r=Path(sys.argv[1]);run=r/'runs/vla/lora-pilot-g1-r2'
step=int((run/'latest_checkpointed_iteration.txt').read_text());source=run/f'global_step_{step}'/'actor'
out=run/f'merge-reference-{step}';out.mkdir(exist_ok=True)
shutil.copytree(source/'lora_adapter',out/'lora_adapter',dirs_exist_ok=True)
native=source/'huggingface';index=json.loads((native/'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
keys=sorted(k for k in index if k.startswith(('action_in_proj.','action_out_proj.')))
keys+=sorted(k for k in index if k.endswith('self_attn.q_proj.weight'))[:4]
keys+=sorted(k for k in index if k.endswith('gate_proj.weight'))[:4]
assert len(keys)>=10
tensors={}
for key in keys:
 with safe_open(str(native/index[key]),framework='pt') as file:tensors[key]=file.get_tensor(key).clone()
save_file(tensors,str(out/'native_merge_reference.safetensors'))
(out/'native_merge_reference.json').write_text(json.dumps({'training_step':step,'source':str(native),'keys':keys,
 'scope':'representative native merged action and transformer weights; not an all-parameter equivalence proof'},indent=2))
print(out,flush=True)
