"""Check every real PI0.5 LoRA layer against an explicit PEFT merge."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from verl.utils.fsdp_utils import get_fsdp_full_state_dict
from verl_vla.models.pi0_torch import PI0TrainableModel
from verl_vla.workers.engine.fsdp.fsdp_utils import apply_fsdp2, merged_native_lora_context

p = argparse.ArgumentParser()
p.add_argument('root', type=Path)
p.add_argument('--candidate', type=Path, required=True)
a = p.parse_args()
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl')
r = a.root
model = PI0TrainableModel.from_pretrained(str(r / 'models/Miical/pi05-base'), torch_dtype=torch.bfloat16,
    adapter_config={'embodiment': 'libero', 'critic': {'enabled': False},
                    'norm_stats_path': str(r / 'runs/data_audit/vla/norm_stats_train_only.json')},
    policy_config_overrides={'n_action_steps': 10}).to(device='cuda', dtype=torch.bfloat16)
model.policy = PeftModel.from_pretrained(model.policy, str(a.candidate / 'lora_adapter'),
                                        is_trainable=False, autocast_adapter_dtype=False)
original, expected = {}, {}
with torch.no_grad():
    for name, layer in model.named_modules():
        if isinstance(layer, LoraLayer):
            key = name + '.base_layer.weight'
            original[key] = layer.base_layer.weight.detach().cpu().clone()
            expected[key] = (layer.base_layer.weight + layer.get_delta_weight('default')).detach().cpu().clone()
config = OmegaConf.create({'wrap_policy': {'transformer_layer_cls_to_wrap':
                                           ['SiglipEncoderLayer', 'GemmaDecoderLayerWithExpert']}})
apply_fsdp2(model, {'reshard_after_forward': True}, config)
with merged_native_lora_context(model):
    merged = get_fsdp_full_state_dict(model, offload_to_cpu=True, rank0_only=True)
    merged = {k: v.clone() for k, v in merged.items() if k in expected}
restored = get_fsdp_full_state_dict(model, offload_to_cpu=True, rank0_only=True)
assert not any(layer.merged for layer in model.modules() if isinstance(layer, LoraLayer))
if dist.get_rank() == 0:
    checks = [{'key': key, 'merged_equal': torch.equal(merged[key], expected[key]),
               'restored_equal': torch.equal(restored[key], original[key]),
               'weight_changed_by_lora': not torch.equal(expected[key], original[key])} for key in expected]
    report = {'passed': all(x['merged_equal'] and x['restored_equal'] for x in checks),
              'lora_layers_checked': len(checks), 'checks': checks,
              'adapter_sha256': hashlib.sha256((a.candidate / 'lora_adapter/adapter_model.safetensors').read_bytes()).hexdigest(),
              'world_size': dist.get_world_size(), 'candidate': str(a.candidate),
              'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    (a.candidate / 'corrected_native_merge_check.json').write_text(json.dumps(report, indent=2))
    assert report['passed'], [x for x in checks if not x['merged_equal'] or not x['restored_equal']]
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}), flush=True)
dist.barrier()
dist.destroy_process_group()
