"""Launch the framework's native SFT trainer with audited training episodes."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
p.add_argument('--phase',choices=['smoke','pilot','full'],default='smoke')
p.add_argument('--gpus',type=int,default=1)
p.add_argument('--micro-batch-size',type=int,default=1)
p.add_argument('--batch-size',type=int)
p.add_argument('--run-name')
p.add_argument('--save-freq',type=int)
p.add_argument('--keep-checkpoints',type=int,default=2)
p.add_argument('--compose-only',action='store_true')
p.add_argument('--communication',choices=['tcp_compat','local_p2p'],default='tcp_compat')
a=p.parse_args();r=a.root
audit=r/'runs/data_audit/vla'
split=json.loads((audit/'split.json').read_text())
report=json.loads((audit/'numeric_audit.json').read_text())
assert report['numeric_checks_passed'] and not report['cross_split_duplicate_candidates']
assert len(split['train_episodes'])==report['train_episodes']
name=a.run_name or ('lora-'+a.phase)
if not re.fullmatch(r'[a-z0-9_-]+',name):p.error('run-name must be a simple identifier')
out=r/'runs/vla'/name
out.mkdir(parents=True,exist_ok=True)
batch=a.batch_size or (16 if a.phase=='smoke' else 128)
assert batch % (a.micro_batch_size*a.gpus)==0
epochs={'smoke':1,'pilot':5,'full':15}[a.phase]
samples=batch*5 if a.phase=='smoke' else None
local_disabled='0' if a.communication=='local_p2p' else '1'
steps=epochs*((samples or report['train_frames'])//batch)
argv=[sys.executable,'-m','verl_vla.entrypoints.train.sft',
 f'hydra.run.dir={out}/hydra',
 f'cluster.actor_rollout_ref.model.path={r}/models/Miical/pi05-base',
 '+cluster.actor_rollout_ref.model.override_config.n_action_steps=10',
 'cluster.actor_rollout_ref.model.adapter.embodiment=libero',
 f'cluster.actor_rollout_ref.model.adapter.norm_stats_path={audit}/norm_stats_train_only.json',
 'cluster.actor_rollout_ref.model.adapter.critic.enabled=False',
 'cluster.actor_rollout_ref.model.lora.rank=32',
 'cluster.actor_rollout_ref.model.lora.alpha=32',
 'cluster.actor_rollout_ref.model.lora.target_modules=all-linear',
 'cluster.actor_rollout_ref.model.enable_gradient_checkpointing=True',
 f'cluster.actor_rollout_ref.actor.mini_batch_size={batch}',
 f'cluster.actor_rollout_ref.actor.micro_batch_size={a.micro_batch_size}',
 'cluster.actor_rollout_ref.actor.fsdp_config.use_torch_compile=False',
 'cluster.actor_rollout_ref.actor.optim.lr=1e-4',
 'cluster.actor_rollout_ref.actor.optim.weight_decay=1e-5',
 'cluster.actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.05',
 f'cluster.actor_rollout_ref.actor.optim.total_training_steps={steps}',
 f'cluster.resource.model.gpus_per_node={a.gpus}',
 f'cluster.checkpoint.default_local_dir={out}',
 f'cluster.checkpoint.max_actor_ckpt_to_keep={a.keep_checkpoints}',
 'data.repo_id=lerobot/libero_spatial_image',
 f'data.root={r}/datasets/lerobot/libero_spatial_image',
 'data.revision=d86c0b94922572b3b657e1d1a3d01f0952ddeb46',
 'data.episodes='+json.dumps(split['train_episodes'],separators=(',',':')),
 f'data.batch_size={batch}', 'data.num_workers=2', 'data.prefetch_factor=2',
 'data.action_delta_steps=10',
 f'data.samples_per_epoch={samples if samples else "null"}',
 f'trainer.total_epochs={epochs}',
 f'trainer.save_freq={a.save_freq or (5 if a.phase=="smoke" else 100)}',
 'trainer.save_last=True','trainer.project_name=embodied-portfolio',
 f'trainer.experiment_name=pi05_lora_{a.phase}',
 'trainer.logger=[console,tensorboard]',
 f'ray_kwargs.ray_init.num_cpus={6*a.gpus}',
 '+ray_kwargs.ray_init.include_dashboard=False',
 "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE='1'",
 '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SOCKET_IFNAME=lo',
 "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_CUMEM_HOST_ENABLE='0'",
 '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG=INFO',
 f"+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE='{local_disabled}'",
 f"+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE='{local_disabled}'",
 '+ray_kwargs.ray_init._temp_dir=/tmp/ep-sft-'+os.environ.get('SLURM_JOB_ID','compose')]
receipt={'phase':a.phase,'expected_updates':steps,'global_batch':batch,'micro_batch':a.micro_batch_size,
 'gpus':a.gpus,'communication':a.communication,'train_frames':report['train_frames'],'validation_frames':report['validation_frames'],
 'argv':argv,'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
(out/('compose-invocation.json' if a.compose_only else 'invocation.json')).write_text(json.dumps(receipt,indent=2))
if not a.compose_only:
 (out/('invocation-'+os.environ.get('SLURM_JOB_ID','local')+'.json')).write_text(json.dumps(receipt,indent=2))
env=os.environ.copy();env.update(TENSORBOARD_DIR=str(out/'tensorboard'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
# Slurm's wrapper also sets an AMD visibility variable on NVIDIA allocations;
# verl deliberately rejects this ambiguous combination.
env.pop('ROCR_VISIBLE_DEVICES',None)
env.pop('HIP_VISIBLE_DEVICES',None)
env['PYTHONUNBUFFERED']='1'
if a.compose_only:argv+=['--cfg','job']
raise SystemExit(subprocess.run(argv,cwd=r/'repos/verl-vla',env=env).returncode)
