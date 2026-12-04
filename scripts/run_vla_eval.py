"""Evaluate native PI0.5 checkpoints on a fixed LIBERO protocol."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

p=argparse.ArgumentParser();p.add_argument('root',type=Path)
p.add_argument('--model',required=True,type=Path)
p.add_argument('--name',required=True)
p.add_argument('--trials',type=int,default=20)
p.add_argument('--tasks',default='null',help='Hydra list such as [0], or null for all Spatial tasks')
p.add_argument('--chunk',type=int,choices=[5,10],default=10)
p.add_argument('--initial-states-root',type=Path,help='Explicit development library; omitted for the frozen formal protocol')
p.add_argument('--study-root',type=Path,required=True)
p.add_argument('--compose-only',action='store_true')
a=p.parse_args();r=a.root
if not re.fullmatch(r'[a-z0-9_-]+',a.name):p.error('name must be a simple identifier')
out=a.study_root/'runs'/a.name;out.mkdir(parents=True,exist_ok=False)
assert a.trials==8 and a.chunk==10 and a.initial_states_root is not None
tag=hashlib.sha256(a.name.encode()).hexdigest()[:12]
argv=[sys.executable,'-m','verl_vla.entrypoints.eval',
 f'hydra.run.dir={out}/hydra',f'output_dir={out}',
 f'cluster.actor_rollout_ref.model.path={a.model}',
 '+cluster.actor_rollout_ref.model.override_config.n_action_steps=10',
 'cluster.actor_rollout_ref.model.adapter.embodiment=libero',
 f'cluster.actor_rollout_ref.model.adapter.norm_stats_path={a.study_root}/inputs/norm_stats_train_only.json',
 'cluster.actor_rollout_ref.model.adapter.critic.enabled=False',
 f'cluster.actor_rollout_ref.model.adapter.action_chunk_size={a.chunk}',
 '+cluster.actor_rollout_ref.rollout.seed=20261204',
 f'+cluster.actor_rollout_ref.rollout.action_trace_path={out}/action_trace.jsonl',
 'cluster.env.env_worker.simulator.libero.task_suite_name=libero_spatial',
 'cluster.env.env_worker.simulator.libero.seed=42',
 f'cluster.env.env_worker.simulator.libero.task_ids={a.tasks}',
 f'cluster.env.env_worker.simulator.libero.num_trials_per_task={a.trials}',
 'cluster.env.env_worker.simulator.libero.max_episode_steps=256',
 f'cluster.env.env_loop.max_interactions={math.ceil(256/a.chunk)}',
 f'cluster.env.env_worker.recorder.video.root={out}/videos',
 'cluster.resource.model.gpus_per_node=1','cluster.resource.env.device=cpu',
 'cluster.resource.env.workers_per_node=1','cluster.env.env_worker.num_envs=2',
 'cluster.env.env_loop.pipeline_stage_num=2',
 'ray_kwargs.ray_init.runtime_env.env_vars.MUJOCO_GL=osmesa',
 'ray_kwargs.ray_init.num_cpus=6','+ray_kwargs.ray_init.include_dashboard=False',
 '+ray_kwargs.ray_init._temp_dir=/tmp/ee-'+os.environ.get('SLURM_JOB_ID','compose')+'-'+tag,
 f'+ray_kwargs.ray_init.runtime_env.env_vars.PORTFOLIO_EVAL_RECORDS={out}/episode_records.json',
 "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE='1'",
 '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SOCKET_IFNAME=lo',
 "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_CUMEM_HOST_ENABLE='0'",'max_episodes=null']
(out/'invocation.json').write_text(json.dumps({'argv':argv,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
 'action_prediction_horizon':10,'execution_chunk':a.chunk,'max_episode_steps':256,
 'trials_per_task':a.trials,'task_ids':a.tasks,'normalization':'our training episodes only'},indent=2))
receipt=json.loads((out/'invocation.json').read_text())
if a.initial_states_root is not None:
 assert a.initial_states_root.is_dir()
 argv.append(f'+cluster.env.env_worker.simulator.libero.eval_init_states_root={a.initial_states_root}')
 receipt['argv']=argv;receipt['reproduction_initial_states_root']=str(a.initial_states_root)
receipt.update(study='vla_mainline_release_existing_ids0..7',native_source_root=str(r/'repos/verl-vla'),normalization_sha256=hashlib.sha256((a.study_root/'inputs/norm_stats_train_only.json').read_bytes()).hexdigest(),
 environment_seed=42,model_seed=20261204,pipeline_stages=2,envs_per_stage=2,slurm_partition=os.environ.get('SLURM_JOB_PARTITION'),
 cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
if (a.model/'portfolio_export.json').is_file():
 receipt['deployed_model_provenance']=json.loads((a.model/'portfolio_export.json').read_text())
(out/'invocation.json').write_text(json.dumps(receipt,indent=2))
env=os.environ.copy();env.pop('ROCR_VISIBLE_DEVICES',None);env.pop('HIP_VISIBLE_DEVICES',None)
env.update(PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
if a.compose_only:argv+=['--cfg','job']
raise SystemExit(subprocess.run(argv,env=env,cwd=r/'repos/verl-vla').returncode)
