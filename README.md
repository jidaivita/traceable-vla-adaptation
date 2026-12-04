# Traceable Adaptation and Deployment of Vision-Language-Action Policies

**面向可靠执行的视觉语言动作策略适配与部署一致性**

A fine-tuned VLA is useful only if its learned action updates survive checkpoint export and the deployed policy can be evaluated consistently. This project connects episode-level data preparation, π0.5 LoRA adaptation, FSDP-aware export validation and traced native LIBERO execution.

## Technical contribution

1. **Data and adaptation:** stratify train/validation episodes by task, check numerical trajectories and cross-split duplicates, compute normalization from training episodes, and train native π0.5 LoRA adapters with held-out candidate selection.
2. **Checkpoint correctness:** identify omitted action-layer LoRA deltas in the FSDP export path. Verify every real LoRA layer against explicit PEFT merging, check restoration after temporary merging, and reload the standalone BF16 policy.
3. **Deployment consistency:** isolate policy RNG from environment seeding, record action inputs/outputs and RNG fingerprints, and reconcile native episode records with video completion order.

## Frozen evaluation

| Policy | Successes | Role |
|---|---:|---|
| Project base deployment | 0/80 | Deployment baseline |
| Selected LoRA, first run | 68/80 (85%) | Primary evaluation |
| Same LoRA, repeat | 68/80 (85%) | Repeatability check |

Ten LIBERO-Spatial tasks share eight initial states per task. Both LoRA runs agree in actions, RNG traces and full-frame videos across all ten tasks. The repeated 80 cases are not additional independent scenes. The base score describes this project's deployment setup, not an official π0.5 benchmark score. This does not establish invariance across hardware or training seeds.

## Setup and reading order

The native framework is installed at an exact revision and patched, instead of vendoring an unrelated upstream code tree:

```bash
python scripts/summarize_results.py
python scripts/install_upstream.py --destination /path/to/workspace/repos/verl-vla
```

Follow that pinned checkout's installation instructions for its CUDA/PyTorch/verl dependencies. Obtain `Miical/pi05-base`, LeRobot `libero_spatial_image` revision `d86c0b94922572b3b657e1d1a3d01f0952ddeb46`, and LIBERO assets from their original distributors. Expected layout:

```text
workspace/
  repos/verl-vla/                 # patched native framework
  models/Miical/pi05-base/
  datasets/lerobot/libero_spatial_image/
  runs/data_audit/vla/
  runs/vla/
```

```bash
python scripts/prepare_vla_data.py /path/to/workspace/datasets/lerobot/libero_spatial_image   /path/to/workspace/runs/data_audit/vla
python scripts/run_vla_sft.py /path/to/workspace --phase pilot --gpus 1 --run-name lora-pilot
```

For an archived candidate containing `lora_adapter/` and training `norm_stats.json`, run the real-model merge test before export:

```bash
torchrun --standalone --nproc_per_node=1 scripts/test_pi05_lora_export.py   /path/to/workspace --candidate /path/to/candidate
python scripts/export_vla_adapter.py /path/to/workspace --candidate /path/to/candidate   --output /path/to/workspace/runs/vla/deployment/selected
python scripts/verify_vla_export.py /path/to/workspace --candidate /path/to/candidate   --model /path/to/workspace/runs/vla/deployment/selected --write-manifest
```

`validate_vla_adapter.py` evaluates held-out windows; `select_vla_candidate.py` retains the original frozen study's candidate-selection contract, including its hardware checks. For a new training study, predeclare its candidate set and hardware rather than applying historical selection receipts to different weights. [Evaluation](docs/EVALUATION.md) documents the native rollout inputs.

Large model weights and training data are not included. The contributions are adaptation/export/deployment mechanisms; π0.5, LoRA and the framework remain credited upstream work. See [attribution](THIRD_PARTY_NOTICES.md) and [release scope](docs/RELEASE.md).
