# Native rollout contract

Create a study directory with `inputs/norm_stats_train_only.json` copied from the candidate's training audit. `--initial-states-root` points to the LIBERO `init_files` root containing the `libero_spatial` subdirectory; the frozen protocol uses original IDs 0 through 7. Do not substitute easier initial states.

```bash
python scripts/run_vla_eval.py /path/to/workspace   --model /path/to/workspace/runs/vla/deployment/selected   --name selected_a --trials 8 --tasks null --chunk 10   --study-root /path/to/study --initial-states-root /path/to/LIBERO/libero/libero/init_files
```

The wrapper fixes policy seed 20261204, environment seed 42, two pipeline stages and two environments per stage, a 10-step action chunk and a 256-step horizon. Use a new run name for the repeat. Inspect native terminal outcomes and trace equality; do not select the better repetition. The patched framework is imported from the installation made by `install_upstream.py`.
