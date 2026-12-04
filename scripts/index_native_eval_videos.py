"""Index native serial/auto-reset videos and verify every accepted episode.

Old videos have no identity sidecars. Their deterministic reset order is rebuilt
from complete video frame counts and action-chunk boundaries. New sidecars give
an independent check of that reconstruction; no policy evaluation is rerun.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import yaml


def index_run(root, chunk_size, require_identity_sidecars=False):
    data = json.loads((root / 'episode_records.json').read_text())
    assert data['complete']
    records = {row['eval_episode_id']: row for row in data['records']}
    assert len(records) == len(data['records']) == data['target_episodes']
    assert data['target_episodes'] == data['benchmark_size']
    cfg = yaml.safe_load((root / 'hydra/.hydra/config.yaml').read_text())
    env = cfg['cluster']['env']['env_worker']
    assert env['auto_reset'] and env['action_execution']['mode'] == 'serial'
    stages = cfg['cluster']['env']['env_loop']['pipeline_stage_num']
    assert cfg['cluster']['resource']['env']['workers_per_node'] == 1
    interpolation = env['action_execution']['interpolation']
    assert not interpolation.get('enable', interpolation.get('enabled', False))
    for row in records.values():
        assert row['chunk_length'] == math.ceil(row['length'] / chunk_size)

    total_slots = stages * env['num_envs']
    assert data['benchmark_size'] % total_slots == 0, 'This audit requires unpadded disjoint stage queues'
    assigned = []
    for stage in range(stages):
        videos = root / f'videos/eval/rank_0/stage_{stage}'
        # LiberoResetStatePlanner._build_process_queue interleaves chunks of
        # envs_per_process across stages; each stage advances independently.
        queue = [base + stage * env['num_envs'] + slot
                 for base in range(0, data['benchmark_size'], total_slots)
                 for slot in range(env['num_envs'])]
        slots = []
        for env_id in range(env['num_envs']):
            files = sorted((videos / f'env_{env_id}').glob('*.mp4'), key=lambda p: int(p.stem))
            assert [int(p.stem) for p in files] == list(range(len(files)))
            rows = []
            for p in files:
                reader = imageio.get_reader(p)
                frames = reader.count_frames()
                reader.close()
                sidecar = json.loads(p.with_suffix('.json').read_text()) if p.with_suffix('.json').exists() else None
                if sidecar:
                    assert sidecar['frames'] == frames
                rows.append({'video': str(p.relative_to(root)), 'frames': frames,
                             'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                             'stage_id': stage, 'env_id': env_id, 'video_counter': int(p.stem), 'sidecar': sidecar})
            assert rows
            slots.append({'rows': rows, 'cursor': 0, 'start_chunk': 0,
                          'eval_episode_id': queue[env_id]})
        next_id = len(slots)
        while any(s['cursor'] < len(s['rows']) for s in slots):
            ends = {i: s['start_chunk'] + math.ceil(s['rows'][s['cursor']]['frames'] / chunk_size)
                    for i, s in enumerate(slots) if s['cursor'] < len(s['rows'])}
            end = min(ends.values())
            # BaseEnv._reset_done_envs uses flatnonzero, i.e. ascending slot order.
            for i in sorted(i for i, finish in ends.items() if finish == end):
                s = slots[i]
                row = s['rows'][s['cursor']]
                row.update(eval_episode_id=s['eval_episode_id'], start_chunk=s['start_chunk'], end_chunk=end)
                if row['sidecar']:
                    assert row['sidecar']['eval_episode_id'] == row['eval_episode_id'], row
                assigned.append(row)
                s.update(cursor=s['cursor'] + 1, start_chunk=end,
                         eval_episode_id=queue[next_id % len(queue)])
                next_id += 1
    accepted = {}
    # Native _collect_trajectory_records traverses each rollout batch, then
    # batch_idx (stage/env slot), then time; it does not sort by finish time.
    interactions = cfg['cluster']['env']['env_loop']['max_interactions']
    native_order = sorted(assigned, key=lambda row: (
        (row['end_chunk'] - 1) // interactions,
        row['stage_id'], row['env_id'], row['end_chunk']))
    for row in native_order:
        eid = row['eval_episode_id']
        row['accepted'] = eid not in accepted
        if row['accepted']:
            rec = records[eid]
            assert row['frames'] == rec['length'], (row, rec)
            row.update(task_id=rec['task_id'], success=rec['success'])
            if row['sidecar']:
                assert row['sidecar']['success'] == rec['success']
                assert row['sidecar']['task_id'] == rec['task_id']
            accepted[eid] = row
    assert set(accepted) == set(records)
    sidecars = sum(row['sidecar'] is not None for row in assigned)
    if require_identity_sidecars:
        assert sidecars == len(assigned), 'A required direct identity sidecar is missing'
    checks = ['native batch/env/time acceptance order verified; all accepted IDs covered once', 'decoded frame count equals recorded episode length']
    if sidecars:
        checks.append('new identity sidecars agree with independently reconstructed reset order')
    result = {'complete': True, 'accepted_videos': len(accepted), 'all_saved_videos': len(assigned),
              'chunk_size': chunk_size, 'pipeline_stages': stages,
              'method': 'Native serial execution: reset after completed action chunk, ascending env slot on ties, sequential eval cursor within the native interleaved per-stage queue.',
              'identity_sidecars_verified': sidecars,
              'identity_scope': 'Direct sidecars plus reconstruction' if sidecars else 'Reconstruction; direct identity sidecars were not recorded for this historical run.',
              'checks': checks,
              'records': sorted(assigned, key=lambda r: (not r['accepted'], r['eval_episode_id'], r['env_id']))}
    (root / 'video_index.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--chunk-size', type=int, required=True)
    p.add_argument('--require-identity-sidecars', action='store_true')
    a = p.parse_args()
    index_run(a.run, a.chunk_size, a.require_identity_sidecars)
