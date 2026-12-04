"""Audit the actual LeRobot numeric data and isolate train/validation episodes."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def stats(values):
    values=np.asarray(values,dtype=np.float64)
    return {'min':values.min(0).tolist(),'max':values.max(0).tolist(),
            'mean':values.mean(0).tolist(),'std':np.maximum(values.std(0),1e-6).tolist(),
            'q01':np.quantile(values,.01,axis=0).tolist(),'q99':np.quantile(values,.99,axis=0).tolist()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--metadata-only',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    info=json.loads((args.dataset/'meta/info.json').read_text())
    episodes=[]
    for path in sorted((args.dataset/'meta/episodes').rglob('*.parquet')):
        episodes.extend(pq.read_table(path,columns=['episode_index','tasks','length','dataset_from_index','dataset_to_index']).to_pylist())
    assert len(episodes)==info['total_episodes']
    assert len({x['episode_index'] for x in episodes})==len(episodes)
    by_task=collections.defaultdict(list)
    for episode in episodes:
        assert len(episode['tasks'])==1, 'Expected one task label per LIBERO episode'
        assert episode['length']==episode['dataset_to_index']-episode['dataset_from_index']
        by_task[episode['tasks'][0]].append(episode['episode_index'])
    rng=np.random.default_rng(args.seed)
    train=[];validation=[];counts=[]
    for task,ids in sorted(by_task.items()):
        ids=np.array(sorted(ids));rng.shuffle(ids)
        n_val=max(1,round(.1*len(ids)))
        val_ids=ids[:n_val].tolist();train_ids=ids[n_val:].tolist()
        assert train_ids and val_ids
        train.extend(train_ids);validation.extend(val_ids)
        counts.append({'task':task,'total':len(ids),'train':len(train_ids),'validation':len(val_ids)})
    assert not set(train)&set(validation)
    split={'seed':args.seed,'method':'episode-stratified-by-task','train_episodes':sorted(train),
           'validation_episodes':sorted(validation),'per_task':counts,
           'pretraining_caveat':'Public starting weights may have seen this benchmark; this split isolates only our fine-tuning.'}
    write_json(args.output/'split.json',split)
    write_json(args.output/'features.json',info)
    report={'episodes':len(episodes),'frames':info['total_frames'],'tasks':len(by_task),
            'train_episodes':len(train),'validation_episodes':len(validation),'fps':info['fps'],
            'metadata_only':args.metadata_only,'per_task':counts}
    if args.metadata_only:
        write_json(args.output/'metadata_report.json',report)
        print(json.dumps(report,ensure_ascii=False));return
    columns=['episode_index','frame_index','timestamp','index','task_index','action','observation.state']
    arrays=collections.defaultdict(list)
    for path in sorted((args.dataset/'data').rglob('*.parquet')):
        data=pq.read_table(path,columns=columns).to_pydict()
        for key in columns:arrays[key].append(np.asarray(data[key]))
    arrays={key:np.concatenate(values) for key,values in arrays.items()}
    assert len(arrays['index'])==info['total_frames'], 'Data incomplete or frame count mismatch'
    assert len(np.unique(arrays['index']))==len(arrays['index']), 'Duplicate global frame IDs'
    assert set(arrays['episode_index'].tolist())=={x['episode_index'] for x in episodes}
    for key in ['timestamp','action','observation.state']:
        assert np.isfinite(arrays[key]).all(), key+' contains non-finite values'
    assert arrays['action'].shape==(info['total_frames'],7)
    assert arrays['observation.state'].shape==(info['total_frames'],8)
    hashes=collections.defaultdict(list)
    max_time_error=0.
    for episode in episodes:
        mask=arrays['episode_index']==episode['episode_index']
        order=np.argsort(arrays['frame_index'][mask])
        frames=arrays['frame_index'][mask][order]
        assert np.array_equal(frames,np.arange(episode['length'])), 'Missing/repeated frame IDs'
        timing_error=float(np.abs(arrays['timestamp'][mask][order]-frames/info['fps']).max())
        max_time_error=max(max_time_error,timing_error)
        assert timing_error<1e-4, 'Timestamp does not match metadata FPS'
        numeric=np.concatenate([arrays['observation.state'][mask][order],arrays['action'][mask][order]],axis=1).astype('<f4')
        h=hashlib.sha256(numeric.tobytes()).hexdigest()
        hashes[h].append(episode['episode_index'])
    duplicates=[ids for ids in hashes.values() if len(ids)>1]
    cross_split=[ids for ids in duplicates if set(ids)&set(train) and set(ids)&set(validation)]
    train_mask=np.isin(arrays['episode_index'],train)
    report.update(numeric_checks_passed=True,max_timestamp_error=max_time_error,
                  train_frames=int(train_mask.sum()),validation_frames=int((~train_mask).sum()),
                  numeric_duplicate_candidates=duplicates,cross_split_duplicate_candidates=cross_split,
                  action_min=arrays['action'].min(0).tolist(),action_max=arrays['action'].max(0).tolist(),
                  state_min=arrays['observation.state'].min(0).tolist(),state_max=arrays['observation.state'].max(0).tolist())
    write_json(args.output/'numeric_audit.json',report)
    if cross_split:
        raise RuntimeError('Potential duplicate trajectories cross splits; inspect their images before training')
    write_json(args.output/'norm_stats_train_only.json',{
        'state':stats(arrays['observation.state'][train_mask]),'action':stats(arrays['action'][train_mask])})
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
