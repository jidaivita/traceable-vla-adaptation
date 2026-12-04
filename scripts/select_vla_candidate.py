"""Select from all frozen validation candidates, never from test successes."""
import argparse
import datetime
import hashlib
import json
import math
import statistics
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--run-name',default='lora-pilot-g1-r2');p.add_argument('--verify-existing',action='store_true');a=p.parse_args();root=a.root
assert '/' not in a.run_name and '..' not in a.run_name
run=root/'runs/vla'/a.run_name;archive=run/'validation_candidates'
outer=json.loads((archive/'protocol.json').read_text());steps=outer['candidate_steps']
assert steps==sorted(set(steps)) and steps[0]>0 and not outer['final_test_for_selection']
budget=outer.get('training_updates',1860);epochs=outer.get('training_epochs',5)
assert steps[-1]==budget
assert int((run/'latest_checkpointed_iteration.txt').read_text())==budget,'Full declared training budget is not committed'
protocol=None;rows=[]
for step in steps:
    folder=archive/f'step_{step:06d}'
    current=json.loads((folder/'validation/protocol.json').read_text())
    if protocol is None:protocol=current
    assert current==protocol,('Validation protocol changed',step)
    summary=json.loads((folder/'validation/summary.json').read_text())
    assert summary['complete'] and summary['windows']==129 and summary['episodes']==43
    assert summary['gpu']=='NVIDIA A800-SXM4-80GB',('Different validation hardware',step)
    assert math.isfinite(summary['mean_loss'])
    window_rows=[json.loads(l) for l in (folder/'validation/per_window.jsonl').read_text().splitlines()]
    assert len(window_rows)==129
    assert math.isclose(statistics.fmean(x['loss'] for x in window_rows),summary['mean_loss'],rel_tol=1e-12)
    assert [(x['episode'],x['index'],x['task']) for x in window_rows]==[(x['episode'],x['index'],x['task']) for x in current['windows']]
    record=json.loads((folder/'archive.json').read_text());assert record['training_step']==step
    for rel,expected in record['files'].items():
        p=Path(rel);assert not p.is_absolute() and '..' not in p.parts
        assert hashlib.sha256((folder/p).read_bytes()).hexdigest()==expected,(step,rel)
    rows.append({'step':step,'mean_loss':summary['mean_loss'],'candidate':str(folder),
                 'adapter_sha256':hashlib.sha256((folder/'lora_adapter/adapter_model.safetensors').read_bytes()).hexdigest(),
                 'validation_summary_sha256':hashlib.sha256((folder/'validation/summary.json').read_bytes()).hexdigest()})
best=min(rows,key=lambda r:(r['mean_loss'],r['step']))
report={'selected':best,'all_candidates':rows,'criterion':outer['criterion'],'training_budget':budget,
        'training_budget_label':f'{epochs}-epoch run; selection is restricted to its frozen candidates.',
        'final_test_used':False,'selection_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
target=archive/'selection.json'
if target.exists():
    assert a.verify_existing,'A selection already exists; refuse replacement'
    prior=json.loads(target.read_text())
    assert {k:v for k,v in prior.items() if k!='selection_utc'}=={k:v for k,v in report.items() if k!='selection_utc'},'Existing immutable selection differs from the newly verified evidence'
    report=prior
else:target.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
