"""Verify one selected adapter, its merge audit and immutable native export files."""
import argparse,hashlib,json
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('root',type=Path)
p.add_argument('--candidate',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
p.add_argument('--write-manifest',action='store_true');a=p.parse_args()
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
sha=digest(a.candidate/'lora_adapter/adapter_model.safetensors')
audit=json.loads((a.candidate/'corrected_native_merge_check.json').read_text())
assert audit['passed'] and audit['lora_layers_checked']==456 and audit['adapter_sha256']==sha
assert json.loads((a.candidate/'norm_stats.json').read_text())==json.loads((a.root/'runs/data_audit/vla/norm_stats_train_only.json').read_text())
export=json.loads((a.model/'portfolio_export.json').read_text())
assert export['adapter_sha256']==sha and export['native_format'] is True
assert Path(export['candidate']).resolve()==a.candidate.resolve()
assert Path(export['base']).resolve()==(a.root/'models/Miical/pi05-base').resolve()
manifest=a.model/'portfolio_files.json';temporary=a.model/'portfolio_files.json.tmp'
files=[]
for f in sorted(a.model.rglob('*')):
 assert not f.is_symlink(),f
 if not f.is_file() or f in (manifest,temporary):continue
 files.append({'path':str(f.relative_to(a.model)),'bytes':f.stat().st_size,'sha256':digest(f)})
assert any(x['path']=='config.json' for x in files)
assert any(x['path'].endswith(('.safetensors','.bin')) for x in files)
record={'schema':1,'adapter_sha256':sha,'files':files}
if manifest.exists():assert json.loads(manifest.read_text())==record,'Native export changed after its preparation receipt'
elif a.write_manifest:
 temporary.write_text(json.dumps(record,indent=2));temporary.replace(manifest)
else:raise RuntimeError('Run the shared preparation stage before either formal evaluation')
print(json.dumps({'passed':True,'adapter_sha256':sha,'files':len(files),'bytes':sum(x['bytes'] for x in files),'manifest':str(manifest)}))
