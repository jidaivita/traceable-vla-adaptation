"""Fetch the exact upstream revision and apply the reviewed integration patch."""
import argparse,hashlib,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
r=Path(__file__).resolve().parents[1];u=json.loads((r/'upstream.json').read_text());patch=r/u['patch']
assert hashlib.sha256(patch.read_bytes()).hexdigest()==u['patch_sha256']
assert not a.destination.exists(),'Use a new destination; existing checkouts are never reset'
subprocess.run(['git','clone',u['url'],str(a.destination)],check=True)
subprocess.run(['git','checkout','--detach',u['revision']],cwd=a.destination,check=True)
subprocess.run(['git','apply','--check',str(patch)],cwd=a.destination,check=True)
subprocess.run(['git','apply',str(patch)],cwd=a.destination,check=True)
print('Pinned upstream installed:',a.destination)
