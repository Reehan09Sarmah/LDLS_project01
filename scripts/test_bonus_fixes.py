import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)
import sys, tempfile, subprocess, pathlib, numpy as np
sys.path.insert(0,'bench')
from check import tracker
from check_mamba3 import m3_tracker
for cls in (tracker,m3_tracker):
 for a,b,expected in [(1,float('inf'),False),(float('inf'),float('-inf'),False),(float('nan'),1,False),(float('inf'),float('inf'),True),(1,1,True),(1,2,False)]:
  t=cls(1e-5,1e-4);key=next(iter(t.ratio));t.add(0,key,np.array([a]),np.array([b]));assert t.passed()==expected
print('PASS nonfinite and finite comparator regression checks')
base=pathlib.Path(tempfile.mkdtemp(prefix='bonus-replay-'));dest=base/'session'
cmd=['.venv/bin/python','scripts/bonus_session.py']
for mode,expected in [('--fresh',0),('--resume',0),('--fresh',1)]:
 p=subprocess.run(cmd+[mode,str(dest),'--prepare-only'],capture_output=True,text=True);assert (p.returncode==0)==(expected==0),p.stderr
assert not list((dest/'results/raw').iterdir())
import json
m=dest/'session.json';v=json.loads(m.read_text());v['machine']='different';m.write_text(json.dumps(v))
p=subprocess.run(cmd+['--resume',str(dest),'--prepare-only'],capture_output=True);assert p.returncode!=0
print('PASS fresh/resume, overwrite refusal, empty raw results, wrong-machine rejection')
