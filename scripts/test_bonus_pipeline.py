import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)
import sys,tempfile,shutil,subprocess
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,'scripts')
import bonus_session as b
r=Path.cwd();dest=Path(tempfile.mkdtemp())/'session';real=subprocess.run
calls=[]
def run(cmd,**kw):
 calls.append(cmd)
 if cmd[0]=='powerprofilesctl':return subprocess.CompletedProcess(cmd,0)
 if len(cmd)>1 and cmd[1]=='bench/run.py':
  for name in ['bonus-roof.csv','bonus-stream.csv','mamba3.csv']:
   p=dest/'results/raw'/name
   if not p.exists():shutil.copy2(r/'results/raw'/name,p)
  return subprocess.CompletedProcess(cmd,0)
 return real(cmd,**kw)
with patch.object(sys,'argv',['bonus_session.py','--fresh',str(dest)]), patch.object(b.subprocess,'run',run),patch.object(b.subprocess,'check_output',return_value='balanced\n'):
 b.main()
assert (dest/'figures/mamba3.pdf').exists()
assert (dest/'prediction-inputs.json').exists()
assert calls[-1]==('powerprofilesctl','set','balanced') or calls[-1]==['powerprofilesctl','set','balanced']
print('PASS complete fresh pipeline with archived measurement fixtures; real analysis, prediction and plotting; power profile restoration')
