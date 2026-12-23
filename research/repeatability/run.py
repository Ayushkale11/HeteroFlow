import subprocess,sys,hashlib,json,csv,statistics,time
from pathlib import Path
p=Path('research/repeatability')
files=[Path('CMakeLists.txt'),*sorted(Path('src').glob('*')),Path('build/gpu/heteroflow'),Path('build/gpu/native_calibration'),p/'session.py']
def freeze():
 return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}
manifest=freeze()
with (p/'freeze.json').open('x') as f:json.dump(manifest,f,indent=2)
for i in range(1,4):
 name=f's{i}'
 out=p/name
 start=time.time()
 subprocess.run([sys.executable,'-B',p/'session.py',name],check=True)
 assert freeze()==manifest
 subprocess.run([sys.executable,'-B','research/thread-ablation/audit.py',out],check=True)
 hw=json.loads((out/'hardware.json').read_text())
 hw.update(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()+' + freeze.json',started=start,finished=time.time())
 (out/'hardware.json').write_text(json.dumps(hw,indent=2))
 for d in ('seneca','aukerman'):
  errors=[]
  for arm in ('four','aware'):
   rows=csv.DictReader((out/('4-'+d)/arm/'jobs.csv').open())
   errors.append(statistics.median(abs(float(r['service_ms'])/(float(r['cpu_estimate_ms'])-float(r['cpu_wait_ms']))-1) for r in rows if r['backend']=='cpu' and int(r['id'])<=16))
  line=f'{name} {d} early error {errors[0]:.2%} -> {errors[1]:.2%}'
  print(line,flush=True)
  with (p/'summary.txt').open('a') as f:print(line,file=f)
 with (p/'summary.txt').open('a') as f:f.write((out/'comparison.txt').read_text())
