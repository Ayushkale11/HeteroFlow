from pathlib import Path
import zipfile,csv,hashlib,json
here=Path('research/cross-hardware')
files=['CMakeLists.txt','src','tests','samples','research/validation/inputs.csv','research/validation/prepare.py','research/congestion/inputs.csv','research/phase2/monitor.py','research/phase2/replay.py','research/phase2/summary.py','research/week10/check.py','research/week11/compare.py','research/phase4/run.py','research/repeatability/freeze.json','research/repeatability/session.py','research/thread-ablation/audit.py','research/cross-hardware/host.py']
files += [f'research/{d}/analyze.py' for d in ('congestion','operation','pressure','pixels')]
files += ['build/highres/nasa/'+r['name'] for r in csv.DictReader(open('research/congestion/inputs.csv')) if r['set']=='nasa' and int(r['id'])<=10]
with zipfile.ZipFile('build/HF-validation.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in files:
  path=Path(name)
  for f in sorted(path.iterdir()) if path.is_dir() else [path]:
   if f.is_file() and f.suffix in ('.py','.cpp','.hpp','.cu','.cmake','.txt','.csv','.png','.jpg','.json'):z.write(f,f.as_posix())
with zipfile.ZipFile('build/HF-validation.zip') as z:
 for name,digest in json.loads(z.read('research/repeatability/freeze.json')).items():
  if not name.startswith('build/'):assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
print(Path('build/HF-validation.zip').stat().st_size,hashlib.sha256(Path('build/HF-validation.zip').read_bytes()).hexdigest())
