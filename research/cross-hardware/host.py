import os,subprocess,sys,csv,json,hashlib,shutil
from pathlib import Path
import cv2
sys.path.insert(0,"research/phase4")
from run import hardware
os.environ['OMP_DYNAMIC']='FALSE'
def run(*args):
 print('Running',*args,flush=True)
 subprocess.run(args,check=True)
hw=hardware()
print(hw,flush=True)
for name,digest in json.loads(Path('research/repeatability/freeze.json').read_text()).items():
 if not name.startswith('build/'):
  assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
run('cmake','-S','.','-B','build/gpu','-DHETEROFLOW_CUDA=ON','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_ARCHITECTURES='+hw['cuda_arch'])
run('cmake','--build','build/gpu','-j','2')
run('ctest','--test-dir','build/gpu','--output-on-failure','-O',str(Path('tests.txt').resolve()))
workers=int(subprocess.check_output(['build/gpu/heteroflow','--worker-count']))
dest=Path('build/highres/nasa-native');dest.mkdir(parents=True,exist_ok=True)
for row in csv.DictReader(open('research/congestion/inputs.csv')):
 if row['set']=='nasa' and int(row['id'])<=10:
  f=Path('build/highres/nasa')/row['name']
  assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
  img=cv2.imread(str(f))
  assert img.shape[:2]==(int(row['height']),int(row['width']))
  cv2.imwrite(str(dest/('%02d.png'%int(row['id']))),img,[cv2.IMWRITE_PNG_COMPRESSION,1])
run(sys.executable,'research/validation/prepare.py')
for src in ('research/repeatability/session.py','research/thread-ablation/audit.py'):
 path=Path(src)
 target=path.with_name('cloud_'+path.name)
 target.write_text(path.read_text().replace('==8 for r in',f'=={workers} for r in'))
run(sys.executable,'-B','research/repeatability/cloud_session.py','cloud')
out=Path('research/repeatability/cloud')
run(sys.executable,'-B','research/thread-ablation/cloud_audit.py',out)
shutil.copy('tests.txt',out)
shutil.copy('research/repeatability/freeze.json',out)
hw['commit']='Frozen source verified against freeze.json'
(out/'hardware.json').write_text(json.dumps(hw,indent=2))
shutil.make_archive('hf-stage2','zip',out)
