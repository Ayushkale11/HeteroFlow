from pathlib import Path
import sys,subprocess,os,json,hashlib,shutil,csv,statistics
root=Path.cwd()
def run(*args):
 subprocess.run(args,check=True)
for name,digest in json.loads(Path('research/repeatability/freeze.json').read_text()).items():
 if not name.startswith('build/'):
  assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
project=root/'build/stage3-source'
project.mkdir()
for d in ['src','tests','samples']:
 shutil.copytree(d,project/d)
shutil.copy('CMakeLists.txt',project)
batch=project/'src/batch.cpp'
s=batch.read_text().replace('policies = {"auto", "fallback", "operation"}','policies = {"cpu", "gpu", "operation"}').replace('sobel_validation ? 18','sobel_validation ? 12')
batch.write_text(s)
sys.path.insert(0,'research/phase4')
from run import hardware,paired
hw=hardware()
run('cmake','-S',project,'-B','build/stage3-gpu','-DHETEROFLOW_CUDA=ON','-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=OFF','-DCMAKE_CUDA_ARCHITECTURES='+hw['cuda_arch'])
run('cmake','--build','build/stage3-gpu','-j','2')
app=root/'build/stage3-gpu/heteroflow'
workers=int(subprocess.check_output([app,'--worker-count']))
session=Path('research/repeatability/session.py').read_text().split('lines=[]')[0].replace('build/gpu/','build/stage3-gpu/').replace('==8 for r in','==workers for r in').replace('out=root/"research/repeatability"/sys.argv[1]','out=root/"build/stage3-out"')
exec(session)
hw['commit']='Stage 1 frozen code with benchmark policy list and trial count changed'
hw['workers']=workers
(out/'hardware.json').write_text(json.dumps(hw,indent=2))
for d in ['seneca','aukerman']:
 print('Starting',d,workers,flush=True)
 run(sys.executable,'research/phase2/monitor.py',out/(d+'.csv'),app,'--threads','auto','--benchmark-sobel-validation',high,root/'build/validation'/d,out/d)
 print('Finished',d,flush=True)
shutil.make_archive('build/hf-stage3','zip',out)
