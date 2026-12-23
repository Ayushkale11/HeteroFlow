from pathlib import Path
import sys,subprocess,os,json,hashlib,shutil,csv,statistics
root=Path.cwd()
def run(*args):
 subprocess.run(args,check=True)
for name,digest in json.loads(Path('research/repeatability/freeze.json').read_text()).items():
 if not name.startswith('build/'):
  assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
project=root/'build/stage4-source'
project.mkdir()
for d in ['src','tests','samples']:
 shutil.copytree(d,project/d)
shutil.copy('CMakeLists.txt',project)
batch=project/'src/batch.cpp'
s=batch.read_text()
def edit(old,new):
 global s
 assert s.count(old)==1,old
 s=s.replace(old,new)
edit('policies = {"auto", "fallback", "operation"}','policies = {"operation","no_queue","no_native","no_pixel","no_margin","no_update"}')
edit('sobel_validation ? 18','sobel_validation ? 12')
edit('if (sobel_validation) std::next_permutation(policies.begin(), policies.end());','if (sobel_validation) std::rotate(policies.begin(), policies.begin()+1, policies.end());')
edit('if (gray_validation) std::swap(sequence[2], sequence[3]);','if (sobel_validation && trial>6) std::reverse(sequence.begin(),sequence.end());')
edit('const bool paired_threads =','const auto synthetic=load_profile(std::getenv("HF_SYNTHETIC"),"sobel"); const bool paired_threads =')
edit('adaptive ? aware : profiles.at(operation)','policy=="no_native" ? synthetic : profiles.at(operation)')
edit('operation_policy::experiment = ablation ? (adaptive ? ablation : 3) : 0;', 'operation_policy::experiment = policy=="no_margin" ? 1 : 0;')
edit('requested == "operation" && operation != Operation::Grayscale','(requested=="operation" || (requested.rfind("no_",0)==0 && requested!="no_pixel")) && operation != Operation::Grayscale')
edit('} else if (mode == "operation" ||','} else if (mode.rfind("no_",0)==0 || mode == "operation" ||')
edit('filter, cost.cpu, cost.gpu, job.wait.cpu, job.wait.gpu','filter, cost.cpu, cost.gpu, mode=="no_queue" ? 0 : job.wait.cpu, mode=="no_queue" ? 0 : job.wait.gpu')
edit('service = service > 0 ?', 'if (mode!="no_update") service = service > 0 ?')
batch.write_text(s)
sys.path.insert(0,'research/phase4')
from run import hardware,paired
hw=hardware()
run('cmake','-S',project,'-B','build/stage4-gpu','-DHETEROFLOW_CUDA=ON','-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=OFF','-DCMAKE_CUDA_ARCHITECTURES='+hw['cuda_arch'])
run('cmake','--build','build/stage4-gpu','-j','2')
app=root/'build/stage4-gpu/heteroflow'
workers=int(subprocess.check_output([app,'--worker-count']))
session=Path('research/repeatability/session.py').read_text().split('lines=[]')[0].replace('build/gpu/','build/stage4-gpu/').replace('==8 for r in','==workers for r in').replace('out=root/"research/repeatability"/sys.argv[1]','out=root/"build/stage4-out"')
exec(session)
os.environ["HF_SYNTHETIC"]=str(profile)
shutil.copy(batch,out/"benchmark.cpp")
hw['commit']='Stage 1 frozen source with isolated Stage 4 variants'
hw['workers']=workers
(out/'hardware.json').write_text(json.dumps(hw,indent=2))
for d in ['seneca','aukerman']:
 print('Starting',d,workers,flush=True)
 run(sys.executable,'research/phase2/monitor.py',out/(d+'.csv'),app,'--threads','auto','--benchmark-sobel-validation',high,root/'build/validation'/d,out/d)
 print('Finished',d,flush=True)
shutil.make_archive('build/hf-stage4','zip',out)
