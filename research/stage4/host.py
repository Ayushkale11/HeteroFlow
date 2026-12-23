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
dest=Path('build/highres/nasa-native');dest.mkdir(parents=True,exist_ok=True)
for row in csv.DictReader(open('research/congestion/inputs.csv')):
 if row['set']=='nasa' and int(row['id'])<=10:
  f=Path('build/highres/nasa')/row['name']
  assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
  img=cv2.imread(str(f))
  assert img.shape[:2]==(int(row['height']),int(row['width']))
  cv2.imwrite(str(dest/('%02d.png'%int(row['id']))),img,[cv2.IMWRITE_PNG_COMPRESSION,1])
run(sys.executable,'research/validation/prepare.py')
run(sys.executable,'-B','research/stage4/stage4.py')
