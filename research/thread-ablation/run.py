import os,sys,subprocess,csv,json
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,"research/phase4")
from run import hardware,paired
root=Path.cwd()
out=root/"research/thread-ablation"/("confirmation" if "--confirm" in sys.argv else "results")
out.mkdir(parents=True)
os.environ["OMP_DYNAMIC"]="FALSE"
(out/"hardware.json").write_text(json.dumps(hardware(),indent=2))
app=root/"build/gpu/heteroflow"
profile=out/"eight.csv"
subprocess.run([app,"--threads","auto","--calibrate",profile],check=True)
lines=[]
for variant in ((2,) if "--confirm" in sys.argv else (1,2)):
 for dataset in ("seneca","aukerman"):
  folder=out/f"{variant}-{dataset}"
  env=dict(os.environ,HETEROFLOW_ABLATION=str(variant))
  subprocess.run([sys.executable,"research/phase2/monitor.py",out/f"{variant}-{dataset}.csv",app,"--benchmark-threads",profile,profile,root/"build/validation"/dataset,folder],env=env,check=True)
  arms=[]
  for arm in ("four","aware"):
   rows=list(csv.DictReader((folder/arm/"runs.csv").open()))
   assert len(rows)==12 and all(int(r["cpu_workers"])==8 for r in rows)
   arms.append(rows)
  for metric in ("images_per_second","p95_ms"):
   result=paired([float(r[metric]) for r in arms[1]],[float(r[metric]) for r in arms[0]])
   lines.append(f"{variant} {dataset} {metric}: {result}")
  print(*lines[-2:],sep="\n",flush=True)
  (out/"comparison.txt").write_text("\n".join(lines)+"\n")
