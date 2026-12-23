import os,sys,subprocess,csv,json
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,"research/phase4")
from run import hardware,paired
root=Path.cwd()
out=root/"research/repeatability"/sys.argv[1]
out.mkdir(parents=True)
os.environ["OMP_DYNAMIC"]="FALSE"
(out/"hardware.json").write_text(json.dumps(hardware(),indent=2))
app=root/"build/gpu/heteroflow"
profile=out/"low.csv"
high=out/"high.csv"
subprocess.run([app,"--threads","auto","--calibrate",profile],check=True)
import statistics,hashlib
paths=sorted((root/"build/highres/nasa-native").glob("*.png"))[:10]
assert len(paths)==10
(out/"inputs.json").write_text(json.dumps([dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],indent=2))
with (out/"native.csv").open("w") as f:
 subprocess.run([sys.executable,"research/phase2/monitor.py",out/"calibration-telemetry.csv",root/"build/gpu/native_calibration",*paths],stdout=f,check=True)
samples=list(csv.DictReader((out/"native.csv").open()))
assert len(samples)==30 and all(int(r["workers"])==8 for r in samples)
rows=list(csv.DictReader(profile.open()))
anchors={r["group"]:(int(r["width"])*int(r["height"]),float(r["median_total_ms"])) for r in rows if r["operation"]=="sobel" and r["backend"]=="cpu"}
x,y=anchors["medium"];end,ref=anchors["large"]
ratios=[]
for row in samples:
 area=int(row["width"])*int(row["height"])
 predicted=ref if area>end and ref<y else y+(ref-y)*(area-x)/(end-x)
 predicted=max(.05*ref,min(16*ref,predicted))
 ratios.append(float(row["cpu_ms"])/predicted)
factor=statistics.median(ratios)
assert factor>0
(out/"correction.json").write_text(json.dumps(dict(sobel_cpu_factor=factor,ratios=ratios),indent=2))
for row in rows:
 if row["operation"]=="sobel" and row["backend"]=="cpu":row["median_total_ms"]=format(float(row["median_total_ms"])*factor,".6f")
with high.open("w") as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
lines=[]
for variant in (4,):
 for dataset in (("aukerman","seneca") if sys.argv[1]=="s2" else ("seneca","aukerman")):
  folder=out/f"{variant}-{dataset}"
  env=dict(os.environ,HETEROFLOW_ABLATION=str(variant))
  subprocess.run([sys.executable,"research/phase2/monitor.py",out/f"{variant}-{dataset}.csv",app,"--benchmark-threads",profile,high,root/"build/validation"/dataset,folder],env=env,check=True)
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
