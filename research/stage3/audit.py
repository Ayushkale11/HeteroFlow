import sys,csv,statistics as st,json,itertools
from pathlib import Path
sys.path.insert(0,"research/phase4")
from run import paired
base=Path("research/stage3")
lines=[]
for host in sys.argv[1:]:
 root=base/host
 hw=json.loads((root/"hardware.json").read_text())
 print(host,hw["gpu"],hw["workers"])
 for d in ("seneca","aukerman"):
  folder=root/d
  runs=list(csv.DictReader((folder/"runs.csv").open()))
  jobs=list(csv.DictReader((folder/"jobs.csv").open()))
  modes=["cpu","gpu","operation"]
  assert len(runs)==36 and len(jobs)==3456
  assert [r["mode"] for r in runs]==[m for seq in list(itertools.permutations(modes))*2 for m in seq]
  series={}
  for m in modes:
   data=[r for r in runs if r["mode"]==m]
   assert [int(r["repeat"]) for r in data]==list(range(1,13))
   for r in data:
    assert int(r["jobs"])==96 and int(r["cpu_workers"])==hw["workers"]
    subset=[j for j in jobs if j["mode"]==m and j["repeat"]==r["repeat"]]
    assert len(subset)==96 and sum(j["backend"]=="gpu" for j in subset)==int(r["gpu_jobs"])
    assert m=="operation" or all(j["backend"]==m for j in subset)
   order=sorted((r["repeat"],r["id"],r["photo_id"],r["width"],r["height"]) for r in jobs if r["mode"]==m)
   if m=="cpu":ref=order
   assert order==ref
   series[m]=[float(r["images_per_second"]) for r in data]
  print(d,*[round(st.geometric_mean(series[m]),2) for m in modes],sum(int(r["gpu_jobs"]) for r in runs if r["mode"]=="operation"))
  for m in modes[:2]:print(m,paired(series["operation"],series[m]))
