import csv,sys
from pathlib import Path
for base in map(Path,sys.argv[1:]):
 for folder in sorted(base.glob("[124]-*")):
  if not folder.is_dir():continue
  orders=[]
  for arm in ("four","aware"):
   rows=list(csv.DictReader((folder/arm/"jobs.csv").open()))
   assert len(rows)==1152
   orders.append(sorted((r["repeat"],r["id"],r["photo_id"]) for r in rows))
   for r in rows:
    c,g=float(r["cpu_estimate_ms"]),float(r["gpu_estimate_ms"])
    cpu,gpu=c-float(r["cpu_wait_ms"]),g-float(r["gpu_wait_ms"])
    credit=.25*(gpu if arm=="aware" and folder.name.startswith("2-") else min(cpu-gpu,gpu))
    margin=gpu<cpu and c<=g and g-c<credit and not(arm=="aware" and folder.name.startswith("1-"))
    expected="sobel_gpu_margin" if margin else "cpu_sooner" if c<=g else "gpu_sooner"
    assert r["reason"]==expected,(folder,arm,r["id"],expected)
    assert (r["backend"]=="gpu")== (margin or c>g)
   runs=list(csv.DictReader((folder/arm/"runs.csv").open()))
   assert len(runs)==12 and all(int(r["cpu_workers"])==8 for r in runs)
  assert orders[0]==orders[1]
  print(folder,"routing and image orders verified")
