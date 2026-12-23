from pathlib import Path
import statistics,csv,json,sys,math
sys.path.insert(0,'research/phase4')
from run import paired
base=Path('research/stage4')
modes=['operation','no_queue','no_native','no_pixel','no_margin','no_update']
for host in sys.argv[1:]:
 root=base/host
 hw=json.loads((root/'hardware.json').read_text())
 lines=[]
 for d in ('seneca','aukerman'):
  runs=list(csv.DictReader((root/d/'runs.csv').open()))
  jobs=list(csv.DictReader((root/d/'jobs.csv').open()))
  assert len(runs)==72 and len(jobs)==6912
  series={}
  for i in range(12):
   seq=modes[i%6:]+modes[:i%6]
   assert [r['mode'] for r in runs[6*i:6*i+6]]==(seq if i<6 else seq[::-1])
  for m in modes:
   rows=[r for r in runs if r['mode']==m]
   assert [int(r['repeat']) for r in rows]==list(range(1,13))
   selected=[r for r in jobs if r['mode']==m]
   order=sorted((r['repeat'],r['id'],r['photo_id']) for r in selected)
   if m=='operation':ref=order
   assert order==ref and len(order)==1152
   for r in rows:
    batch=[j for j in selected if j['repeat']==r['repeat']]
    assert len(batch)==96 and int(r['cpu_workers'])==hw['workers']
    assert int(r['gpu_jobs'])==sum(j['backend']=='gpu' for j in batch)
   for j in selected:
    c,g=[float(j[k+'_estimate_ms']) for k in ('cpu','gpu')]
    a,b=c-float(j['cpu_wait_ms']),g-float(j['gpu_wait_ms'])
    if m=='no_queue':c,g=a,b
    margin=m!='no_margin' and 0<=4*(g-c)<min(a-b,b)
    assert (j['backend']=='gpu')==(margin or g<c)
   series[m]=[float(r['images_per_second']) for r in rows]
   lines.append(f"{d} {m} {statistics.geometric_mean(series[m]):.2f} ips, {sum(int(r['gpu_jobs']) for r in rows)} GPU jobs, "+paired(series['operation'],series[m]))
 print(*lines,sep='\n')
 (root/'effects.txt').write_text('\n'.join(lines)+'\n')
