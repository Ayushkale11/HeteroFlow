"""Read-only pilot analysis. Run python3 research/week9/analyze.py from any folder."""
import csv
from pathlib import Path
from statistics import median
from math import isclose

data = Path(__file__).resolve().parents[2] / 'benchmarks' / 'week7'


def read(name):
    with (data / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


jobs, runs = read('jobs.csv'), read('runs.csv')
assert len(jobs) == 2880 and len(runs) == 120
traces = set()
for r in runs:
    batch = [j for j in jobs if all(r[k] == j[k] for k in ('operation','workload','mode','repeat'))]
    assert sorted(int(j['id']) for j in batch) == list(range(1,25))
    traces.add(tuple((j['width'],j['height']) for j in sorted(batch,key=lambda j:int(j['id']))))
    times = sorted(float(j['latency_ms']) for j in batch)
    assert isclose(times[22],float(r['p95_ms']),rel_tol=1e-7)
    assert isclose(24/float(r['seconds']),float(r['images_per_second']),rel_tol=1e-7)
print('Distinct resolution orders:',len(traces))


def errors(j):
    d = j['backend']
    wait = float(j[d+'_wait_ms'])
    total = float(j[d+'_estimate_ms'])
    elapsed = float(j['latency_ms'])
    queue = float(j['queue_ms'])
    return queue-wait, (elapsed-queue)-(total-wait), elapsed-total


for op in ('grayscale','blur','sobel'):
    print('\n',op,'burst: mode, median images/s, median p95 ms')
    for mode in ('cpu','gpu','service','auto'):
        selected = [r for r in runs if (r['operation'],r['workload'],r['mode'])==(op,'burst',mode)]
        assert len(selected)==5
        print(mode,*(round(median(float(r[k]) for r in selected),3) for k in ('images_per_second','p95_ms')))
    auto = [j for j in jobs if (j['operation'],j['workload'],j['mode'])==(op,'burst','auto')]
    assert len(auto)==120
    tail = []
    for trial in range(1,6):
        ordered = sorted([j for j in auto if int(j['repeat'])==trial],key=lambda j:float(j['latency_ms']))
        tail.extend(ordered[-2:])
    print('set, n, median absolute errors [wait, post-start, total] ms, count with larger wait error')
    for label,subset in [('all',auto),('slowest two per run',tail)]:
        err = [errors(j) for j in subset]
        print(label,len(err),[round(median(map(abs,x)),3) for x in zip(*err)],sum(abs(q)>abs(s) for q,s,_ in err))
    for label,subset in [('all', auto),('slowest two per run',tail)]:
        print(label,'wait error larger by run:',[sum(abs(errors(j)[0])>abs(errors(j)[1]) for j in subset if j['repeat']==str(i)) for i in range(1,6)])
        print(label,'wait underestimated, post-start underestimated:',*(sum(errors(j)[k]>0 for j in subset) for k in (0,1)))
    print('selected device, width, n, median signed post-start error (ms)')
    for d,w in sorted(set((j['backend'],int(j['width'])) for j in auto)):
        rows = [j for j in auto if j['backend']==d and int(j['width'])==w]
        print(d,w,len(rows),round(median(errors(j)[1] for j in rows),3))
