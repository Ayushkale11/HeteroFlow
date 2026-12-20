#!/usr/bin/env python3
import contextlib, csv, io, math, sys
from pathlib import Path
from statistics import mean
sys.dont_write_bytecode = True
from replay import audit_folder

FIELDS = ['dataset','trial','mode','position','ips','p95','mean_wait','mean_service','overlap','gpu_jobs','decision_us','cpu_wait','gpu_wait','cpu_service','gpu_service','cpu_depth','gpu_depth','switch_id','auto_jobs','samples','max_gap_ms','cpu_pct','gpu_pct','temp_c','sm_mhz','mem_mhz','power_w','available_kib']

def avg(rows, field):
    values = [float(r[field]) for r in rows if r.get(field, '') != '']
    return mean(values) if values else 0

def summarize(folder):
    folder = Path(folder)
    with contextlib.redirect_stdout(io.StringIO()):
        jobs, runs = audit_folder(folder)
    telemetry = list(csv.DictReader((folder / 'telemetry.csv').open(newline='')))
    stamps = [int(r['ns']) for r in telemetry]
    if stamps != sorted(stamps) or len(set(stamps)) != len(stamps):
        raise RuntimeError('telemetry timestamps not monotonic')
    result, previous = [], None
    for position, (key, run) in enumerate(runs.items()):
        start, end = int(run['start_ns']), int(run['end_ns'])
        if previous is not None and start < previous: raise RuntimeError('run intervals overlap')
        previous = end
        if end <= start or not math.isclose(float(run['seconds']), (end-start)/1e9, rel_tol=1e-6):
            raise RuntimeError('run elapsed time mismatch')
        rows = jobs[key]
        samples = [r for r in telemetry if start <= int(r['ns']) < end]
        if not samples: raise RuntimeError('empty telemetry interval')
        gaps = [int(samples[0]['ns'])-start] + [int(b['ns'])-int(a['ns']) for a,b in zip(samples,samples[1:])] + [end-int(samples[-1]['ns'])]
        max_gap = max(gaps)/1e6
        if max_gap > 250: print(f'gap >250ms: {folder.name} {key}: {max_gap:.3f}ms', file=sys.stderr)
        cpu = [r for r in rows if r.get('backend') == 'cpu']; gpu = [r for r in rows if r.get('backend') == 'gpu']
        service = sum(float(r['service_ms']) for r in rows)
        result.append(dict(dataset=folder.name, trial=key[1], mode=key[2], position=position%3+1,
            ips=run.get('images_per_second',run.get('ips','')), p95=run.get('p95_ms',run.get('p95','')),
            mean_wait=avg(rows,'queue_ms'), mean_service=avg(rows,'service_ms'), overlap=service/((end-start)/1e6),
            gpu_jobs=len(gpu), decision_us=avg(rows,'decision_us'), cpu_wait=avg(cpu,'queue_ms'), gpu_wait=avg(gpu,'queue_ms'),
            cpu_service=avg(cpu,'service_ms'), gpu_service=avg(gpu,'service_ms'), cpu_depth=avg(rows,'cpu_depth'), gpu_depth=avg(rows,'gpu_depth'),
            switch_id=min((int(r['id']) for r in rows if r.get('fallback_active')=='1'), default=0), auto_jobs=sum(r.get('fallback_active')=='1' for r in rows),
            samples=len(samples), max_gap_ms=max_gap, **{f:avg(samples,f) for f in ('cpu_pct','gpu_pct','temp_c','sm_mhz','mem_mhz','power_w','available_kib')}))
    return result

def main():
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results'
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS); writer.writeheader()
    for dataset in ('seneca','aukerman'):
        for row in summarize(root/dataset): writer.writerow(row)

if __name__ == '__main__': main()
