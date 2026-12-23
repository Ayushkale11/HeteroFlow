"""Exploratory, within-session paired throughput analysis. Run from repo root."""
from pathlib import Path
import csv, json, hashlib, subprocess, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path('research/stage5')
def holm(p):
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1)))
    return result
assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
assert np.allclose(holm([1, 1]), [1, 1])
rows, manifest = [], {}
for stage, modes in [('stage3', ['cpu', 'gpu']), ('stage4', ['no_queue', 'no_native', 'no_pixel', 'no_margin', 'no_update'])]:
    check = subprocess.run([sys.executable, '-B', f'research/{stage}/audit.py', 'laptop', 'colab'], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    (out / f'{stage}_audit.txt').write_text(check.stdout)
    for host in ['laptop', 'colab']:
        for dataset in ['seneca', 'aukerman']:
            file = Path('research') / stage / host / dataset / 'runs.csv'
            manifest[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
            runs = list(csv.DictReader(file.open()))
            def values(mode):
                r = sorted([r for r in runs if r['mode'] == mode], key=lambda r: int(r['repeat']))
                assert [int(x['repeat']) for x in r] == list(range(1, 13))
                v = np.array([float(x['images_per_second']) for x in r])
                assert np.all(v > 0) and np.all(np.isfinite(v))
                return v
            full = values('operation')
            for mode in modes:
                base = values(mode)
                delta = np.log(full / base)
                mean, sd = delta.mean(), delta.std(ddof=1)
                se = sd / np.sqrt(len(delta))
                lo, hi = mean + stats.t.ppf([.025, .975], len(delta)-1) * se
                # Whole-round paired bootstrap, retaining covariance between arms.
                rng = np.random.default_rng(20261222)
                means = delta[rng.integers(0, len(delta), (50000, len(delta)))].mean(axis=1)
                blo, bhi = np.quantile(means, [.025, .975])
                rows.append(dict(stage=stage, host=host, dataset=dataset, comparison=mode, rounds=12,
                    effect_pct=100*np.expm1(mean), ci_low=100*np.expm1(lo), ci_high=100*np.expm1(hi),
                    bootstrap_low=100*np.expm1(blo), bootstrap_high=100*np.expm1(bhi),
                    p=float(stats.ttest_1samp(delta, 0).pvalue), log_effect_sd=sd,
                    paired_dz=mean/sd, full_cv_pct=100*full.std(ddof=1)/full.mean(),
                    baseline_cv_pct=100*base.std(ddof=1)/base.mean(),
                    first_half_pct=100*np.expm1(delta[:6].mean()), second_half_pct=100*np.expm1(delta[6:].mean())))
for r, p in zip(rows, holm([r['p'] for r in rows])):
    r['holm_p'] = p
with (out/'results.csv').open('w', newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'input_hashes.json').write_text(json.dumps(manifest,indent=2))
lines=['# Stage 5 statistical analysis', '',
'Analyzed 28 paired comparisons from the saved Stage 3 and 4 Sobel experiments. Each comparison has 12 matched rounds in one session per host. No new benchmarks were run.', '',
'Effects are geometric mean throughput changes for the full scheduler relative to the named baseline or disabled component. The primary interval is a pointwise 95% Student t interval on paired log throughput ratios. The CSV also includes a 50,000-resample paired percentile bootstrap, variability, standardized paired effects and first/second-half sensitivity. Holm correction covers all 28 two-sided t tests as one exploratory family.', '',
'## Limits', '',
'Round independence and approximately normal log-ratio means are assumptions. Thermal drift, order effects and serial dependence can violate them. A corrected p-value does not establish independent replication. Images within a timed batch are not independent performance trials. Intervals are pointwise and do not share the familywise correction applied to p-values. The study was analyzed after observing its results, so these are exploratory findings.', '',
'Earlier repeatability runs used three fresh-process sessions on the same laptop and boot. Their recorded calibration benefit was inconsistent. Stage 3 and 4 runs must not be pooled across stages as if conditions were identical.', '',
'## Results', '', '| Stage | Host | Dataset | Baseline / disabled component | Change | 95% interval | Holm p |', '|---|---|---|---|---:|---:|---:|']
for r in rows:
    lines.append(f"| {r['stage']} | {r['host']} | {r['dataset']} | {r['comparison']} | {r['effect_pct']:+.2f}% | {r['ci_low']:+.2f} to {r['ci_high']:+.2f}% | {r['holm_p']:.4f} |")
lines += ['', '## Reproduction and next evidence', '',
'Run `python -B research/stage5/analyze.py` from the repository root. Both original audits must pass before analysis. Input hashes identify every runs.csv. CSV and vector PDF/SVG figures accompany this report.', '',
'Before a confirmatory paper claim, predefine the primary comparisons and repeat the full baseline and ablation protocols in independently initialized sessions on each host. Keep calibration cost, end-to-end wall time, temperature and competing workload records. Analyze those sessions as the independent units. No universal scheduling winner is established by the present data.', '',
'Methods reference: [SciPy paired statistical tests](https://docs.scipy.org/doc/scipy/reference/stats.html).']
(out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
for stage in ['stage3','stage4']:
    subset=[r for r in rows if r['stage']==stage]
    fig,ax=plt.subplots(figsize=(10, max(4,len(subset)*.32)))
    for i,r in enumerate(subset):
        color='#126568' if r['holm_p']<.05 else '#777777'
        ax.plot([r['ci_low'],r['ci_high']],[i,i],color=color)
        ax.plot(r['effect_pct'],i,'o',color=color,markersize=4)
    ax.set_yticks(range(len(subset)),[f"{r['host']} / {r['dataset']} / {r['comparison']}" for r in subset])
    ax.invert_yaxis();ax.axvline(0,color='black',linewidth=.7)
    ax.set_xlabel('Throughput change (%) with pointwise 95% interval')
    ax.set_title(f'{stage.title()} exploratory effects; teal = Holm p < 0.05')
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    for ext in ['png','svg','pdf']:fig.savefig(out/f'{stage}_effects.{ext}',dpi=180)
    plt.close(fig)
print('Audits passed. 28 comparisons saved.')
for r in rows:
    if r['holm_p']<.05:print(r['stage'],r['host'],r['dataset'],r['comparison'],round(r['effect_pct'],2),round(r['holm_p'],5))
