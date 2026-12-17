"""Regenerate the review and summary figures from saved numerical results.

Does not rerun/tune experiments. Run after python -m widar.run_project synthetic.
"""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .run_project import ROOT, build_report, synthetic_csi, run_sample, plot_trajectory
from .widar_core import Config


def read_rows(path):
    with path.open(encoding='utf-8') as handle:
        rows=list(csv.DictReader(handle))
    for row in rows:
        for key,value in row.items():
            try:row[key]=float(value)
            except ValueError:pass
    return rows


def rebuild(out=None):
    out=out or ROOT/'results'
    examples=read_rows(out/'example_metrics.csv')
    summary=read_rows(out/'noise_summary.csv')
    paired=read_rows(out/'paired_comparison.csv')
    sensitivity=read_rows(out/'sampling_window_sensitivity.csv')
    parameters=read_rows(out/'parameter_sensitivity.csv')
    correlations=read_rows(out/'synthetic_correlation_diagnostic.csv')
    seeds=json.loads((out/'run_manifest.json').read_text())['seeds']
    for scenario in ['noise','bursts','persistent']:
        sample=synthetic_csi(seed=2026,snr_db=0,scenario=scenario)
        result=run_sample(sample,Config())
        plot_trajectory(out,'synthetic_'+scenario,result,sample)
        # Check rebuilt examples still match the stored per-frame numbers.
        saved=read_rows(out/('synthetic_'+scenario+'_trajectory.csv'))
        np.testing.assert_allclose(result['plcr_dp'],[r['dp_plcr_mps'] for r in saved],rtol=1e-12,atol=1e-12)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True,constrained_layout=True)
    for ax,fs in zip(axes,[90.5,180.,1000.]):
        for method in ['peak','dp']:
            windows=[.125,.25,.5,1.]
            means=[np.mean([r['rmse_mps'] for r in sensitivity if r['fs_hz']==fs and r['window_s']==w and r['method']==method]) for w in windows]
            ax.plot(windows,means,'o-',label=method)
        ax.set(title=f'{fs:g} samples/s',xlabel='Gaussian STFT duration (s)');ax.grid(alpha=.25)
    axes[0].set_ylabel('Mean |PLCR| RMSE (m/s)');axes[-1].legend()
    fig.suptitle('SYNTHETIC bursts, 0 dB; four seeds per configuration')
    fig.savefig(out/'sampling_window_sensitivity.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True,constrained_layout=True)
    for ax,field,label in zip(axes,['selected_subcarriers','max_acceleration','high_hz'],
        ['Selected subcarriers','PLCR acceleration bound (m/s²)','Upper passband (Hz)']):
        values=sorted(set(r['value'] for r in parameters if r['parameter']==field))
        for method in ['peak','dp']:
            means=[np.mean([r['rmse_mps'] for r in parameters if r['parameter']==field and r['value']==v and r['method']==method]) for v in values]
            ax.plot(values,means,'o-',label=method)
        ax.set_xlabel(label);ax.grid(alpha=.25)
    axes[0].set_ylabel('Mean |PLCR| RMSE (m/s)');axes[-1].legend()
    fig.suptitle('SYNTHETIC bursts, 0 dB; exploratory parameter checks, four seeds')
    fig.savefig(out/'parameter_sensitivity.png',dpi=160);plt.close(fig)
    build_report(out,examples,summary,paired,sensitivity,parameters,correlations,seeds)
    manifest=[]
    for path in sorted(out.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and 'cli_check' not in path.parts and path.name!='file_manifest.json':
            manifest.append(dict(path=path.relative_to(out).as_posix(),bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (out/'file_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Rebuilt review; verified saved trajectories; recorded {len(manifest)} file hashes.')


if __name__=='__main__':rebuild()
