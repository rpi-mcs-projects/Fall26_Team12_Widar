"""Run deterministic synthetic experiments or analyze decoded measured CSI.

Examples:
  python run_project.py synthetic
  python run_project.py measured data.npz --static 0 3 --motion 4 14 --carrier-hz 5.2e9
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys
import time
import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .widar_core import (Config, C, analyze, uniform_csi, uniform_power, filter_power,
                        window_correlations, correlation)

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    rows = list(rows)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def synthetic_csi(seed=0, snr_db=0, fs=90.5, scenario='noise', common_gain=0.):
    """Simple static + coherent moving reflection + circular complex AWGN.

    SNR is moving-reflection power / complex receiver-noise power during motion,
    BEFORE squaring, filtering and PCA. No target is present for first 3 seconds.
    This deliberately simple channel is not a human-body/RF-hardware simulator.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(round(14*fs))/fs
    nsc = 52
    offsets = np.arange(-26, 27); offsets = offsets[offsets != 0]
    carriers = 5.2e9 + offsets*312500
    elapsed = np.maximum(t-3, 0)
    freq = 16+6*np.sin(2*np.pi*elapsed/10)
    # Analytic integral: phase(t) = 2*pi*integral frequency dt.
    cycles = 16*elapsed + 60/(2*np.pi)*(1-np.cos(2*np.pi*elapsed/10))
    phase = 2*np.pi*cycles[:, None]*(carriers/5.2e9)[None, :]
    static = (1+.12*rng.normal(size=nsc))*np.exp(1j*.12*rng.normal(size=nsc))
    amp = .18*(.7+.6*rng.random(nsc))
    dynamic = amp[None, :]*np.exp(1j*(phase+.12*rng.normal(size=nsc)))
    ramp = np.clip((t-3)/.25, 0, 1)
    dynamic *= ramp[:, None]
    noise_power = float(np.mean(amp**2)/10**(snr_db/10))
    noise = np.sqrt(noise_power/2)*(rng.normal(size=phase.shape)+1j*rng.normal(size=phase.shape))
    interference = np.zeros_like(dynamic)
    if scenario == 'bursts':
        for center, nuisance_f in [(5.,30.),(7.,8.),(9.,32.),(11.,7.)]:
            envelope = np.exp(-.5*((t-center)/.055)**2)
            interference += .8*envelope[:,None]*np.exp(2j*np.pi*nuisance_f*t[:,None])
    elif scenario == 'persistent':
        # Identifiability failure control: another smooth, stronger reflection.
        interference = .32*ramp[:,None]*np.exp(2j*np.pi*29*t[:,None]) * np.ones((1,nsc))
    elif scenario != 'noise':
        raise ValueError('Unknown scenario')
    gain = 1+common_gain*np.sin(2*np.pi*6*t)
    h = gain[:,None]*(static[None,:]+dynamic+interference)+noise
    return dict(timestamps=t, csi=h, truth_plcr=C/5.2e9*freq,
        metadata=dict(source='SYNTHETIC',seed=seed,requested_snr_db=snr_db,
            snr_definition='moving-reflection power / complex AWGN power, pre-power-processing',
            fs=fs, scenario=scenario,common_gain=common_gain,carrier_hz=5.2e9,
            subcarriers=52,spacing_hz=312500, static_interval=[.5,2.5],
            motion_interval=[3.5,13.5]))


def evaluate(result, sample, margin=.75):
    t = result['time']
    truth = np.interp(t, sample['timestamps'], sample['truth_plcr'])
    # Same interior frames for every estimator; omit filter/STFT interval edges.
    interval = sample['metadata']['motion_interval']
    mask = (t>=interval[0]+margin)&(t<=interval[1]-margin)
    if not mask.any(): raise ValueError('No interior evaluation frames')
    rows=[]
    for method,key in [('peak','plcr_peak'),('dp','plcr_dp'),('dp_smooth','plcr_smooth')]:
        error=result[key][mask]-truth[mask]
        a=np.abs(np.diff(result[key])/np.diff(t))
        rows.append(dict(method=method,rmse_mps=float(np.sqrt(np.mean(error**2))),
            mae_mps=float(np.mean(np.abs(error))),median_abs_error_mps=float(np.median(np.abs(error))),
            acceleration_violation_fraction=float(np.mean(a>result['metadata']['config']['max_acceleration']+1e-7)),
            evaluated_frames=int(mask.sum())))
    return rows


def run_sample(sample, config):
    m=sample['metadata']
    return analyze(sample['timestamps'],sample['csi'],m['static_interval'],m['motion_interval'],config)


def save_result(folder, name, result, sample=None):
    write_json(folder/(name+'_metadata.json'), result['metadata'])
    rows=[]
    for i,t in enumerate(result['time']):
        row=dict(time_s=t,peak_plcr_mps=result['plcr_peak'][i],
                 dp_plcr_mps=result['plcr_dp'][i],smoothed_plcr_mps=result['plcr_smooth'][i])
        if sample is not None:
            row['truth_plcr_mps']=np.interp(t,sample['timestamps'],sample['truth_plcr'])
        rows.append(row)
    write_csv(folder/(name+'_trajectory.csv'),rows)
    np.savez_compressed(folder/(name+'_spectrogram.npz'),time=result['time'],
        frequency_hz=result['frequency'],spectral_power=result['spectral_power'])


def plot_trajectory(folder,name,result,sample=None):
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,constrained_layout=True)
    w=result['spectral_power']; db=10*np.log10(np.maximum(w,1e-15)/max(float(w.max()),1e-15))
    mesh=axes[0].pcolormesh(result['time'],result['frequency']*result['metadata']['wavelength_m'],
                           db,shading='auto',vmin=-40,vmax=0,cmap='magma')
    fig.colorbar(mesh,ax=axes[0],label='Relative power (dB)')
    axes[0].set_ylabel('|PLCR| (m/s)'); axes[0].set_title(name.replace('_',' '))
    axes[1].plot(result['time'],result['plcr_peak'],color='.65',label='Spectral peak',lw=1)
    axes[1].plot(result['time'],result['plcr_dp'],label='Acceleration-constrained DP',lw=1.4)
    axes[1].plot(result['time'],result['plcr_smooth'],label='DP + 0.1 s moving average',lw=1)
    if sample is not None:
        truth=np.interp(result['time'],sample['timestamps'],sample['truth_plcr'])
        for ax in axes: ax.plot(result['time'],truth,'c--',lw=1.6,label='Synthetic truth')
    axes[1].legend(fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.19))
    axes[1].set(xlabel='Time (s)',ylabel='|PLCR| (m/s)')
    for ax in axes: ax.grid(alpha=.2)
    fig.savefig(folder/(name+'.png'),dpi=160);plt.close(fig)


def correlation_diagnostic(folder):
    rows=[]; matrices={}
    for gain in [0.,.08]:
        sample=synthetic_csi(seed=2026,snr_db=10,common_gain=gain)
        t,h,fs,_=uniform_csi(sample['timestamps'],sample['csi'])
        p=np.abs(h)**2
        # Normalization is diagnostic only: denominator couples all channels.
        normalized=p/np.maximum(p.mean(axis=1,keepdims=True),np.finfo(float).tiny)
        variants={'raw':p,'filtered':filter_power(p,fs,Config()),
                  'packet_normalized_filtered':filter_power(normalized,fs,Config())}
        for variant,x in variants.items():
            for activity,limits in [('standing',(.5,2.5)),('walking',(4.25,12.75))]:
                segment=x[(t>=limits[0])&(t<limits[1])]
                _,means,rs=window_correlations(segment,fs)
                rows.append(dict(source='synthetic',common_gain=gain,variant=variant,
                    activity=activity,mean_window_correlation=float(np.nanmean(means)),
                    windows=len(means)))
                matrices[(gain,variant,activity)]=np.nanmean(rs,axis=0)
    write_csv(folder/'synthetic_correlation_diagnostic.csv',rows)
    fig,axes=plt.subplots(2,3,figsize=(11,7),constrained_layout=True)
    for i,gain in enumerate([0.,.08]):
        for j,(variant,activity) in enumerate([('filtered','standing'),('filtered','walking'),
                                              ('packet_normalized_filtered','standing')]):
            im=axes[i,j].imshow(matrices[(gain,variant,activity)],vmin=-1,vmax=1,cmap='coolwarm')
            axes[i,j].set_title(f'{activity}; {variant.replace("_"," ")}\ngain modulation={gain}',fontsize=9)
            axes[i,j].set(xlabel='Subcarrier',ylabel='Subcarrier')
    fig.colorbar(im,ax=axes,label='Signed Pearson correlation',shrink=.8)
    fig.suptitle('SYNTHETIC diagnostic: shared gain can correlate a static channel')
    fig.savefig(folder/'synthetic_correlation_diagnostic.png',dpi=150);plt.close(fig)
    return rows


def synthetic_suite(out,seeds):
    out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    config=Config()
    example_metrics=[]
    for scenario in ['noise','bursts','persistent']:
        sample=synthetic_csi(seed=2026,snr_db=0,scenario=scenario)
        result=run_sample(sample,config)
        name='synthetic_'+scenario
        save_result(out,name,result,sample);plot_trajectory(out,name,result,sample)
        for row in evaluate(result,sample): example_metrics.append(dict(scenario=scenario,**row))
        if scenario=='bursts':
            np.savez_compressed(out/'synthetic_input.npz',timestamps=sample['timestamps'],
                csi=sample['csi'],truth_plcr=sample['truth_plcr'],metadata_json=json.dumps(sample['metadata']))
    write_csv(out/'example_metrics.csv',example_metrics)
    trials=[]
    for scenario in ['noise','bursts']:
        for snr in [-15,-10,-5,0,5,10,20]:
            for seed in range(seeds):
                sample=synthetic_csi(seed=1000+seed,snr_db=snr,scenario=scenario)
                result=run_sample(sample,config)
                for row in evaluate(result,sample):
                    trials.append(dict(scenario=scenario,snr_db=snr,seed=1000+seed,**row))
            print(f'Finished {scenario}, SNR={snr} dB, {seeds} seeds',flush=True)
    write_csv(out/'noise_trials.csv',trials)
    summaries=[]; paired=[]
    rng=np.random.default_rng(400)
    for scenario in ['noise','bursts']:
        for snr in [-15,-10,-5,0,5,10,20]:
            for method in ['peak','dp','dp_smooth']:
                values=np.array([r['rmse_mps'] for r in trials if r['scenario']==scenario and r['snr_db']==snr and r['method']==method])
                boot=np.mean(rng.choice(values,(2000,len(values)),replace=True),axis=1)
                summaries.append(dict(scenario=scenario,snr_db=snr,method=method,seeds=seeds,
                    mean_rmse_mps=float(values.mean()),std_across_seeds_mps=float(values.std(ddof=1)) if seeds>1 else 0.,
                    bootstrap95_low=float(np.quantile(boot,.025)),bootstrap95_high=float(np.quantile(boot,.975))))
            peak=np.array([r['rmse_mps'] for r in trials if r['scenario']==scenario and r['snr_db']==snr and r['method']=='peak'])
            dp=np.array([r['rmse_mps'] for r in trials if r['scenario']==scenario and r['snr_db']==snr and r['method']=='dp'])
            difference=dp-peak
            boot=np.mean(rng.choice(difference,(2000,seeds),replace=True),axis=1)
            paired.append(dict(scenario=scenario,snr_db=snr,mean_dp_minus_peak_rmse_mps=float(difference.mean()),
                bootstrap95_low=float(np.quantile(boot,.025)),bootstrap95_high=float(np.quantile(boot,.975))))
    write_csv(out/'noise_summary.csv',summaries);write_csv(out/'paired_comparison.csv',paired)
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,constrained_layout=True)
    for ax,scenario in zip(axes,['noise','bursts']):
        for method in ['peak','dp','dp_smooth']:
            selected=[r for r in summaries if r['scenario']==scenario and r['method']==method]
            x=np.array([r['snr_db'] for r in selected]);y=np.array([r['mean_rmse_mps'] for r in selected])
            ax.plot(x,y,'o-',label=method)
            ax.fill_between(x,[r['bootstrap95_low'] for r in selected],[r['bootstrap95_high'] for r in selected],alpha=.12)
        ax.set(title='SYNTHETIC: '+scenario,xlabel='Pre-processing moving-reflection SNR (dB)');ax.grid(alpha=.25)
    axes[0].set_ylabel('|PLCR| RMSE (m/s)');axes[1].legend()
    fig.suptitle(f'Mean over {seeds} channel/noise seeds; shaded bootstrap 95% intervals')
    fig.savefig(out/'noise_robustness.png',dpi=160);plt.close(fig)
    sensitivity=[]
    for fs in [90.5,180.,1000.]:
        for window in [.125,.25,.5,1.]:
            for seed in range(min(seeds,4)):
                sample=synthetic_csi(seed=2000+seed,snr_db=0,fs=fs,scenario='bursts')
                cfg=Config(window_seconds=window,high_hz=35 if fs<180 else 80)
                result=run_sample(sample,cfg)
                for row in evaluate(result,sample): sensitivity.append(dict(fs_hz=fs,window_s=window,
                    high_hz=cfg.high_hz,seed=2000+seed,**row))
        print(f'Finished sampling/window sensitivity at {fs} Hz',flush=True)
    write_csv(out/'sampling_window_sensitivity.csv',sensitivity)
    # Broader parameter checks, holding the signal seed/SNR fixed across settings.
    parameters=[]
    for field,values in [('selected_subcarriers',[5,10,20,40]),
                         ('max_acceleration',[.5,1.6,3.2,6.4,12.8]),('high_hz',[25.,30.,35.,40.])]:
        for value in values:
            for seed in range(min(seeds,4)):
                sample=synthetic_csi(seed=3000+seed,snr_db=0,scenario='bursts')
                cfg=Config(**{field:value}); result=run_sample(sample,cfg)
                for row in evaluate(result,sample): parameters.append(dict(parameter=field,value=value,
                    seed=3000+seed,**row))
    write_csv(out/'parameter_sensitivity.csv',parameters)
    correlations=correlation_diagnostic(out)
    write_json(out/'run_manifest.json',dict(source='synthetic; no new measured-data result',
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,
        platform=platform.platform(),seeds=seeds,config=config.__dict__,
        runtime_seconds=time.perf_counter()-started,
        evaluation='RMSE per seed on [4.25,12.75] s; bootstrap resamples seeds, not correlated frames',
        input_hash=hashlib.sha256((out/'synthetic_input.npz').read_bytes()).hexdigest()))
    from .build_review import rebuild
    rebuild(out)


def measured(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    source='user-supplied decoded CSI; provenance must be verified before treating as measured'
    with np.load(args.input,allow_pickle=False) as data:
        if 'timestamps' not in data or 'csi' not in data:
            raise ValueError('NPZ requires timestamps and complex csi arrays')
        config=Config(carrier_hz=args.carrier_hz,high_hz=args.high_hz,window_seconds=args.window)
        result=analyze(data['timestamps'],data['csi'],args.static,args.motion,config)
        t,p,fs,_=uniform_power(data['timestamps'],data['csi'])
        if 'metadata_json' in data:
            supplied=json.loads(str(data['metadata_json']))
            if supplied.get('source')=='SYNTHETIC':
                source='SYNTHETIC input through decoded-CSI CLI; not measured data'
    result['metadata']['source']=source
    result['metadata']['input_sha256']=hashlib.sha256(args.input.read_bytes()).hexdigest()
    save_result(out,'decoded_input',result)
    plot_trajectory(out,'synthetic_interface_check' if source.startswith('SYNTHETIC') else 'decoded_input',result)
    rows=[]
    for variant,x in [('raw',p),('filtered',filter_power(p,fs,config)),
        ('packet_normalized_filtered',filter_power(p/np.maximum(p.mean(axis=1,keepdims=True),1e-20),fs,config))]:
        for activity,interval in [('standing',args.static),('walking',args.motion)]:
            tt,means,rs=window_correlations(x[(t>=interval[0])&(t<interval[1])],fs)
            for timestamp,value in zip(tt,means):rows.append(dict(variant=variant,activity=activity,
                time_s=timestamp+interval[0],mean_off_diagonal_correlation=value))
            np.save(out/f'{variant}_{activity}_correlation.npy',np.nanmean(rs,axis=0))
    write_csv(out/'measured_correlation_windows.csv',rows)
    print('Decoded-CSI analysis complete; '+source+'. PLCR is unsigned; no ground-truth error metric.')


def build_report(out,examples,summary,paired,sensitivity,parameters,correlations,seeds):
    def table(rows,keys):
        def cell(v): return f'{v:.4f}' if isinstance(v,float) else str(v)
        return '| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+''.join('| '+' | '.join(cell(r[k]) for k in keys)+' |\n' for r in rows)
    selected=[r for r in summary if r['snr_db'] in [-10,0,10] and r['method'] in ['peak','dp']]
    zero={(r['scenario'],r['method']):r['mean_rmse_mps'] for r in summary if r['snr_db']==0}
    worst_noise=next(r for r in paired if r['scenario']=='noise' and r['snr_db']==-15)
    highlights=(f"At 0 dB, mean noise-only RMSE was {zero[('noise','peak')]:.4f} m/s for both peak picking and DP. "
        f"For burst interference, peak picking averaged {zero[('bursts','peak')]:.4f} m/s and DP {zero[('bursts','dp')]:.4f} m/s: "
        "the acceleration constraint made these burst-case errors larger, despite removing acceleration violations. "
        f"At -15 dB in noise alone, DP-minus-peak RMSE was {worst_noise['mean_dp_minus_peak_rmse_mps']:.4f} m/s "
        f"(seed-bootstrap 95% interval {worst_noise['bootstrap95_low']:.4f} to {worst_noise['bootstrap95_high']:.4f}). "
        "These results support a conditional continuity benefit, not universal superiority. Strong bursts can attract the linear-power objective; "
        "constrained transitions then spread the excursion across more frames. The stronger persistent reflection defeats both methods.\n\n")
    text='''# Widar project: software evaluation for review

**Status: synthetic evaluation completed; measured replication remains pending.**
This package implements the report's scoped unsigned path-length-change-rate (PLCR) pipeline. It does not reproduce human velocity/location accuracy or establish agreement with Widar's field experiments.

## Completed and pending

| Action from midterm | Status and evidence |
| --- | --- |
| PCA, STFT, constrained PLCR extraction | Implemented and exercised; trajectory plots, CSVs and metadata included. |
| Known-ground-truth noise robustness | Completed across two scenarios and seven SNR settings, with independent random seeds. |
| Parameter evaluation | Sampling rate, STFT duration, selected subcarrier count, upper passband and acceleration sweeps completed. |
| Shared-power explanation for high standing correlation | Demonstrated as a possible mechanism in synthetic data; not established as the explanation for ReWiS. |
| Additional matched ReWiS captures / Figure 3 replication | Pending. No raw CSI captures were available locally. The prior ZIP could not be downloaded because the transfer runtime failed DNS resolution. |
| Measured Figure 4 comparison | Pending measured input. A decoded-CSI NPZ command is provided. |
| Full human trajectory / hardware experiments | Outside the implemented scope. |

## Method and relationship to the paper

Widar [1, Secs. 4.1–4.2] filters CSI power at 2–80 Hz, ranks subcarriers by correlation increase from static segments, selects 20, applies PCA1 and a Gaussian STFT, and maximizes total spectral power subject to an acceleration constraint. It uses a 0.125 s window and a 6.4 m/s² PLCR acceleration bound.

This implementation uses zero-phase fourth-order Butterworth filtering and a declared static reference. Selection ranks each subcarrier's mean signed off-diagonal correlation increase in 0.5 s, half-overlapping segments. Local PCA signs are aligned over their overlap and combined by weighted overlap-add. These details are explicit implementation choices rather than a claim of identical author code.

The primary adaptation uses a 2–35 Hz band at 90.5 samples/s and a 0.5 s Gaussian window; the original 0.125 s duration is also evaluated. FFT padding gives about 1 Hz bin spacing, **not 1 Hz physical resolution**. The hop is chosen so at least one frequency-bin change can satisfy the physical acceleration bound. The dynamic program maximizes the sum of linear spectral power; peak picking uses the identical spectrum. An optional 0.1 s moving average is reported separately.

Conversion is |r| = (c/fc)|fD|. CSI power loses Doppler sign. PLCR is the reflected path's rate of length change, **not the person's speed**. No direction, multi-link location solve, or movement classifier is implemented.

## Synthetic experiment definition

The channel adds one constant complex path, one time-varying reflection and circular complex Gaussian receiver noise across 52 subcarriers. The reflected path has a 10–22 Hz smooth frequency trajectory at 5.2 GHz. The first 3 s contain no moving reflection. This is a deliberately simplified channel; it does not simulate a complete human body, NIC AGC, or the original experimental geometry.

SNR means moving-reflection power divided by receiver-noise power **before** computing CSI power or applying preprocessing. The burst case adds short nuisance reflections. The persistent case adds a stronger smooth reflection as an identifiability failure control. Truth is passed only to scoring and plotting, never to selection or the tracker.

All methods use the same interior frames, 4.25–12.75 s. Each seed changes channel coefficients and noise. Within an SNR/scenario comparison, methods receive the same input. Bootstrap intervals resample seeds, not dependent STFT frames. These intervals characterize this simulation only.

## Results

'''+highlights+'''
### Fixed example (seed 2026, SNR 0 dB)

'''+table(examples,['scenario','method','rmse_mps','mae_mps','acceleration_violation_fraction'])+'''
![Example with noise](synthetic_noise.png)

![Example with bursts](synthetic_bursts.png)

![Failure control](synthetic_persistent.png)

### Noise sweep

'''+f'{seeds} seeds per scenario/SNR; 7 SNR values and 2 scenarios.\n\n'+table(selected,['scenario','snr_db','method','mean_rmse_mps','bootstrap95_low','bootstrap95_high'])+'''
![Noise robustness](noise_robustness.png)

Constrained tracking enforces continuity, but a smooth path can still be the wrong reflection. Its benefit must be judged from the measured error tables, not from visual smoothness. The persistent-interference control specifically tests that limitation. A positive value in paired_comparison.csv means DP performed worse than peak picking.

### Sampling and window checks

'''
    aggregated=[]
    for fs in [90.5,180.,1000.]:
        for window in [.125,.25,.5,1.]:
            for method in ['peak','dp']:
                vals=[r['rmse_mps'] for r in sensitivity if r['fs_hz']==fs and r['window_s']==window and r['method']==method]
                aggregated.append(dict(fs_hz=fs,window_s=window,method=method,mean_rmse_mps=float(np.mean(vals))))
    text+=table(aggregated,['fs_hz','window_s','method','mean_rmse_mps'])+'''
These tests change both sample rate and the allowed upper band (35 Hz at 90.5 Hz; 80 Hz at 180/1000 Hz). They are operational configurations, not an isolated causal estimate of sample-rate effects. Independent noise draws at different rates also prevent exact cross-rate pairing. A short window can have fine FFT spacing and still blur neighboring components. Parameter sweeps use four seeds and are exploratory, not a held-out optimization study.

![Window and sampling sensitivity](sampling_window_sensitivity.png)

![Other parameter sensitivity](parameter_sensitivity.png)

### Shared-power correlation diagnostic

![Synthetic correlation diagnostic](synthetic_correlation_diagnostic.png)

A common multiplicative gain changes all subcarriers together even with no moving target. Dividing each packet's power by its subcarrier mean is included only as a diagnostic: it can suppress real common motion and introduce dependence through a shared denominator. It is not part of the main PLCR estimator and must not be used to force the expected correlation ordering.

## Measured-data status and next step

The midterm reported mean walking correlation 0.461 and standing correlation 0.732 for one capture pair. Those are **prior report values**, not newly verified results. The additional matched-capture check remains necessary. ReWiS's official repository [2] links raw PCAP recordings and separately formatted/preprocessed frames; formatted learning data should not be assumed to preserve timing or the needed complex CSI.

Use independently decoded complex CSI and real packet timestamps with the measured command in README.md. Supply actual RF center frequency and confirmed static/motion intervals. The tool rejects duplicate timestamps, nonfinite CSI and gaps exceeding three median packet intervals; split gappy captures rather than silently bridging them. Linear resampling does not cure aliasing. Check capture format, subcarrier indexing, bandwidth, receiver/antenna identifiers and channel before drawing conclusions.

The next measured experiment should use matched recordings from the same environment, receiver, antenna and configuration; process raw and filtered power identically and retain all capture-level results. Overlapping windows are not independent repetitions. Without measured motion truth, spectrogram continuity is qualitative and cannot establish PLCR accuracy.

## Reproduction and evidence

Run `python -m unittest discover -s tests -v`, then `python -m widar.run_project synthetic --seeds 12`. All computation is local and offline. `run_manifest.json` records runtime versions, configuration and the synthetic-input SHA-256. CSV files retain per-seed and per-frame results. The separate README lists input conventions and commands. `file_manifest.json` records output checksums. The attached midterm was not overwritten.

## References

[1] K. Qian, C. Wu, Z. Yang, Y. Liu, and K. Jamieson, “Widar: Decimeter-Level Passive Tracking via Velocity Monitoring with Commodity Wi-Fi,” Proc. ACM MobiHoc, 2017, doi: 10.1145/3084041.3084067. https://cswu.me/papers/MobiHoc17_widar_paper.pdf (Secs. 4.1–4.2, printed pp. 5–6).

[2] Restuccia Group, “ReWiS,” official dataset/code repository. https://github.com/Restuccia-Group/ReWiS (accessed Nov. 30, 2026).
'''
    if (ROOT/'measured_results'/'MEASURED_REPORT.html').exists():
        text=text.replace('**Status: synthetic evaluation completed; measured replication remains pending.**',
            '**Status: synthetic evaluation completed; the measured ReWiS follow-up is now available separately.**\n\n'
            'See [the measured report](../measured_results/MEASURED_REPORT.html): 48 captures, 24 matched pairs, '
            'and measured PLCR processing at both STFT durations. Only 3/24 primary pairs show walking-greater correlation.')
        text=text.replace('| Additional matched ReWiS captures / Figure 3 replication | Pending. No raw CSI captures were available locally. The prior ZIP could not be downloaded because the transfer runtime failed DNS resolution. |',
            '| Additional matched ReWiS captures / Figure 3 comparison | Completed in the measured follow-up: all 24 selected matched pairs; mixed agreement with the paper. |')
        text=text.replace('| Measured Figure 4 comparison | Pending measured input. A decoded-CSI NPZ command is provided. |',
            '| Measured Figure 4-style processing | Completed for all 24 walking captures at both window durations; accuracy remains unverified without motion truth. |')
        text=text.replace('The additional matched-capture check remains necessary.',
            'The additional matched-capture check is now complete and documented in the separate measured report; the older numerical values are not exactly reproduced.')
    (out/'REVIEW_REPORT.md').write_text(text,encoding='utf-8')
    # A self-contained HTML preview, including PNGs as data URLs; no external scripts.
    import base64,html,re
    def inline(value):
        value=html.escape(value)
        value=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',value)
        return re.sub(r'`([^`]+)`',r'<code>\1</code>',value)
    lines=text.splitlines(); body=[];in_table=False
    for line in lines:
        if line.startswith('|'):
            if not in_table:body.append('<table>');in_table=True
            cells=[x.strip() for x in line.strip('|').split('|')]
            if all(set(x)<=set('-: ') for x in cells):continue
            body.append('<tr>'+''.join('<td>'+inline(x)+'</td>' for x in cells)+'</tr>');continue
        if in_table:body.append('</table>');in_table=False
        match=re.match(r'!\[(.*?)\]\((.*?)\)',line)
        if match:
            encoded=base64.b64encode((out/match.group(2)).read_bytes()).decode()
            body.append(f'<img alt="{html.escape(match.group(1))}" src="data:image/png;base64,{encoded}">');continue
        if line.startswith('#'):
            level=len(line)-len(line.lstrip('#'));body.append(f'<h{level}>'+inline(line[level:].strip())+f'</h{level}>')
        elif line:body.append('<p>'+inline(line)+'</p>')
    (out/'REVIEW_REPORT.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>Widar review</title><style>body{font:16px/1.6 system-ui;max-width:1080px;margin:40px auto;padding:0 24px;color:#182a3b}h1,h2,h3{line-height:1.25}table{border-collapse:collapse;font-size:13px;width:100%;margin:20px 0}td{padding:8px;border:1px solid #cdd5df}tr:first-child{background:#e6eff7;font-weight:bold}img{max-width:100%;margin:12px 0}p{margin:12px 0}</style></head><body>'+''.join(body)+'</body></html>',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    syn=sub.add_parser('synthetic');syn.add_argument('--seeds',type=int,default=12)
    syn.add_argument('--output',type=Path,default=ROOT/'results')
    real=sub.add_parser('measured');real.add_argument('input',type=Path)
    real.add_argument('--static',nargs=2,type=float,required=True)
    real.add_argument('--motion',nargs=2,type=float,required=True)
    real.add_argument('--carrier-hz',type=float,required=True)
    real.add_argument('--high-hz',type=float,default=35.)
    real.add_argument('--window',type=float,default=.5)
    real.add_argument('--output',type=Path,default=ROOT/'measured_results')
    args=parser.parse_args()
    if args.command=='synthetic':
        if args.seeds<2:parser.error('Use at least two seeds for uncertainty estimates')
        synthetic_suite(args.output,args.seeds)
    else:measured(args)


if __name__=='__main__':main()
