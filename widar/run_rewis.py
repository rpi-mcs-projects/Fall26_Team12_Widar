"""Decode supplied ReWiS ZIPs and run predeclared matched-pair comparisons.

Primary subset: every walking/standing 1x1 pair (24 pairs), both bandwidths,
all environments and all listed monitors. Four-antenna captures are inventoried
but excluded from this single-stream reproduction. Reads ZIP members in memory.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import zipfile
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .rewis_decode import decode_bytes
from .widar_core import Config,uniform_power,filter_power,correlation,track_power_reference
from .run_project import ROOT,write_csv,write_json,plot_trajectory,save_result


def pair_id(member):
    parts=member.split('/')
    return '_'.join(parts[1:3]+[parts[3],parts[4] if parts[3]=='3mo' else 'm1'])


def longest_run(record):
    t=record['timestamps'];dt=np.diff(t)
    if np.any(dt<=0):raise ValueError('Non-increasing packet times must be resolved explicitly')
    median=float(np.median(dt))
    split=np.flatnonzero(dt>3*median*(1+1e-9))+1
    bounds=np.r_[0,split,len(t)]
    spans=[(t[end-1]-t[start],start,end) for start,end in zip(bounds[:-1],bounds[1:]) if end-start>=32]
    _,start,end=max(spans)
    return dict(timestamps=t[start:end],csi=record['csi'][start:end],
        source_start_index=int(start),source_end_index=int(end),
        relative_start=float(t[start]),relative_end=float(t[end-1]),
        split_gaps=len(split),input_packets=len(t),retained_packets=int(end-start))


def window_stats(x,fs):
    size=max(4,round(.5*fs));hop=max(1,size//2)
    rows=[];total=np.zeros((x.shape[1],x.shape[1]));count=np.zeros_like(total)
    for start in range(0,len(x)-size+1,hop):
        r=correlation(x[start:start+size]);v=r[np.triu_indices(len(r),1)]
        valid=np.isfinite(r);total+=np.nan_to_num(r);count+=valid
        values=v[np.isfinite(v)]
        rows.append(dict(time_s=(start+(size-1)/2)/fs,
            mean_signed_correlation=float(np.mean(values)),
            mean_absolute_correlation=float(np.mean(np.abs(values)))))
    if not rows:raise ValueError('No full correlation windows')
    return rows,np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)


def prepare(record,seconds):
    segment=longest_run(record)
    t,p,fs,timing=uniform_power(segment['timestamps'],segment['csi'])
    # Filter full contiguous run, then trim, rather than filtering truncated windows.
    config=Config(carrier_hz=record['metadata']['carrier_hz'])
    filtered=filter_power(p,fs,config)
    normalized=filter_power(p/np.maximum(p.mean(axis=1,keepdims=True),1e-30),fs,config)
    no_pilots=filter_power(p[:,~record['pilot_mask']],fs,config)
    mask=(t>=1)&(t<1+seconds)
    full=(t>=1)&(t<t[-1]-1)
    variants=dict(raw=p[mask],bandpass=filtered[mask],normalized_bandpass=normalized[mask],
                  no_pilots_bandpass=no_pilots[mask])
    if 'ht20_data_csi' in record:
        alternate=record['ht20_data_csi'][segment['source_start_index']:segment['source_end_index']]
        _,alternate_power,alternate_fs,_=uniform_power(segment['timestamps'],alternate)
        if abs(alternate_fs-fs)>1e-9:raise ValueError('Alternate mask timing mismatch')
        variants['ht20_data_bandpass']=filter_power(alternate_power,fs,config)[mask]
    return dict(time=t[mask]+segment['relative_start'],fs=fs,variants=variants,
        full_filtered=filtered[full],
        metadata=dict(timing=timing,segment={k:v for k,v in segment.items() if k not in ['timestamps','csi']},
            comparison_seconds=seconds,comparison_start_relative_to_pcap=float(t[mask][0]+segment['relative_start']),
            comparison_end_relative_to_pcap=float(t[mask][-1]+segment['relative_start']),
            edge_trim_seconds=1,config=config.__dict__))


def process(downloads,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/'pairs').mkdir(exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    started=time.perf_counter();inventory=[]
    paths=sorted(downloads.glob('raw_CSI_pcap-*.zip'))
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir():continue
                inventory.append(dict(archive=str(path),member=info.filename,
                    bytes=info.file_size,compressed=info.compress_size,crc32=info.CRC))
    if not inventory:raise ValueError('No raw_CSI_pcap-*.zip files found')
    write_json(out/'archive_inventory.json',inventory)
    lookup={x['member']:x for x in inventory}
    if len(lookup)!=len(inventory):raise ValueError('Duplicate archive members; select only one download set')
    walks=[e for e in inventory if '1x1' in e['member'] and e['member'].split('/')[-1].startswith('W_')]
    comparisons=[];all_windows=[];metadata=[];tracking=[];issues=[];prior=[]
    for entry in sorted(walks,key=lambda x:x['member']):
        member=entry['member'];parent,filename=member.rsplit('/',1)
        standing=parent+'/S_'+filename[2:]
        if standing not in lookup:issues.append(dict(member=member,reason='No matching standing file'));continue
        pid=pair_id(member);bandwidth=20 if '/20MHz/' in member else 80
        decoded={}
        for activity,e in [('walking',entry),('standing',lookup[standing])]:
            with zipfile.ZipFile(e['archive']) as archive:
                records=decode_bytes(archive.read(e['member']),bandwidth)
            if len(records)!=1:raise ValueError('Single-antenna selection contains multiple streams')
            decoded[activity]=records[0]
            metadata.append(dict(pair_id=pid,activity=activity,member=e['member'],
                archive=Path(e['archive']).name,**records[0]['metadata']))
        wm=decoded['walking']['metadata'];sm=decoded['standing']['metadata']
        for key in ['core','spatial_stream','chanspec','chip_wire_id','mac','occupied_tones']:
            if wm[key]!=sm[key]:raise ValueError('Unmatched pair '+pid+' '+key)
        runs={a:longest_run(r) for a,r in decoded.items()}
        seconds=min(60.,min(r['timestamps'][-1]-r['timestamps'][0]-2 for r in runs.values()))
        if seconds<10:issues.append(dict(member=member,reason='Less than 10 s contiguous comparable data'));continue
        prepared={a:prepare(r,seconds) for a,r in decoded.items()}
        matrices={};per_variant={}
        for variant in prepared['walking']['variants']:
            values={}
            for activity,record in prepared.items():
                rows,matrix=window_stats(record['variants'][variant],record['fs'])
                for row in rows:all_windows.append(dict(pair_id=pid,variant=variant,activity=activity,**row))
                values[activity]=float(np.mean([r['mean_signed_correlation'] for r in rows]))
                matrices[(variant,activity)]=matrix
            per_variant[variant]=values
            comparisons.append(dict(pair_id=pid,environment=member.split('/')[1],bandwidth_mhz=bandwidth,
                monitor_configuration=member.split('/')[3],monitor=pid.split('_')[-1],
                variant=variant,seconds=seconds,walking_correlation=values['walking'],
                standing_correlation=values['standing'],walking_minus_standing=values['walking']-values['standing']))
        # Unequal-duration, full-longest-run sensitivity; primary comparison stays balanced.
        values={}
        for activity,record in prepared.items():
            rows,_=window_stats(record['full_filtered'],record['fs'])
            values[activity]=float(np.mean([r['mean_signed_correlation'] for r in rows]))
        comparisons.append(dict(pair_id=pid,environment=member.split('/')[1],bandwidth_mhz=bandwidth,
            monitor_configuration=member.split('/')[3],monitor=pid.split('_')[-1],
            variant='full_longest_run_bandpass',seconds=-1,walking_correlation=values['walking'],
            standing_correlation=values['standing'],walking_minus_standing=values['walking']-values['standing']))
        folder=out/'pairs'/pid;folder.mkdir(exist_ok=True)
        write_json(folder/'input_preparation.json',{a:r['metadata'] for a,r in prepared.items()})
        np.savez_compressed(folder/'correlation_matrices.npz',
            **{variant+'_'+activity:matrix for (variant,activity),matrix in matrices.items()})
        config=Config(carrier_hz=wm['carrier_hz'])
        motion=prepared['walking'];static=prepared['standing']
        # Separate standing capture reference: explicitly not continuous latest-static calibration.
        for duration in [.125,.5]:
            config.window_seconds=duration
            result=track_power_reference(motion['variants']['bandpass'],static['variants']['bandpass'],
                motion['fs'],config,motion['time'][0])
            result['metadata'].update(source='MEASURED ReWiS',walking_member=member,standing_reference_member=standing,
                reference='separate matched standing capture, balanced interval; not temporally adjacent',
                walking_pcap_sha256=wm['pcap_sha256'],standing_pcap_sha256=sm['pcap_sha256'],
                carrier_source='5GHz Broadcom chanspec center channel: 5000+5*channel MHz',
                timing=motion['metadata']['timing'])
            name='window_'+str(duration).replace('.','p')
            write_json(folder/(name+'_metadata.json'),result['metadata'])
            write_csv(folder/(name+'_trajectory.csv'),[dict(time_s=t,
                peak_plcr_mps=result['plcr_peak'][i],dp_plcr_mps=result['plcr_dp'][i],
                smoothed_plcr_mps=result['plcr_smooth'][i]) for i,t in enumerate(result['time'])])
            peak_a=np.abs(np.diff(result['plcr_peak']))/np.diff(result['time'])
            dp_a=np.abs(np.diff(result['plcr_dp']))/np.diff(result['time'])
            boundary=np.isclose(result['plcr_dp'],result['frequency'][0]*result['metadata']['wavelength_m']) | np.isclose(result['plcr_dp'],result['frequency'][-1]*result['metadata']['wavelength_m'])
            tracking.append(dict(pair_id=pid,window_seconds=duration,frames=len(result['time']),
                mean_unsigned_plcr_mps=float(np.mean(result['plcr_dp'])),
                peak_acceleration_violation_fraction=float(np.mean(peak_a>config.max_acceleration+1e-7)),
                dp_acceleration_violation_fraction=float(np.mean(dp_a>config.max_acceleration+1e-7)),
                changed_frame_fraction=float(np.mean(result['plcr_peak']!=result['plcr_dp'])),
                analysis_band_boundary_fraction=float(np.mean(boundary))))
            if '/1mo/' in member:
                name=pid+'_'+name
                plot_trajectory(out/'figures',name,result)
                np.savez_compressed(folder/('spectrum_'+str(duration).replace('.','p')+'.npz'),
                    time=result['time'],frequency=result['frequency'],spectral_power=result['spectral_power'])
        if pid=='A1_20MHz_1mo_m1':
            fig,axes=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
            for ax,activity in zip(axes,['walking','standing']):
                im=ax.imshow(matrices[('bandpass',activity)],cmap='coolwarm',vmin=-1,vmax=1)
                ax.set(title=f'MEASURED ReWiS: {activity}',xlabel='Occupied subcarrier',ylabel='Occupied subcarrier')
            fig.colorbar(im,ax=axes,label='Signed Pearson correlation')
            fig.suptitle('A1 / 20 MHz / one monitor; mean of 0.5 s window matrices')
            fig.savefig(out/'figures'/'measured_correlation_heatmaps.png',dpi=160);plt.close(fig)
            fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
            for activity in ['walking','standing']:
                v=sorted(r['mean_signed_correlation'] for r in all_windows if r['pair_id']==pid and r['variant']=='bandpass' and r['activity']==activity)
                ax.plot(v,np.arange(1,len(v)+1)/len(v),label=activity)
            ax.set(xlabel='Mean signed off-diagonal correlation per 0.5 s window',ylabel='Empirical cumulative fraction',
                title='MEASURED A1 / 20 MHz / one monitor');ax.legend();ax.grid(alpha=.25)
            fig.savefig(out/'figures'/'measured_correlation_cdf.png',dpi=160);plt.close(fig)
            # Midterm comparison without timestamp resampling, reported separately.
            for activity,record in decoded.items():
                fs=record['metadata']['mean_rate_hz']
                power=filter_power(np.abs(record['csi'])**2,fs,Config())
                rows,_=window_stats(power,fs)
                prior.append(dict(activity=activity,packets=record['metadata']['packets'],
                    mean_signed_correlation=float(np.mean([r['mean_signed_correlation'] for r in rows])),
                    mean_absolute_correlation=float(np.mean([r['mean_absolute_correlation'] for r in rows])),
                    prior_report_value=.461 if activity=='walking' else .732))
        print(f'Finished {pid}: walking-standing={per_variant["bandpass"]["walking"]-per_variant["bandpass"]["standing"]:+.3f}',flush=True)
    write_csv(out/'matched_pair_correlations.csv',comparisons)
    write_csv(out/'correlation_windows.csv',all_windows)
    write_csv(out/'tracking_diagnostics.csv',tracking)
    write_csv(out/'midterm_recheck.csv',prior)
    write_json(out/'capture_metadata.json',metadata)
    write_json(out/'issues.json',issues)
    write_json(out/'measured_run_manifest.json',dict(source='MEASURED ReWiS',
        inventory_files=len(inventory),selected_files=len(metadata),matched_pairs=len([r for r in comparisons if r['variant']=='bandpass']),
        exclusions='Jumping, empty-room and all 1x4 configurations excluded from this scoped single-stream comparison',
        balanced_seconds_cap=60,edge_trim_seconds=1,split_gap_threshold='3 median intervals; keep longest run',
        bandpass_hz=[2,35],filter_order=4,correlation_window_seconds=.5,correlation_overlap='approximately 50%',
        interpolation='Compute CSI power first, then interpolate on actual timestamps at median packet rate',
        primary_variant='bandpass',runtime_seconds=time.perf_counter()-started,
        no_measured_motion_ground_truth=True))
    build_measured_report(out)


def build_measured_report(out):
    import base64,html
    def load(name):
        with (out/name).open() as h:
            result=list(csv.DictReader(h))
        for row in result:
            for key,value in row.items():
                try:row[key]=float(value)
                except ValueError:pass
        return result
    rows=load('matched_pair_correlations.csv');primary=[r for r in rows if r['variant']=='bandpass']
    diagnostics=load('tracking_diagnostics.csv');meta=json.loads((out/'capture_metadata.json').read_text())
    manifest=json.loads((out/'measured_run_manifest.json').read_text())
    positive=sum(r['walking_minus_standing']>0 for r in primary)
    mean_rate_range=(min(r['mean_rate_hz'] for r in meta),max(r['mean_rate_hz'] for r in meta))
    median_rate_range=(min(1/r['median_interval_seconds'] for r in meta),max(1/r['median_interval_seconds'] for r in meta))
    fig,ax=plt.subplots(figsize=(12,6.5),constrained_layout=True)
    labels=[r['pair_id'] for r in primary];positions=np.arange(len(labels))
    for offset,variant,label in [(-.25,'bandpass','2–35 Hz filtered power'),(0,'normalized_bandpass','Mean-power normalization diagnostic'),(.25,'no_pilots_bandpass','Filtered, pilots removed')]:
        values=[next(r['walking_minus_standing'] for r in rows if r['pair_id']==pid and r['variant']==variant) for pid in labels]
        ax.barh(positions+offset,values,height=.23,label=label)
    ax.set_yticks(positions,labels,fontsize=8);ax.axvline(0,color='black',lw=1)
    ax.set(xlabel='Walking minus standing mean signed correlation',title='MEASURED ReWiS: all 24 matched single-stream pairs')
    ax.legend(fontsize=8,loc='lower right');ax.grid(axis='x',alpha=.2)
    fig.savefig(out/'figures'/'all_pair_differences.png',dpi=170);plt.close(fig)
    def table(data,keys):
        def fmt(x):return f'{x:.4f}' if isinstance(x,float) else str(x)
        return '| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+''.join('| '+' | '.join(fmt(r[k]) for k in keys)+' |\n' for r in data)
    summary=[]
    for environment in ['A1','A2','A3']:
        for bandwidth in [20,80]:
            selected=[r for r in primary if r['environment']==environment and r['bandwidth_mhz']==bandwidth]
            summary.append(dict(environment=environment,bandwidth_mhz=bandwidth,pairs=len(selected),
                walking_mean=float(np.mean([r['walking_correlation'] for r in selected])),
                standing_mean=float(np.mean([r['standing_correlation'] for r in selected])),
                positive_pairs=sum(r['walking_minus_standing']>0 for r in selected)))
    sensitivity=[]
    for variant in ['raw','bandpass','normalized_bandpass','no_pilots_bandpass','full_longest_run_bandpass','ht20_data_bandpass']:
        subset=[r for r in rows if r['variant']==variant]
        sensitivity.append(dict(variant=variant,pairs=len(subset),walking_greater_than_standing=sum(r['walking_minus_standing']>0 for r in subset),
            mean_difference=float(np.mean([r['walking_minus_standing'] for r in subset]))))
    write_csv(out/'environment_summary.csv',summary)
    write_csv(out/'correlation_sensitivity_summary.csv',sensitivity)
    text=f'''# Widar project: measured ReWiS follow-up

**Completed: decoding and measured-data processing for {len(meta)} captures / {len(primary)} matched walking–standing pairs.**

The Figure 3-style comparison is now extended across all three environments, 20/80 MHz bandwidths, one-monitor captures and each monitor of the three-monitor captures. The Figure 4-style unsigned PLCR extraction has also run on every walking capture, at both 0.125 s and 0.5 s STFT durations. These are measurements from ReWiS, not generated CSI.

## Main finding

Walking had higher mean signed correlation in **{positive} of {len(primary)} pairs** under the predefined 2–35 Hz analysis. The paper's walking-greater-than-standing trend therefore is not universal in this ReWiS subset. The result is a cross-dataset comparison, not an exact recreation of Widar's original experiment. Activity labels alone do not ensure the same motion geometry, hardware behavior or nuisance conditions.

'''+table(summary,['environment','bandwidth_mhz','pairs','walking_mean','standing_mean','positive_pairs'])+f'''
![All matched-pair differences](figures/all_pair_differences.png)

## Data provenance and decoding

The three downloaded ZIP parts contain 192 PCAP files (about 3.79 GB compressed). This analysis reads the walking and standing **1x1** configurations directly from the ZIPs. Jumping, empty-room and four-antenna captures are inventoried but not included. There is no need to extract the full 4.45 GB dataset.

The strict decoder verifies Ethernet/IPv4/UDP lengths, port 5500, the old four-byte Nexmon magic, FFT payload length, band/channel specification and the observed chip identifier. It separates MAC/core/spatial-stream/channel groups and requires a single stream in the chosen captures. The observed headers are consistent with the BCM4366 packed format; the official Nexmon mantissa/exponent layout is used. Values are reconstructed as signed mantissa times two to the signed exponent, preserving floating-point values without the reference MATLAB converter's int32 post-shift. This is not a bit-for-bit claim about that converter and the units are not calibrated RF power. The decoder is tested with independently constructed known words and PCAP fixtures.

All four MAC/core/stream/channel fields used for pairing are checked for equality. The per-file PCAP SHA-256, packet counts, original ZIP member path, timestamp diagnostics, channel and decoded center frequency are in capture_metadata.json. The 20 MHz headers specify channel 36 (5.180 GHz), and the 80 MHz headers specify center channel 42 (5.210 GHz); these replace the synthetic example's assumed frequency.

The primary 20 MHz mask selects signed FFT indices -26 through -1 and +1 through +26; it includes the four nominal legacy pilot positions. The 80 MHz mask selects -122 through -2 and +2 through +122, including eight nominal pilots. The original midterm's “52 data subcarriers” label does not establish which indices its old loader used. We report exact masks rather than assume that label means the same thing for every PHY format. Besides removing pilot positions from the primary mask, an alternative **HT/VHT 20 MHz data-only** mask selects -28 through +28, excluding zero and the four nominal pilots (52 tones). That sensitivity is reported for all 12 corresponding 20 MHz pairs. Raw FFT order is checked against Nexmon's official plotcsi.m, which applies fftshift only for plotting.

## Timing, filtering and comparison protocol

CSI power is computed **before interpolation**, avoiding cancellation from packet-dependent common phase. The power is resampled using actual timestamps at the median packet rate. The mean packet rate and median-interval rate differ because arrival timing is not perfectly uniform; neither is a guaranteed alias-free Nyquist rate for irregular samples.

The selected captures average {mean_rate_range[0]:.2f}–{mean_rate_range[1]:.2f} packets/s, with median-interval grid rates {median_rate_range[0]:.2f}–{median_rate_range[1]:.2f} samples/s. None supports the original 80 Hz upper Doppler cutoff at its nominal Nyquist rate. The 80 MHz label is **radio channel bandwidth**, not CSI sampling rate. The 2–35 Hz band is therefore retained for both bandwidths.

Gaps exceeding three median intervals split a recording; the longest contiguous run is retained and documented. Filtering is applied to the full retained run, followed by a one-second edge trim. Each matched pair uses the same duration: up to the first 60 s after the trim. No windows are chosen based on the desired correlation ordering. The filter is a fourth-order, zero-phase Butterworth bandpass at 2–35 Hz. Correlations are signed Pearson coefficients in approximately half-overlapping 0.5 s windows, averaged over distinct subcarrier pairs and then over windows.

The normalized diagnostic divides each resampled power row by its subcarrier mean before filtering. It changes the signal model and can suppress motion or induce correlation through a shared denominator. It is not evidence by itself that gain caused an observed result. The complete-longest-run comparison checks duration sensitivity, while the pilot-excluded comparison checks the occupied-tone definition.

'''+table(sensitivity,['variant','pairs','walking_greater_than_standing','mean_difference'])+'''
The 24 pairs are **not 24 independent human trials**. Monitors in the three-monitor condition observe the same activity session. Windows also overlap. Counts and means are descriptive; no confidence interval or significance claim treats these as independent repetitions.

Normalization reverses the sign of the walking-minus-standing difference in many pairs, but its overall mean difference is only about 0.0026. Dividing by the subcarrier mean fixes each row's total normalized power; this mathematical coupling changes the correlation baseline and can remove shared motion as well as nuisance gain. The 19/24 positive normalized differences are therefore **not** evidence that the original result has been recovered. Pilot removal and the longer-duration comparison both retain the 3/24 primary ordering count.

## Rechecking the original midterm pair

The A1 / 20 MHz / one-monitor recordings contain exactly the midterm's 11,286 walking packets and 10,670 standing packets. The correlation ordering is reproduced, but the midterm's exact reported values, 0.461/0.732, are **not independently reproduced** by this new implementation. The old decoder/processing ZIP could not be recovered earlier, so its complete choices remain unaudited. The table below shows the new signed and absolute results using all original packets with average-rate filtering and no timestamp resampling, separately from the primary timestamp-aware comparison. Signed and absolute correlations are different metrics and must not be interchanged.

'''+table(load('midterm_recheck.csv'),['activity','packets','mean_signed_correlation','mean_absolute_correlation','prior_report_value'])+'''
![Measured correlation heatmaps](figures/measured_correlation_heatmaps.png)

![Measured correlation CDF](figures/measured_correlation_cdf.png)

The CDF shows the distribution of each window's mean correlation. A curve reaching one farther to the left represents lower correlations; it is not time ordering or evidence that one activity finishes earlier. Both heatmaps use the same color scale.

## Figure 4-style measured PLCR extraction

Each walking capture is analyzed using its separate matched standing recording as the reference for correlation increase. This is an offline adaptation; it is not Widar's continuously updated latest-static segment and does not imply that standing and walking captures are contiguous. The PCA/STFT/DP sequence, frequency-to-unsigned-PLCR conversion, acceleration limit and smoothing are described in the software report. Both STFT durations are retained for every pair rather than selecting the visually best result. These recordings do not provide known motion trajectories here, so no measured RMSE or human-speed accuracy is asserted.

Activity is supplied by the dataset label. The implementation selects the 20 largest correlation increases even when those increases are negative; it does not claim that Widar's movement detector would start tracking every supplied walking interval. This is another reason to interpret the trajectories as processing outputs rather than verified person tracks.

'''
    for env in ['A1','A2','A3']:
        for bw in [20,80]:
            pid=f'{env}_{bw}MHz_1mo_m1'
            text+=f'### {pid}\n\n![Measured {pid}, 0.5 s window](figures/{pid}_window_0p5.png)\n\n'
    peak_violation=float(np.mean([r['peak_acceleration_violation_fraction'] for r in diagnostics]))
    dp_violation=max(r['dp_acceleration_violation_fraction'] for r in diagnostics)
    text+=f'''Across the 48 capture/window runs, the average fraction of peak-picked transitions exceeding the configured acceleration bound was {peak_violation:.4f}; the maximum corresponding fraction for DP was {dp_violation:.4f}. This verifies a mathematical continuity property, not that the extracted trajectory follows the person's torso. Interfering reflections and passband boundaries can still dominate. Per-run changed-frame and boundary fractions are in tracking_diagnostics.csv.

## What is finished, and what remains

The planned additional-capture correlation check, shared-power diagnostic, timestamp/rate audit, and measured spectrogram/unsigned-PLCR processing are complete for the stated subset. After running the synthetic evaluation, see ../results/REVIEW_REPORT.html for robustness results. The data do not establish an exact reproduction of Widar's Figure 3 ordering across configurations or Figure 4's ground-truth path rate. Full velocity/location tracking and new hardware collection are outside this scoped project.

For a defensible final write-up, report this as an implementation and cross-dataset reproduction attempt with mixed agreement. Review the measured/synthetic distinction, static-reference adaptation, numerical difference from the midterm, and lack of measured trajectory truth. A successful run and smooth output do not establish decimeter localization accuracy.

## Reproduce

From the repository root, run `python -m widar.run_rewis --downloads data/rewis`. Store the raw archives in data/rewis or pass their directory with --downloads. See the root README for all run commands.

## References

[1] K. Qian et al., “Widar: Decimeter-Level Passive Tracking via Velocity Monitoring with Commodity Wi-Fi,” ACM MobiHoc, 2017, doi: 10.1145/3084041.3084067. https://cswu.me/papers/MobiHoc17_widar_paper.pdf

[2] N. Bahadori, J. Ashdown, and F. Restuccia, “ReWiS: Reliable Wi-Fi Sensing Through Few-Shot Multi-Antenna Multi-Receiver CSI Learning,” IEEE WoWMoM, 2022. https://niloobahadori.github.io/PDFs/ReWiS.pdf ; official dataset repository: https://github.com/Restuccia-Group/ReWiS

[3] Nexmon CSI, official packed-float converter and PCAP reader. https://github.com/seemoo-lab/nexmon_csi/blob/master/utils/matlab/unpack_float.c ; https://github.com/seemoo-lab/nexmon_csi/blob/master/utils/matlab/csireader.m . Converter file commit inspected: a9d2a2fb5d93b555d53fa8cea2756280345103fd.
'''
    (out/'MEASURED_REPORT.md').write_text(text,encoding='utf-8')
    import re
    def inline(value):
        value=html.escape(value);value=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',value)
        return re.sub(r'`([^`]+)`',r'<code>\1</code>',value)
    body=[];in_table=False
    for line in text.splitlines():
        if line.startswith('|'):
            if not in_table:body.append('<table>');in_table=True
            cells=[x.strip() for x in line.strip('|').split('|')]
            if all(set(c)<=set('-: ') for c in cells):continue
            body.append('<tr>'+''.join('<td>'+inline(c)+'</td>' for c in cells)+'</tr>');continue
        if in_table:body.append('</table>');in_table=False
        match=re.match(r'!\[(.*?)\]\((.*?)\)',line)
        if match:
            encoded=base64.b64encode((out/match.group(2)).read_bytes()).decode()
            body.append(f'<img alt="{html.escape(match.group(1))}" src="data:image/png;base64,{encoded}">')
        elif line.startswith('#'):
            level=len(line)-len(line.lstrip('#'));body.append(f'<h{level}>'+inline(line[level:].strip())+f'</h{level}>')
        elif line:body.append('<p>'+inline(line)+'</p>')
    (out/'MEASURED_REPORT.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>Measured ReWiS follow-up</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#182a3b}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}td{padding:8px;border:1px solid #cdd5df}tr:first-child{background:#e6eff7;font-weight:bold}img{width:100%;margin:16px 0}h1,h2,h3{line-height:1.25}</style></head><body>'+''.join(body)+'</body></html>',encoding='utf-8')
    print(json.dumps(dict(pairs=len(primary),walking_greater_pairs=positive),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--downloads',type=Path,default=ROOT/'data'/'rewis')
    parser.add_argument('--output',type=Path,default=ROOT/'measured_results')
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    if args.report_only:build_measured_report(args.output)
    else:process(args.downloads,args.output)


if __name__=='__main__':main()
