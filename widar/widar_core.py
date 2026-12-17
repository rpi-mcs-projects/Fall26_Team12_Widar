"""Inspectable, offline Widar-inspired unsigned PLCR analysis.

This is an independent implementation of the scoped project, not authors' code.
Input: timestamped COMPLEX CSI, samples x subcarriers, decoded externally.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy import signal

C = 299792458.0


@dataclass
class Config:
    carrier_hz: float = 5.2e9
    low_hz: float = 2.0
    high_hz: float = 35.0
    filter_order: int = 4
    selection_seconds: float = 0.5
    selected_subcarriers: int = 20
    window_seconds: float = 0.5
    grid_hz: float = 1.0
    max_acceleration: float = 6.4
    smoothing_seconds: float = 0.1

    def validate(self, fs):
        if not np.isfinite([fs, self.carrier_hz, self.low_hz, self.high_hz,
            self.selection_seconds,self.window_seconds,self.grid_hz,
            self.max_acceleration,self.smoothing_seconds]).all():
            raise ValueError('Configuration values must be finite')
        if not 0 < self.low_hz < self.high_hz < fs / 2:
            raise ValueError('Require 0 < low_hz < high_hz < sample_rate/2')
        if self.carrier_hz <= 0 or self.max_acceleration <= 0 or self.grid_hz <= 0:
            raise ValueError('Carrier, acceleration and frequency grid must be positive')
        if self.window_seconds <= 0 or self.selection_seconds <= 0:
            raise ValueError('Window lengths must be positive')
        if self.selected_subcarriers < 2 or self.smoothing_seconds < 0:
            raise ValueError('Select at least two subcarriers; smoothing must be nonnegative')


def uniform_csi(timestamps, csi, power=False):
    """Validate, then interpolate real/imag CSI to median-rate grid.

    Reject repeated/out-of-order timestamps and gaps >3 median intervals.
    Interpolation cannot undo aliasing or packet loss; timing diagnostics persist.
    """
    t = np.asarray(timestamps, dtype=float)
    h = np.asarray(csi)
    if t.ndim != 1 or h.ndim != 2 or h.shape[0] != len(t) or len(t) < 32:
        raise ValueError('Need >=32 timestamps and CSI shaped [samples, subcarriers]')
    if h.shape[1] < 2 or not np.iscomplexobj(h):
        raise ValueError('CSI must be complex with at least two subcarriers')
    if not np.isfinite(t).all() or not np.isfinite(h).all():
        raise ValueError('Input contains NaN or infinity')
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError('Timestamps must be strictly increasing; resolve duplicates explicitly')
    median = float(np.median(dt))
    if np.max(dt) > 3 * median * (1 + 1e-9):
        raise ValueError('Gap exceeds 3 median packet intervals; split the capture first')
    t = t - t[0]
    fs = 1 / median
    grid = np.arange(int(np.floor(t[-1] * fs + 1e-8)) + 1) / fs
    if power:
        values=np.abs(h)**2
        out=np.column_stack([np.interp(grid,t,values[:,k]) for k in range(h.shape[1])])
    else:
        out = np.column_stack([np.interp(grid, t, h[:, k].real) +
                               1j * np.interp(grid, t, h[:, k].imag) for k in range(h.shape[1])])
    return grid, out, fs, dict(input_samples=len(t), uniform_samples=len(grid),
        subcarriers=h.shape[1], median_rate_hz=fs,
        average_rate_hz=(len(t)-1)/t[-1], nominal_nyquist_hz=fs/2,
        interval_cv=float(np.std(dt)/median), max_gap_seconds=float(np.max(dt)),
        resampling=('CSI power before linear interpolation' if power else
            'linear real/imaginary interpolation')+' at median packet interval')


def uniform_power(timestamps,csi):
    """Compute |H|² BEFORE interpolation: avoid packet-phase-induced cancellation."""
    return uniform_csi(timestamps,csi,power=True)


def filter_power(power, fs, config):
    config.validate(fs)
    sos = signal.butter(config.filter_order, [config.low_hz, config.high_hz],
                        btype='bandpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, power, axis=0)


def correlation(x):
    x = np.asarray(x, float)
    centered = x - x.mean(axis=0)
    norm = np.linalg.norm(centered, axis=0)
    valid = norm > np.finfo(float).eps * max(1., float(np.max(np.abs(x)))) * len(x)
    result = np.full((x.shape[1], x.shape[1]), np.nan)
    if np.any(valid):
        z = centered[:, valid] / norm[valid]
        result[np.ix_(valid, valid)] = np.clip(z.T @ z, -1, 1)
    return result


def correlation_score(x):
    r = correlation(x)
    mask = ~np.eye(len(r), dtype=bool)
    count = np.sum(np.isfinite(r) & mask, axis=1)
    return np.divide(np.nansum(np.where(mask, r, np.nan), axis=1), count,
                     out=np.full(len(r), -np.inf), where=count > 0)


def window_correlations(power, fs, seconds=0.5, overlap=0.5):
    size = max(4, int(round(seconds*fs)))
    hop = max(1, int(round(size*(1-overlap))))
    times, means, matrices = [], [], []
    for start in range(0, len(power)-size+1, hop):
        r = correlation(power[start:start+size])
        values = r[np.triu_indices(len(r), 1)]
        valid = values[np.isfinite(values)]
        times.append((start+(size-1)/2)/fs)
        means.append(float(np.mean(valid)) if len(valid) else np.nan)
        matrices.append(r)
    if not matrices:
        raise ValueError('Capture too short for correlation window')
    return np.array(times), np.array(means), np.array(matrices)


def selected_pca(power, static_power, fs, config):
    """Local correlation increase against a supplied STATIC reference, overlap-add PCA1.

    Ranking uses mean signed off-diagonal correlation per subcarrier (an explicit
    implementation choice). The PCA sign is aligned using overlapping samples.
    All processing is offline; overlapping segments and filtfilt use future data.
    """
    baseline = correlation_score(static_power)
    size = max(8, round(config.selection_seconds*fs))
    if len(power) < size:
        raise ValueError('Motion interval shorter than selection window')
    hop = max(1, size//2)
    starts = list(range(0, len(power)-size+1, hop))
    if starts[-1] != len(power)-size:
        starts.append(len(power)-size)
    output = np.zeros(len(power)); weights = np.zeros(len(power))
    taper = np.maximum(np.hanning(size), .01)
    selections, variances, increases = [], [], []
    for start in starts:
        segment = power[start:start+size]
        current = correlation_score(segment)
        valid = np.isfinite(current) & np.isfinite(baseline)
        delta = np.full_like(current, -np.inf)
        delta[valid] = current[valid]-baseline[valid]
        k = min(config.selected_subcarriers, int(valid.sum()))
        if k < 2:
            raise ValueError('Fewer than two variable subcarriers for PCA')
        selected = np.argsort(delta, kind='stable')[-k:]
        x = segment[:, selected]-segment[:, selected].mean(axis=0)
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        component = u[:, 0]*s[0]
        occupied = weights[start:start+size] > 0
        if occupied.any():
            previous = output[start:start+size][occupied]/weights[start:start+size][occupied]
            if np.dot(previous, component[occupied]) < 0:
                component *= -1
        output[start:start+size] += component*taper
        weights[start:start+size] += taper
        selections.append(selected.tolist())
        variances.append(float(s[0]**2/np.sum(s**2)))
        increases.append(float(np.mean(delta[selected])))
    return output/weights, dict(segment_starts=starts, selected_indices=selections,
        pca1_explained_variance=variances, mean_selected_correlation_increase=increases,
        baseline='user-declared static interval; no automatic activity classifier')


def spectrogram(component, fs, config):
    nwin = max(8, round(config.window_seconds*fs))
    if nwin > len(component):
        raise ValueError('STFT window exceeds motion interval')
    nfft = max(nwin, int(round(fs/config.grid_hz)))
    df = fs/nfft
    wavelength = C/config.carrier_hz
    # Choose a hop allowing at least a one-bin transition without violating a_max.
    hop = max(1, int(np.ceil(fs*wavelength*df/config.max_acceleration)))
    if hop > nwin:
        raise ValueError('STFT window too short for requested acceleration/grid')
    f, t, z = signal.stft(component, fs=fs,
        window=signal.windows.gaussian(nwin, std=nwin/6), nperseg=nwin,
        noverlap=nwin-hop, nfft=nfft, detrend=False, boundary=None, padded=False)
    keep = (f >= config.low_hz) & (f <= config.high_hz)
    if keep.sum() < 2:
        raise ValueError('Too few frequency bins in analysis band')
    return f[keep], t, np.abs(z[keep])**2, dict(window_samples=nwin,
        window_seconds_actual=nwin/fs, nfft=nfft, bin_spacing_hz=df,
        hop_samples=hop, frame_interval_seconds=hop/fs,
        note='Zero padding refines bin spacing, not physical frequency resolution')


def constrained_track(power, frequencies, times, wavelength, acceleration):
    """Global max SUM of linear spectral power, under physical |delta r|/dt bound."""
    w = np.asarray(power, float)
    f = np.asarray(frequencies, float); t = np.asarray(times, float)
    if w.shape != (len(f), len(t)) or not len(f) or not len(t):
        raise ValueError('Spectrum must have shape [frequency, time]')
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('Spectral power must be finite and nonnegative')
    if np.any(np.diff(f) <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError('Frequency and time axes must be increasing')
    if wavelength <= 0 or acceleration <= 0:
        raise ValueError('Wavelength and acceleration must be positive')
    score = w[:, 0].copy()
    parents = np.zeros(w.shape, dtype=np.int32)
    distance = wavelength*np.abs(f[:, None]-f[None, :])
    for j in range(1, len(t)):
        allowed = distance <= acceleration*(t[j]-t[j-1])+1e-10
        candidates = np.where(allowed, score[None, :], -np.inf)
        parents[:, j] = np.argmax(candidates, axis=1)
        score = candidates[np.arange(len(f)), parents[:, j]]+w[:, j]
    path = np.empty(len(t), dtype=int); path[-1] = np.argmax(score)
    for j in range(len(t)-1, 0, -1):
        path[j-1] = parents[path[j], j]
    return path


def analyze(timestamps, csi, static_interval, motion_interval, config=None):
    config = config or Config()
    t, power, fs, timing = uniform_power(timestamps, csi)
    config.validate(fs)
    if not 0 <= static_interval[0] < static_interval[1] <= t[-1]:
        raise ValueError('Static interval is outside capture')
    if not 0 <= motion_interval[0] < motion_interval[1] <= t[-1]:
        raise ValueError('Motion interval is outside capture')
    if max(static_interval[0],motion_interval[0]) < min(static_interval[1],motion_interval[1]):
        raise ValueError('Static and motion intervals must not overlap')
    filtered = filter_power(power, fs, config)
    baseline = (t >= static_interval[0]) & (t < static_interval[1])
    moving = (t >= motion_interval[0]) & (t < motion_interval[1])
    if baseline.sum() < max(8, round(.5*fs)):
        raise ValueError('Need at least 0.5 s of static reference')
    result=track_power_reference(filtered[moving],filtered[baseline],fs,config,t[moving][0])
    result['metadata'].update(timing=timing,static_interval=list(static_interval),
        motion_interval=list(motion_interval))
    return result


def track_power_reference(motion_power,static_power,fs,config,time_origin=0.):
    """Track already-filtered power using a separate, explicitly supplied reference.

    The caller must ensure matching channels/tones and supply the reference
    provenance. This allows ReWiS's separate standing/walking recordings without
    fabricating temporal continuity between those recordings.
    """
    config.validate(fs)
    if motion_power.shape[1]!=static_power.shape[1]:
        raise ValueError('Reference and motion subcarrier dimensions must match')
    component, selection = selected_pca(motion_power, static_power, fs, config)
    f, frame_t, w, stft_meta = spectrogram(component, fs, config)
    frame_t += time_origin
    wavelength = C/config.carrier_hz
    path = constrained_track(w, f, frame_t, wavelength, config.max_acceleration)
    peak = np.argmax(w, axis=0)
    plcr = wavelength*f[path]
    length = max(1, round(config.smoothing_seconds/(frame_t[1]-frame_t[0]))) if len(frame_t)>1 else 1
    if length % 2 == 0: length += 1
    smooth = np.convolve(np.pad(plcr,(length//2,length//2),mode='edge'), np.ones(length)/length, mode='valid')
    return dict(time=frame_t, frequency=f, spectral_power=w, plcr_dp=plcr,
        plcr_peak=wavelength*f[peak], plcr_smooth=smooth, pca=component,
        metadata=dict(config=asdict(config), selection=selection,
            stft=stft_meta, wavelength_m=wavelength, unsigned=True))
