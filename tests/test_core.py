import itertools
import unittest
import numpy as np
from widar.widar_core import Config, C, analyze, constrained_track, correlation, uniform_csi
from widar.run_project import synthetic_csi, run_sample, evaluate


class CoreTests(unittest.TestCase):
    def test_dynamic_program_matches_exhaustive_global_optimum(self):
        rng = np.random.default_rng(2)
        power = rng.uniform(size=(4, 5))
        frequencies = np.arange(4.)
        times = np.arange(5.)
        got = constrained_track(power, frequencies, times, 1., 1.)
        possible = [p for p in itertools.product(range(4), repeat=5)
                    if np.all(np.abs(np.diff(p)) <= 1)]
        expected = max(sum(power[p[j],j] for j in range(5)) for p in possible)
        self.assertAlmostEqual(sum(power[got[j],j] for j in range(5)), expected)

    def test_physical_constraint_with_nonuniform_frames(self):
        rng = np.random.default_rng(9)
        f = np.arange(20.)
        t = np.cumsum(rng.uniform(.01,.1,100))
        path = constrained_track(rng.uniform(size=(20,100)), f, t, .06, 1.)
        self.assertTrue(np.all(.06*np.abs(np.diff(f[path])) <= np.diff(t)+1e-9))

    def test_timestamp_validation_and_rate(self):
        t=np.arange(200)/90.5
        h=np.ones((200,3),complex)
        _,_,fs,_=uniform_csi(t,h)
        self.assertAlmostEqual(fs,90.5)
        for bad in [np.r_[t[:50],t[49],t[51:]],np.r_[t[:50],t[50:]+1.]]:
            with self.assertRaises(ValueError):uniform_csi(bad,h)

    def test_complex_and_finite_input_required(self):
        t=np.arange(100)/100
        with self.assertRaises(ValueError):uniform_csi(t,np.ones((100,3)))
        h=np.ones((100,3),complex);h[5,1]=np.nan
        with self.assertRaises(ValueError):uniform_csi(t,h)

    def test_constant_channels_excluded_from_correlation(self):
        r=correlation(np.column_stack([np.arange(20),2*np.arange(20),np.ones(20)]))
        self.assertAlmostEqual(r[0,1],1.)
        self.assertTrue(np.isnan(r[2]).all())

    def test_invalid_passband_rejected(self):
        with self.assertRaises(ValueError):Config(high_hz=80).validate(90.5)

    def test_clean_tone_has_correct_units(self):
        fs=180.;t=np.arange(round(8*fs))/fs
        rng=np.random.default_rng(42)
        h=np.ones((len(t),30),complex)+.001*(rng.normal(size=(len(t),30))+1j*rng.normal(size=(len(t),30)))
        moving=t>=3
        h[moving]+=.2*np.exp(2j*np.pi*18*t[moving,None])*np.ones((1,30))
        result=analyze(t,h,[.5,2.5],[3.5,7.5],Config(window_seconds=1,high_hz=80))
        expected=C/5.2e9*18
        self.assertLess(np.max(np.abs(result['plcr_dp']-expected)),C/5.2e9*1.1)
        self.assertEqual(len(result['time']),len(result['plcr_smooth']))

    def test_seed_reproducibility(self):
        a=synthetic_csi(seed=20);b=synthetic_csi(seed=20)
        np.testing.assert_array_equal(a['csi'],b['csi'])

    def test_end_to_end_bound_and_truth_separation(self):
        sample=synthetic_csi(seed=3,snr_db=10)
        first=run_sample(sample,Config())
        sample['truth_plcr'][:]=100
        second=run_sample(sample,Config())
        np.testing.assert_array_equal(first['plcr_dp'],second['plcr_dp'])
        self.assertTrue(np.all(np.abs(np.diff(first['plcr_dp']))/np.diff(first['time'])<=6.4+1e-8))
        self.assertTrue(np.isfinite(first['spectral_power']).all())


if __name__=='__main__':unittest.main()
