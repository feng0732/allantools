"""
Regression tests for real-time frequency input at arbitrary sampling
intervals.

The real-time OADEV/OHDEV/TDEV classes must agree with the offline
``allantools`` statistics computed from the same frequency samples
(``data_type="freq"``) or from the corresponding phase obtained with
``frequency2phase()``, for any ``tau0`` (not only ``tau0 == 1``).

A constant frequency offset must not hide small but representable
frequency fluctuations: the streaming integration is reference-centered
(the statistics are invariant to a linear phase ramp) and scaled by
``tau0``.  Calls that feed phase with ``add_phase()`` keep their original
phase-in-seconds meaning and formulas.
"""
import numpy as np
import pytest

import allantools as at

RT_STATS = [
    ("oadev", at.realtime.oadev_realtime, at.oadev),
    ("ohdev", at.realtime.ohdev_realtime, at.ohdev),
    ("tdev", at.realtime.tdev_realtime, at.tdev),
]

TAU0_VALUES = [1.0, 0.5, 0.25, 2.0, 0.1]
AFS = [1, 2, 5, 10]
REL_TOL = 1e-10


def _relative_error(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.abs(b)))


@pytest.fixture(scope="module")
def frequency_stream():
    """Small white-FM fluctuations on top of a ppm-level constant offset."""
    rng = np.random.default_rng(20261210)
    n = 1200
    return 1e-6 + rng.normal(0.0, 1e-12, n)


@pytest.mark.parametrize("tau0", TAU0_VALUES)
@pytest.mark.parametrize("name,RTCls,offline_fn", RT_STATS,
                         ids=[s[0] for s in RT_STATS])
def test_realtime_frequency_matches_offline(frequency_stream, tau0,
                                            name, RTCls, offline_fn):
    rate = 1.0 / tau0
    taus = [m * tau0 for m in AFS]

    rt = RTCls(afs=AFS, tau0=tau0)
    for f in frequency_stream:
        rt.add_frequency(float(f))
    rt_dev = np.asarray(rt.dev, dtype=float)

    # reference 1: offline frequency path (same convention as add_frequency)
    _, off_freq, _, _ = offline_fn(frequency_stream, rate=rate,
                                   data_type="freq", taus=taus)
    # reference 2: offline statistics of the corresponding phase observations
    phase = at.frequency2phase(frequency_stream, rate)
    _, off_phase, _, _ = offline_fn(phase, rate=rate,
                                    data_type="phase", taus=taus)

    assert len(rt_dev) == len(AFS) == len(off_freq) == len(off_phase)
    err_freq = _relative_error(rt_dev, off_freq)
    err_phase = _relative_error(rt_dev, off_phase)
    assert err_freq < REL_TOL, (name, tau0, err_freq, rt_dev, off_freq)
    assert err_phase < REL_TOL, (name, tau0, err_phase, rt_dev, off_phase)


@pytest.mark.parametrize("tau0", [0.5, 0.25, 2.0])
def test_realtime_mdev_matches_offline_mdev(frequency_stream, tau0):
    rate = 1.0 / tau0
    taus = [m * tau0 for m in AFS]

    rt = at.realtime.tdev_realtime(afs=AFS, tau0=tau0)
    for f in frequency_stream:
        rt.add_frequency(float(f))
    rt_mdev = np.asarray(rt.mdev(), dtype=float)

    _, off_mdev, _, _ = at.mdev(frequency_stream, rate=rate,
                                data_type="freq", taus=taus)
    assert _relative_error(rt_mdev, off_mdev) < REL_TOL


def test_large_constant_offset_does_not_mask_tiny_fluctuations():
    """A large offset plus tiny (still representable) jitter must resolve."""
    rng = np.random.default_rng(777)
    n = 1500
    tau0 = 0.2
    afs = [1, 3, 10, 30]
    # offset 1 Hz with 1e-12 fluctuations (ULP(1.0) ~ 2.2e-16, so present)
    f = 1.0 + rng.normal(0.0, 1e-12, n)
    rate = 1.0 / tau0
    taus = [m * tau0 for m in afs]

    for name, RTCls, offline_fn in RT_STATS:
        rt = RTCls(afs=afs, tau0=tau0)
        for fi in f:
            rt.add_frequency(float(fi))
        _, off, _, _ = offline_fn(f, rate=rate, data_type="freq", taus=taus)
        err = _relative_error(rt.dev, off)
        assert err < REL_TOL, (name, err)
        # and the fluctuations are actually visible: the deviation is at
        # the noise scale, not dominated by the (annihilated) offset
        assert np.all(np.asarray(rt.dev) > 0.0)


def test_very_large_offset_with_representable_jitter():
    """Extreme offset scale (1e7) with representable jitter still matches."""
    rng = np.random.default_rng(4242)
    n = 1200
    tau0 = 1.0
    afs = [1, 2, 8, 25]
    f = 1e7 + rng.normal(0.0, 1e-3, n)  # ULP(1e7) ~ 1.9e-9 << 1e-3
    taus = [m * tau0 for m in afs]

    rt = at.realtime.oadev_realtime(afs=afs, tau0=tau0)
    for fi in f:
        rt.add_frequency(float(fi))
    _, off, _, _ = at.oadev(f, rate=1.0 / tau0, data_type="freq", taus=taus)
    assert _relative_error(rt.dev, off) < REL_TOL


@pytest.mark.parametrize("tau0", TAU0_VALUES)
@pytest.mark.parametrize("name,RTCls,offline_fn", RT_STATS,
                         ids=[s[0] for s in RT_STATS])
def test_phase_input_keeps_original_meaning(frequency_stream, tau0,
                                           name, RTCls, offline_fn):
    """add_phase() feed must equal offline phase statistics at any tau0."""
    rate = 1.0 / tau0
    taus = [m * tau0 for m in AFS]
    phase = at.frequency2phase(frequency_stream, rate)

    rt = RTCls(afs=AFS, tau0=tau0)
    for x in phase:
        rt.add_phase(float(x))
    _, off, _, _ = offline_fn(phase, rate=rate, data_type="phase", taus=taus)
    assert _relative_error(rt.dev, off) < REL_TOL, (name, tau0)


def test_taus_and_length_protocol_unchanged():
    rt = at.realtime.oadev_realtime(afs=[1, 2, 4], tau0=0.25)
    assert np.allclose(rt.taus(), [0.25, 0.5, 1.0])
    # N frequency samples produce N+1 stored phase points (origin + N)
    for i in range(10):
        rt.add_frequency(1e-6 + 1e-12 * i)
    assert len(rt.x) == 11
    assert len(rt.dev) == 3


def test_mixed_phase_then_frequency_does_not_crash():
    rt = at.realtime.oadev_realtime(afs=[1, 2], tau0=0.5)
    for x in [0.0, 1.0, 2.0, 3.0]:
        rt.add_phase(x)
    rt.add_frequency(0.1)
    rt.add_frequency(0.2)
    assert np.all(np.isfinite(rt.dev))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
