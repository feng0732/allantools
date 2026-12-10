"""
Prefix-exactness and bounded-memory tests for the real-time estimators.

The streaming :class:`oadev_realtime`, :class:`ohdev_realtime` and
:class:`tdev_realtime` classes must satisfy two requirements:

1. At *every* valid prefix of the incoming phase series their reported
   deviation agrees with the offline allantools estimate computed from the
   same prefix, to a relative error no larger than 1e-8.
2. With a fixed set of averaging factors whose maximum is 16, at most 64
   phase samples are retained in memory (``4 * max(afs)``), while the
   cumulative statistics still cover every observation since startup.

The automatic averaging-factor expansion (``auto_afs=True``) keeps working.
"""

import numpy as np
import pytest

import allantools as at
from allantools.allantools import calc_adev_phase

REL_TOL = 1e-8
MEM_FACTOR = 4


def _ref_oadev(phase_prefix, m, tau0):
    """Canonical overlapping Allan deviation for one factor (no small-n drop)."""
    dev, _, _ = calc_adev_phase(np.asarray(phase_prefix, dtype=float),
                                1.0 / tau0, int(m), 1)
    return float(dev)


def _ref_ohdev(phase_prefix, m, tau0):
    """Canonical overlapping Hadamard deviation for one factor."""
    dev, _, _ = at.calc_hdev_phase(np.asarray(phase_prefix, dtype=float),
                                   1.0 / tau0, int(m), 1)
    return float(dev)


def _ref_tdev(phase_prefix, m, tau0):
    """Canonical TDEV for one factor, replicating the single-``m`` core of
    :func:`allantools.mdev` -> :func:`allantools.tdev` without the
    ``remove_small_ns`` filtering (so the very first valid prefixes are
    included).
    """
    phase = np.asarray(phase_prefix, dtype=float)
    n_total = len(phase)
    m = int(m)
    tau = m * float(tau0)  # taus_used produced by tau_generator

    d0 = phase[0:m]
    d1 = phase[m:2 * m]
    d2 = phase[2 * m:3 * m]
    e = min(len(d0), len(d1), len(d2))
    v = np.sum(d2[:e] - 2.0 * d1[:e] + d0[:e])
    s = v * v

    d3 = phase[3 * m:]
    d2b = phase[2 * m:]
    d1b = phase[m:]
    d0b = phase[0:]
    e2 = min(len(d0b), len(d1b), len(d2b), len(d3))
    n_blocks = e2 + 1
    if e2 > 0:
        v_arr = v + np.cumsum(
            d3[:e2] - 3.0 * d2b[:e2] + 3.0 * d1b[:e2] - d0b[:e2])
        s = s + np.sum(v_arr * v_arr)

    mdev = np.sqrt(s / (2.0 * m * m * tau * tau * n_blocks))
    return float(tau * mdev / np.sqrt(3.0))


def _max_rel_error(rt, ref_fn, phase, afs, tau0, first_valid):
    """Stream ``phase`` and compare each AF at every valid prefix."""
    rt = rt
    worst = 0.0
    worst_info = None
    for n in range(1, len(phase) + 1):
        rt.add_phase(float(phase[n - 1]))
        prefix = phase[:n]
        for j, m in enumerate(afs):
            m = int(m)
            if n < first_valid(m):
                continue
            ref = ref_fn(prefix, m, tau0)
            got = float(rt.dev[j])
            denom = max(abs(ref), 1e-300)
            err = abs(got - ref) / denom
            if err > worst:
                worst = err
                worst_info = (n, m, got, ref)
    return worst, worst_info


@pytest.mark.parametrize("seed", [0, 17, 2026])
@pytest.mark.parametrize("tau0", [1.0, 0.5, 2.0])
def test_oadev_prefix_matches_offline(seed, tau0):
    rng = np.random.default_rng(seed)
    phase = np.cumsum(rng.standard_normal(320)) * 0.05 \
        + rng.standard_normal(320) * 0.2
    afs = [1, 2, 4, 8, 16]
    rt = at.realtime.oadev_realtime(afs=afs, tau0=tau0)
    worst, info = _max_rel_error(
        rt, _ref_oadev, phase, afs, tau0,
        first_valid=lambda m: 2 * m + 1)
    assert worst <= REL_TOL, f"worst rel err {worst}: {info}"


@pytest.mark.parametrize("seed", [0, 17, 2026])
@pytest.mark.parametrize("tau0", [1.0, 0.5, 2.0])
def test_ohdev_prefix_matches_offline(seed, tau0):
    rng = np.random.default_rng(seed)
    phase = np.cumsum(rng.standard_normal(320)) * 0.05 \
        + rng.standard_normal(320) * 0.2
    afs = [1, 2, 4, 8, 16]
    rt = at.realtime.ohdev_realtime(afs=afs, tau0=tau0)
    worst, info = _max_rel_error(
        rt, _ref_ohdev, phase, afs, tau0,
        first_valid=lambda m: 3 * m + 1)
    assert worst <= REL_TOL, f"worst rel err {worst}: {info}"


@pytest.mark.parametrize("seed", [0, 17, 2026])
@pytest.mark.parametrize("tau0", [1.0, 0.5, 2.0])
def test_tdev_prefix_matches_offline(seed, tau0):
    rng = np.random.default_rng(seed)
    phase = np.cumsum(rng.standard_normal(320)) * 0.05 \
        + rng.standard_normal(320) * 0.2
    afs = [1, 2, 4, 8, 16]
    rt = at.realtime.tdev_realtime(afs=afs, tau0=tau0)
    # TDEV emits a (partial) first-block estimate already from N=2m+1.
    worst, info = _max_rel_error(
        rt, _ref_tdev, phase, afs, tau0,
        first_valid=lambda m: 2 * m + 1)
    assert worst <= REL_TOL, f"worst rel err {worst}: {info}"
    # and mdev() must match the offline Modified Allan deviation
    md_off = at.mdev(phase, rate=1.0 / tau0, data_type="phase",
                     taus=[m * tau0 for m in afs])[1]
    md_rt = rt.mdev()
    for j, m in enumerate(afs):
        assert abs(md_rt[j] - md_off[j]) / max(abs(md_off[j]), 1e-300) <= REL_TOL


def test_tdev_early_startup_window_is_not_zero():
    """Regression: for m>1 the prefixes 2m+1..3m-1 previously reported 0
    although the offline partial-block TDEV is non-zero."""
    phase = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0]  # N=7, m=2 -> N=5,6 early
    rt = at.realtime.tdev_realtime(afs=[2], tau0=1.0)
    for n, p in enumerate(phase, start=1):
        rt.add_phase(p)
        if 2 * 2 + 1 <= n < 3 * 2:  # n == 5 only for this series length
            ref = _ref_tdev(phase[:n], 2, 1.0)
            assert rt.dev[0] > 0.0
            assert abs(rt.dev[0] - ref) / abs(ref) <= REL_TOL
    # at the final prefix the streaming value equals public at.tdev
    _, td, _, _ = at.tdev(np.asarray(phase), rate=1.0, taus=[2.0])
    assert abs(rt.dev[0] - td[0]) / abs(td[0]) <= REL_TOL


@pytest.mark.parametrize("cls,off_fn", [
    (at.realtime.oadev_realtime, at.oadev),
    (at.realtime.ohdev_realtime, at.ohdev),
    (at.realtime.tdev_realtime, at.tdev),
])
def test_final_prefix_matches_public_offline(cls, off_fn):
    rng = np.random.default_rng(99)
    phase = np.cumsum(rng.standard_normal(800)) * 0.02 \
        + rng.standard_normal(800) * 0.1
    afs = [1, 2, 4, 8, 16]
    tau0 = 1.0
    rt = cls(afs=afs, tau0=tau0)
    for p in phase:
        rt.add_phase(float(p))
    taus_off, dev_off, _, _ = off_fn(phase, rate=1.0 / tau0,
                                     data_type="phase",
                                     taus=[m * tau0 for m in afs])
    assert len(dev_off) == len(afs)
    for j, m in enumerate(afs):
        assert abs(rt.dev[j] - dev_off[j]) / abs(dev_off[j]) <= REL_TOL
        assert abs(rt.taus()[j] - taus_off[j]) < 1e-12


@pytest.mark.parametrize("cls", [
    at.realtime.oadev_realtime,
    at.realtime.ohdev_realtime,
    at.realtime.tdev_realtime,
])
def test_fixed_af16_retains_at_most_64_samples(cls):
    rng = np.random.default_rng(5)
    phase = rng.standard_normal(2000)
    afs = [1, 2, 4, 8, 16]
    rt = cls(afs=afs, tau0=1.0)
    max_retained = 0
    for p in phase:
        rt.add_phase(float(p))
        max_retained = max(max_retained, len(rt.x))
    assert max_retained <= MEM_FACTOR * max(afs) == 64
    assert len(rt.x) == 64          # window is full after enough samples
    assert rt.n == len(phase)       # but the count covers the whole stream
    # cumulative statistics still agree with the full offline batch
    if cls is at.realtime.oadev_realtime:
        off = at.oadev(phase, taus=[16.0])[1][-1]
    elif cls is at.realtime.ohdev_realtime:
        off = at.ohdev(phase, taus=[16.0])[1][-1]
    else:
        off = at.tdev(phase, taus=[16.0])[1][-1]
    assert abs(rt.dev[-1] - off) / abs(off) <= REL_TOL


@pytest.mark.parametrize("max_af,expected_limit", [(1, 4), (3, 12), (7, 28),
                                                   (16, 64)])
def test_window_capacity_tracks_max_af(max_af, expected_limit):
    rt = at.realtime.oadev_realtime(afs=[1, max_af])
    assert rt.history_limit == expected_limit
    rng = np.random.default_rng(1)
    for p in rng.standard_normal(500):
        rt.add_phase(float(p))
        assert len(rt.x) <= expected_limit


def test_auto_af_expansion_still_works():
    phase = at.noise.white(1024)
    for cls in (at.realtime.oadev_realtime,
                at.realtime.ohdev_realtime,
                at.realtime.tdev_realtime):
        rt = cls(tau0=1.0, auto_afs=True)
        for p in phase:
            rt.add_phase(p)
        assert len(rt.afs) > 1
        assert len(rt.dev) == len(rt.afs)
        assert len(rt.taus()) == len(rt.afs)
        assert np.all(np.isfinite(rt.dev))
        assert rt.n == len(phase)
        # newly added factors keep producing aligned outputs
        assert rt.devs().shape == (len(rt.afs),)


def test_frequency_input_matches_integrated_phase_stream():
    rng = np.random.default_rng(3)
    freqs = rng.standard_normal(200) * 0.01 + 100.0
    phase_from_freq = [0.0]
    for f in freqs:
        phase_from_freq.append(phase_from_freq[-1] + f)

    for cls in (at.realtime.oadev_realtime, at.realtime.ohdev_realtime,
                at.realtime.tdev_realtime):
        rt_f = cls(afs=[1, 2, 4], tau0=1.0)
        for f in freqs:
            rt_f.add_frequency(float(f))
        rt_p = cls(afs=[1, 2, 4], tau0=1.0)
        for p in phase_from_freq:
            rt_p.add_phase(float(p))
        assert np.allclose(rt_f.dev, rt_p.dev, rtol=1e-12, atol=0.0)
