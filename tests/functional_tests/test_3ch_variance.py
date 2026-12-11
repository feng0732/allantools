#!/usr/bin/python

"""Tests for the signed three-cornered-hat variance components."""

import numpy as np
import pytest

import allantools as at


def _prescribed(pairwise_deviation, ns=100):
    """Deviation function whose result only depends on the input's first value.

    ``pairwise_deviation`` maps a marker (the first sample) to the deviation
    reported for the corresponding pairwise measurement. It lets the tests
    choose the pairwise variances exactly instead of relying on noisy data.
    """
    class Prescribed(object):
        def __call__(self, data, data_type='phase', rate=1.0, taus=None):
            taus = np.asarray(taus, dtype=float)
            key = int(round(float(data[0])))
            dev = pairwise_deviation[key] * np.ones(len(taus))
            return taus, dev, np.zeros(len(taus)), np.full(len(taus), ns)
    return Prescribed()


def test_sample_counts_track_rotation():
    """Per-clock sample counts are attached to the clock identity."""
    taus = np.array([1.0])

    class Counts(object):
        def __init__(self, mapping):
            self.mapping = mapping

        def __call__(self, data, data_type='phase', rate=1.0, taus=None):
            taus = np.asarray(taus, dtype=float)
            key = int(round(float(data[0])))
            dev = (1.0 + key) * np.ones(len(taus))
            return (taus, dev, np.zeros(len(taus)),
                    np.full(len(taus), self.mapping[key]))

    # AB -> 100 samples, BC -> 80, CA -> 120
    ab, bc, ca = np.zeros(5), np.ones(5), 2 * np.ones(5)
    base = at.three_cornered_hat_phase_variance(
        ab, bc, ca, 1.0, taus, Counts({0: 100, 1: 80, 2: 120}))
    # A draws on AB and CA, B on AB and BC, C on BC and CA.
    assert base.ns['A'][0] == 100
    assert base.ns['B'][0] == 80
    assert base.ns['C'][0] == 80

    rot = at.three_cornered_hat_phase_variance(
        bc, ca, ab, 1.0, taus, Counts({1: 80, 2: 120, 0: 100}))
    assert rot.ns['A'][0] == base.ns['B'][0]
    assert rot.ns['B'][0] == base.ns['C'][0]
    assert rot.ns['C'][0] == base.ns['A'][0]


def test_legacy_interface_still_unpacks():
    """The historical four-tuple contract must be preserved."""
    ab = at.noise.white(128)
    bc = at.noise.white(128)
    ca = at.noise.white(128)
    taus, dev, err, ns = at.three_cornered_hat_phase(
        ab, bc, ca, rate=1.0, taus='decade', function=at.oadev)
    assert isinstance(taus, np.ndarray)
    assert len(taus) == len(dev) == len(err) == len(ns)


def test_negative_component_retained_and_zeroed_deviation():
    """A negative component keeps its sign; the legacy deviation stays zero."""
    # var_AB=1, var_BC=4, var_CA=1  =>  var_A=-1, var_B=2, var_C=2
    fn = _prescribed({0: 1.0, 1: 2.0, 2: 1.0})
    taus = np.array([1.0, 2.0, 10.0])
    ab = np.zeros(10)
    bc = np.ones(10)
    ca = 2 * np.ones(10)

    result = at.three_cornered_hat_phase(ab, bc, ca, 1.0, taus, fn)

    np.testing.assert_allclose(result.variance['A'], -1.0)
    np.testing.assert_allclose(result.variance['B'], 2.0)
    np.testing.assert_allclose(result.variance['C'], 2.0)
    # The legacy deviation is clipped, as before.
    np.testing.assert_allclose(result[1], np.zeros(3))
    # The signed value survives, so it can be told apart from a true zero.
    assert np.all(result.variance['A'] < 0)


def test_zero_and_negative_are_distinguishable():
    """Exact zero and negative components are reported differently."""
    # var_AB=1, var_BC=2, var_CA=1  =>  var_A=0, var_B=1, var_C=1
    fn = _prescribed({0: 1.0, 1: np.sqrt(2.0), 2: 1.0})
    taus = np.array([1.0])
    zero = at.three_cornered_hat_phase(np.zeros(10), np.ones(10),
                                       2 * np.ones(10), 1.0, taus, fn)
    # The exact solution is zero (up to floating-point round-off).
    np.testing.assert_allclose(zero.variance['A'], 0.0, atol=1e-15)

    fn2 = _prescribed({0: 1.0, 1: 2.0, 2: 1.0})  # var_A = -1
    neg = at.three_cornered_hat_phase(np.zeros(10), np.ones(10),
                                      2 * np.ones(10), 1.0, taus, fn2)
    assert np.all(neg.variance['A'] < 0)


def test_variance_result_reconstructs_pairwise_variances():
    """Adding two clock components recovers the measured pairwise variance."""
    taus = np.array([1.0, 2.0])
    fn = _prescribed({0: 3.0, 1: 5.0, 2: 7.0})
    result = at.three_cornered_hat_phase_variance(
        np.zeros(10), np.ones(10), 2 * np.ones(10), 1.0, taus, fn)
    var_a, var_b, var_c = result[1], result[2], result[3]
    np.testing.assert_allclose(var_a + var_b, 9.0)   # AB
    np.testing.assert_allclose(var_b + var_c, 25.0)  # BC
    np.testing.assert_allclose(var_c + var_a, 49.0)  # CA
    # And they agree with the pairwise measurements reported alongside.
    np.testing.assert_allclose(var_a + var_b,
                               result.pairwise_variance['AB'])


def test_variance_result_components_correspond_to_clocks():
    """Components carry the identity of the clock and its sample count."""
    taus = np.array([1.0, 2.0])
    fn = _prescribed({0: 3.0, 1: 5.0, 2: 7.0}, ns=64)
    result = at.three_cornered_hat_phase_variance(
        np.zeros(10), np.ones(10), 2 * np.ones(10), 1.0, taus, fn)
    assert result.keys() == ('A', 'B', 'C')
    assert list(result.variance) == ['A', 'B', 'C']
    assert list(result.deviation) == ['A', 'B', 'C']
    assert list(result.ns) == ['A', 'B', 'C']
    assert np.array_equal(result['A'], result.variance['A'])
    assert np.array_equal(result['B'], result.variance['B'])
    for name in ('A', 'B', 'C'):
        assert np.all(result.ns[name] == 64)


def test_rotation_follows_clock_identity():
    """Renaming the clocks rotates the components with them."""
    taus = np.array([1.0, 2.0])
    fn = _prescribed({0: 3.0, 1: 5.0, 2: 7.0})
    ab, bc, ca = np.zeros(10), np.ones(10), 2 * np.ones(10)
    base = at.three_cornered_hat_phase_variance(ab, bc, ca, 1.0, taus, fn)

    # (ab, bc, ca) -> (bc, ca, ab): new A = old B, new B = old C, new C = old A.
    fn_rot = _prescribed({1: 5.0, 2: 7.0, 0: 3.0})
    rot = at.three_cornered_hat_phase_variance(bc, ca, ab, 1.0, taus, fn_rot)

    np.testing.assert_allclose(rot.variance['A'], base.variance['B'])
    np.testing.assert_allclose(rot.variance['B'], base.variance['C'])
    np.testing.assert_allclose(rot.variance['C'], base.variance['A'])
    assert np.array_equal(rot.ns['A'], base.ns['B'])
    assert np.array_equal(rot.ns['B'], base.ns['C'])
    assert np.array_equal(rot.ns['C'], base.ns['A'])


def test_real_data_reconstruction_error_is_small():
    """On real clock data the reconstruction error stays at float precision."""
    rng = np.random.default_rng(20261210)
    n = 2048
    ph_a = rng.normal(size=n) * 1.0
    ph_b = rng.normal(size=n) * 3.0
    ph_c = rng.normal(size=n) * 9.0
    ab, bc, ca = ph_a - ph_b, ph_b - ph_c, ph_c - ph_a
    result = at.three_cornered_hat_phase_variance(
        ab, bc, ca, rate=1.0, taus='decade', function=at.oadev)
    var_a, var_b, var_c = result[1], result[2], result[3]
    scale = np.max(np.abs(result.pairwise_variance['AB']))
    np.testing.assert_allclose(var_a + var_b,
                               result.pairwise_variance['AB'],
                               rtol=1e-12, atol=1e-12 * scale)
    np.testing.assert_allclose(var_b + var_c,
                               result.pairwise_variance['BC'],
                               rtol=1e-12, atol=1e-12 * scale)
    np.testing.assert_allclose(var_c + var_a,
                               result.pairwise_variance['CA'],
                               rtol=1e-12, atol=1e-12 * scale)


def test_legacy_deviation_matches_clipped_signed_variance():
    """The non-negative deviation equals sqrt(max(signed variance, 0))."""
    rng = np.random.default_rng(11)
    n = 512
    ph_a = rng.normal(size=n)
    ph_b = rng.normal(size=n) * 2
    ph_c = rng.normal(size=n) * 4
    result = at.three_cornered_hat_phase(
        ph_a - ph_b, ph_b - ph_c, ph_c - ph_a,
        rate=1.0, taus='decade', function=at.oadev)
    for name in ('A', 'B', 'C'):
        np.testing.assert_allclose(
            result.deviation[name],
            np.sqrt(np.maximum(result.variance[name], 0.0)))
    np.testing.assert_allclose(result[1], result.deviation['A'])


def test_new_names_exported():
    import allantools
    for name in ('three_cornered_hat_phase_variance',
                 'three_cornered_hat_variance',
                 'three_cornered_hat_signed_variance',
                 'ThreeCorneredHatResult',
                 'ThreeCorneredHatVarianceResult'):
        assert name in allantools.__all__
        assert hasattr(allantools, name)


def test_results_are_picklable_and_copyable():
    import copy
    import pickle
    rng = np.random.default_rng(5)
    ab, bc, ca = (rng.normal(size=256) for _ in range(3))
    result = at.three_cornered_hat_phase(
        ab, bc, ca, rate=1.0, taus='octave', function=at.oadev)
    for clone in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert type(clone) is type(result)
        for name in ('A', 'B', 'C'):
            np.testing.assert_array_equal(clone.variance[name],
                                          result.variance[name])


if __name__ == "__main__":
    pytest.main([__file__])
