"""
    Real-time statistics
    ====================

    Statistics are computed 'on-the-fly' from a stream of
    phase/frequency samples.

    The incremental algorithms only need a short sliding window of recent
    phase samples together with a few cumulative sums.  For a fixed set of
    averaging factors the retained phase history is therefore bounded by
    ``4 * max(afs)`` samples (so with ``max(afs) == 16`` at most 64 phase
    samples are kept), while the cumulative sums still cover *every* valid
    observation received since startup.  At every prefix the reported
    deviation equals the batch/offline estimate computed from exactly the
    same phase samples (to floating-point precision, i.e. relative error
    well below 1e-8).

    In ``auto_afs=True`` mode the averaging-factor list grows as more data
    arrives (the original behaviour); in that mode the full phase history
    is retained so that newly added averaging factors can follow the same
    incremental startup rules as before.

    **Author:** Anders Wallin (anders.e.e.wallin "at" gmail.com)

    Initial version 2019 July, Anders E. E. Wallin.

    This file is part of allantools, see https://github.com/aewallin/allantools

    Version history
    ---------------

    **2019.07**
    - Initial release

    **2026.12**
    - Bounded phase history for fixed AF sets (sliding window of at most
      ``4*max(afs)`` samples) instead of storing every received phase.
    - Prefix-exact incremental OADEV/OHDEV/TDEV: every reported value now
      matches the offline estimate on the same phase prefix.  TDEV also
      reports the correct partial-block value during the
      ``2*m+1 .. 3*m`` sample startup window (previously zero).
    - Kahan-compensated accumulation of the squared sums for long streams.

    License
    -------
    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

import numpy


#: Number of retained phase samples per unit of maximum averaging factor.
#: The largest lag used by any of the statistics is 3*af (OHDEV/TDEV fourth
#: difference), so 4*max_af gives a safe margin and yields exactly 64
#: retained samples for max_af == 16.
HISTORY_FACTOR = 4


def kahan_add(total, compensation, term):
    """Kahan compensated summation of ``term`` into ``total``.

    Returns the updated ``(total, compensation)`` pair.  The compensation
    state is kept per accumulator so that long streams of squared
    difference terms do not lose low-order bits to sequential rounding.
    """
    y = term - compensation
    new_total = total + y
    new_compensation = (new_total - total) - y
    return new_total, new_compensation


class dev_realtime(object):
    """ Base-class for real-time statistics """
    def __init__(self, afs=[1], tau0=1.0, auto_afs=False, pts_per_decade=4,
                 history_factor=HISTORY_FACTOR):
        self.x = []                         # recent phase time-series (sliding window)
        self.afs = [int(a) for a in afs]    # averaging factors, tau = af*tau0
        self.auto_afs = auto_afs
        self.history_factor = int(history_factor)
        # logscpace will fail at >=6 (?), need to remove duplicates?
        self.af_taus = numpy.logspace(0, 1, pts_per_decade+1)[:-1]
        # logspace index, to keep track of afs in auto-af mode
        self.af_idx = 0
        self.af_decade = 0    # logspace decade
        if auto_afs:
            self.afs = [1]
        # total number of phase samples pushed since startup (this is the
        # prefix length N; unlike len(self.x) it is unaffected by windowing)
        self.n = 0
        self.dev = numpy.zeros(len(self.afs))    # resulting xDEV
        self.tau0 = float(tau0)                  # time-interval between points
        # Maximum number of phase samples retained in the sliding window.
        # Fixed-AF mode is bounded; auto-AF mode keeps the full history
        # (its AF list grows with the stream and the original behaviour is
        # preserved).
        self.history_limit = self._history_capacity()
        if self.auto_afs:
            self.history_limit = None

    def _history_capacity(self):
        """Sliding-window capacity for the current AF set."""
        if not self.afs:
            return self.history_factor
        return self.history_factor * max(self.afs)

    def _push_phase(self, xnew):
        """Append one phase sample and maintain the bounded history window."""
        self.x.append(float(xnew))
        self.n += 1
        if self.history_limit is not None and len(self.x) > self.history_limit:
            # Drop the oldest samples.  The window is wider than the largest
            # required lag (3*max_af), so every sample needed to form the
            # current difference terms is still present.
            excess = len(self.x) - self.history_limit
            del self.x[:excess]

    def update_af(self):
        """ used in auto-AF mode,
            - check if we can add another AF
            - if yes, add it.
        """
        next_idx = self.af_idx+1
        next_decade = self.af_decade
        if next_idx == len(self.af_taus):
            next_idx = 0
            next_decade = self.af_decade + 1

        # next possible AF:
        next_af = int(numpy.round(
            pow(10.0, next_decade) * self.af_taus[next_idx]))
        if self.n >= (2*next_af+1):  # can compute next AF
            self.afs.append(next_af)  # new AF
            self.add_af()  # tell subclass to update internal variables
            self.dev = numpy.append(self.dev, 0)  # new dev
            self.af_idx = next_idx
            self.af_decade = next_decade
            # In auto-AF mode the full phase history is retained (the
            # original behaviour); the bounded window only applies to the
            # fixed-AF configuration configured at construction.
            if not self.auto_afs:
                self.history_limit = self._history_capacity()
        else:
            pass
            # print "no new AF "

    def add_frequency(self, f):
        """ add new frequency point, in units of Hz """
        if not self.x:  # empty sequence
            self.add_phase(0)  # initialize
        self.add_phase(self.x[-1] + f)  # integration

    def taus(self):
        """ return taus, in unit of seconds """
        return self.tau0*numpy.array(self.afs)

    def add_af(self):
        pass  # define in subclass!

    def devs(self):
        """ return deviation """
        return self.dev


class oadev_realtime(dev_realtime):
    """ Overlapping Allan deviation in real-time from a stream of
    phase/frequency samples.

    For averaging factor ``m`` and prefix length ``N`` the incremental sum
    is

    .. math::
        S = \\sum_{k=0}^{N-2m-1} (x_{k+2m} - 2x_{k+m} + x_k)^2

    and the reported value is

    .. math::
        \\sigma_{OADEV}(m\\tau_0) =
            \\sqrt{ S / (2 (m\\tau_0)^2 (N-2m)) },

    exactly the overlapping Allan deviation returned by
    :func:`allantools.oadev` for the same phase prefix.

    Only the last ``4*max(m)`` phase samples are retained; ``S`` accumulates
    all terms since startup.

    Reference [Dobrogowski2007]_
    """
    def __init__(self, afs=[1], tau0=1.0, auto_afs=False, pts_per_decade=4):
        super(oadev_realtime, self).__init__(afs=afs, tau0=tau0,
                                             auto_afs=auto_afs,
                                             pts_per_decade=pts_per_decade)
        self.S = numpy.zeros(len(self.afs))      # sum-of-squares
        self.S_c = numpy.zeros(len(self.afs))    # Kahan compensation for S

    def add_phase(self, xnew):
        """ add new phase point, in units of seconds """
        self._push_phase(xnew)
        n = self.n
        for idx, af in enumerate(self.afs):
            if n >= (2*int(af)+1):
                self.update_S(idx)
        if self.auto_afs:
            self.update_af()

    def update_S(self, idx):
        """ update S, sum-of-squares.
            Eqn (9) in Dobrogowski2007, identical to the overlapping
            Allan variance sum in calc_adev_phase(stride=1).
        """
        af = int(self.afs[idx])
        x = self.x
        # newest point is x[i] with i = n-1; this term is k = i-2*af
        v_new = x[-1] - 2.0*x[-1-af] + x[-1-2*af]
        self.S[idx], self.S_c[idx] = kahan_add(
            float(self.S[idx]), float(self.S_c[idx]), v_new*v_new)
        n_terms = self.n - 2*af              # i+1-2*af in the old indexing
        self.dev[idx] = numpy.sqrt(
            (1.0/(2.0*pow(af*self.tau0, 2)*n_terms)) * self.S[idx])

    def add_af(self):
        self.S = numpy.append(self.S, 0)
        self.S_c = numpy.append(self.S_c, 0)


class ohdev_realtime(dev_realtime):
    """ Overlapping Hadamard deviation in real-time from a stream of
    phase/frequency samples.

    For averaging factor ``m`` and prefix length ``N`` the incremental sum
    is

    .. math::
        S = \\sum_{k=0}^{N-3m-1}
            (x_{k+3m} - 3x_{k+2m} + 3x_{k+m} - x_k)^2

    and the reported value is

    .. math::
        \\sigma_{OHDEV}(m\\tau_0) =
            \\sqrt{ S / (6 (m\\tau_0)^2 (N-3m)) },

    exactly the overlapping Hadamard deviation returned by
    :func:`allantools.ohdev` for the same phase prefix.

    Only the last ``4*max(m)`` phase samples are retained; ``S`` accumulates
    all terms since startup.

    Reference [Dobrogowski2007]_
    """
    def __init__(self, afs=[1], tau0=1.0, auto_afs=False, pts_per_decade=4):
        super(ohdev_realtime, self).__init__(afs=afs, tau0=tau0,
                                             auto_afs=auto_afs,
                                             pts_per_decade=pts_per_decade)
        self.S = numpy.zeros(len(self.afs))      # sum-of-squares
        self.S_c = numpy.zeros(len(self.afs))    # Kahan compensation for S

    def add_af(self):
        self.S = numpy.append(self.S, 0)
        self.S_c = numpy.append(self.S_c, 0)

    def add_phase(self, xnew):
        """ add new phase point """
        self._push_phase(xnew)
        n = self.n
        for idx, af in enumerate(self.afs):
            if n >= 3*int(af)+1:
                self.update_S(idx)
        if self.auto_afs:
            self.update_af()

    def update_S(self, idx):
        """ update S, sum-of-squares """
        af = int(self.afs[idx])
        x = self.x
        # newest point is x[i] with i = n-1; this term is k = i-3*af
        w_new = (x[-1] - 3.0*x[-1-af] +
                 3.0*x[-1-2*af] - x[-1-3*af])
        self.S[idx], self.S_c[idx] = kahan_add(
            float(self.S[idx]), float(self.S_c[idx]), w_new*w_new)
        n_terms = self.n - 3*af              # i+1-3*af in the old indexing
        self.dev[idx] = numpy.sqrt(
            (1.0/(6.0*pow(af*self.tau0, 2)*n_terms)) * self.S[idx])


class tdev_realtime(dev_realtime):
    """ Time deviation and Modified Allan deviation in real-time from a
    stream of phase/frequency samples.

    The streaming state follows the same block-sum identity as the offline
    Modified Allan deviation (:func:`allantools.mdev`, used by
    :func:`allantools.tdev`).  For averaging factor ``m`` define the
    second-difference terms

    .. math::
        d_k = x_{k+2m} - 2x_{k+m} + x_k

    and the length-``m`` block sums

    .. math::
        B_j = \\sum_{k=j}^{j+m-1} d_k .

    The first block ``B_0`` is accumulated while samples
    ``2m+1 .. 3m`` arrive (the ``update_S3n`` phase); afterwards each new
    fourth-difference updates the running block sum,

    .. math::
        B_{j+1} = B_j + (x_{j+3m} - 3x_{j+2m} + 3x_{j+m} - x_j),

    and ``So = sum_j B_j^2`` is accumulated.  With
    ``n_blocks = N-3m+1`` the time deviation is

    .. math::
        \\sigma_{TDEV}(m\\tau_0) = \\sqrt{ So / (6 m^2 n_{blocks}) },

    which is identical to ``taus*mdev/sqrt(3)`` from the offline routines
    for every prefix.  During the partial startup window ``2m+1 <= N < 3m``
    the single partial block is reported, matching the offline formula on
    that prefix.

    Only the last ``4*max(m)`` phase samples are retained; the scalar
    block sums cover all observations since startup.  ``mdev()`` scales the
    TDEV result to the Modified Allan deviation.

    Reference [Dobrogowski2007]_
    """
    def __init__(self, afs=[1], tau0=1.0, auto_afs=False, pts_per_decade=4):
        super(tdev_realtime, self).__init__(afs=afs, tau0=tau0,
                                            auto_afs=auto_afs,
                                            pts_per_decade=pts_per_decade)
        self.S = numpy.zeros(len(self.afs))      # running block sum B_j
        self.S_c = numpy.zeros(len(self.afs))    # Kahan compensation for S
        self.So = numpy.zeros(len(self.afs))     # sum of squared block sums
        self.So_c = numpy.zeros(len(self.afs))    # Kahan compensation for So

    def add_phase(self, xnew):
        """ add new phase point """
        self._push_phase(xnew)
        n = self.n
        for idx, af in enumerate(self.afs):
            m = int(af)
            if n >= 3*m+1:  # 3m+1 samples measured: full block stream
                self.update_S(idx)
            elif n >= 2*m+1:  # 2m+1 .. 3m samples: first block accumulates
                self.update_S3n(idx)

        if self.auto_afs:
            self.update_af()

    def add_af(self):
        self.S = numpy.append(self.S, 0)
        self.S_c = numpy.append(self.S_c, 0)
        self.So = numpy.append(self.So, 0)
        self.So_c = numpy.append(self.So_c, 0)

    def update_S3n(self, idx):
        """ Accumulate the (partial) first block B_0, Eqn (13) in
            Dobrogowski2007.

            Called once per arriving sample for prefix lengths
            ``2*m+1 <= N <= 3*m``.  After the call at prefix N the running
            sum equals the offline first-loop value
            ``sum_{k=0}^{N-2m-1} d_k``.  During this window the offline
            mdev sum contains this single (possibly partial) block, so the
            deviation is already well-defined.
        """
        af = int(self.afs[idx])
        x = self.x
        # second difference with the newest point at index n-1; this is the
        # next term d_{(n-1)-2*af} of the first block B_0.
        d_new = x[-1] - 2.0*x[-1-af] + x[-1-2*af]
        self.S[idx], self.S_c[idx] = kahan_add(
            float(self.S[idx]), float(self.S_c[idx]), d_new)
        # The first block is the only block accumulated so far; its square
        # is the whole So sum for this prefix (block count == 1).
        self.So[idx] = self.S[idx] * self.S[idx]
        self.So_c[idx] = 0.0
        self.dev[idx] = numpy.sqrt(self.So[idx] / (6.0*af*af))

    def update_dev(self, idx):
        """ Eqn (14) in Dobrogowski2007, TDEV from the accumulated So """
        num_pts = self.n
        af = int(self.afs[idx])
        n_blocks = num_pts - 3*af + 1
        self.dev[idx] = numpy.sqrt(
            (1.0/6.0)*(1.0/n_blocks)*(1.0/pow(af, 2))*(self.So[idx]))

    def update_S(self, idx):
        """ update S, the running block sum, and So = sum of S^2.
            Eqn (12)/(11) in Dobrogowski2007, identical to the cumsum
            block-sum identity used by allantools.mdev.
        """
        af = int(self.afs[idx])
        x = self.x
        assert self.n >= 3*af+1
        # Eqn (12): new fourth difference Delta_{i-3m} with i = n-1
        delta_new = (-1.0*x[-1-3*af] + 3.0*x[-1-2*af] -
                     3.0*x[-1-af] + x[-1])
        self.S[idx], self.S_c[idx] = kahan_add(
            float(self.S[idx]), float(self.S_c[idx]), delta_new)
        # Eqn (11): So += S^2 (S is now the next block sum B_j)
        block_sq = self.S[idx] * self.S[idx]
        self.So[idx], self.So_c[idx] = kahan_add(
            float(self.So[idx]), float(self.So_c[idx]), block_sq)
        self.update_dev(idx)

    def mdev(self):
        """ scale tdev to output mdev """
        mdev = self.dev.copy()
        for idx, af in enumerate(self.afs):
            mdev[idx] = mdev[idx]*numpy.sqrt(3)/(int(af)*self.tau0)
        return mdev

# end of file realtime.py
