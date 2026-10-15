import numpy as np

"""
# TripleAxisUB — Usage Notes

A class for UB-matrix calculation and angle/HKL conversion for a triple-axis
neutron spectrometer (Busing-Levy convention, Gram-Schmidt orthogonalization).

This version adds full sample-goniometer support (sgu/sgl tilt circles), in
addition to the original in-plane (s1, s2) calculation. See the
`angles_to_hkl_gonio` / `angles_to_hkl_gonio_batch` methods below.

## Correct usage sequence

```python
tas = TripleAxisUB(a, b, c, alpha, beta, gamma, d_m=3.354, d_a=3.354)

# 1. Calibrate the orientation from two measured alignment peaks.
#    Pass the elastic monochromator angle (m2_elastic) used during this
#    calibration measurement, NOT a separate set_beam_state() call.
tas.compute_UB(hkl1, angles1, hkl2, angles2, m2_elastic)

# 2. Only AFTER compute_UB, set the real ki/kf (or Ei/Ef) you actually
#    want to run the experiment at.
tas.set_beam_state(ki=2.9, kf=2.662)   # or Ei=..., Ef=..., or m2=..., a2=...

# 3. UB is now fixed. Use it as many times as you like:
s1, s2 = tas.hkl_to_angles(H, K, L)
hkl     = tas.angles_to_hkl(s1, s2)

# You can call set_beam_state() again at any later point (e.g. for each
# point of an energy scan) without affecting UB.
```

### Why the order matters

`compute_UB` ends with:

```python
self.ki = k_cal
self.kf = k_cal
```

It **always overwrites** `ki`/`kf` with the elastic wavevector derived from
`m2_elastic`, regardless of anything set earlier.

`compute_UB` doesn't need a prior `set_beam_state` call at all - give it
`m2_elastic` directly and it derives its own elastic `k_cal`. Set the *real*
run condition only after calling `compute_UB`.

## Goniometer (sgu/sgl) angle-to-HKL conversion

`angles_to_hkl_gonio` (and its vectorized counterpart
`angles_to_hkl_gonio_batch`) reproduce the standard 4-circle
instrument-angle -> HKL conversion used at real triple-axis beamlines,
directly from the raw motor readings:

  - m2: monochromator 2-theta (sets ki)
  - a2: analyzer 2-theta (sets kf)
  - s1: sample table rotation (often labeled "A3"/"phi" depending on facility)
  - s2: sample scattering angle / detector arm 2-theta (often "A4")
  - sgu, sgl: upper/lower sample tilt circles ("chi"-like goniometer arcs),
    in degrees, both zero for a perfectly flat (in-plane) sample mount.

These functions take the same inputs as the `AnglesToQhkl` reference
function they're modeled on, except `UBMat` is no longer a parameter -
the class's own `self.UB` (from `compute_UB`) is used internally instead.
With `sgu = sgl = 0`, the result of `angles_to_hkl_gonio` matches
`angles_to_hkl` exactly (both reduce to the in-plane-only calculation).

## compute_UB is also goniometer-aware

`compute_UB` now takes per-peak motor state (including sgu/sgl) instead of a
single shared `m2_elastic`:

```python
tas.compute_UB(
    hkl1, {'s1': .., 's2': .., 'sgu': .., 'sgl': .., 'm2': ..},
    hkl2, {'s1': .., 's2': .., 'sgu': .., 'sgl': .., 'm2': ..},
)
```

(`sgu`/`sgl` default to 0.0 if omitted; a tuple `(s1, s2, sgu, sgl, m2)` or
`(s1, s2, m2)` also works in place of a dict.) Each peak's `m2` sets its own
wavelength (`ki = kf` assumed, i.e. an elastic alignment measurement) - the
two peaks don't need to share a wavelength or a tilt. This matters because
the old version implicitly assumed `sgu = sgl = 0` for both alignment peaks;
if the goniometer was tilted (even unintentionally, e.g. while still hunting
for the best alignment) during either measurement, the old `compute_UB`
silently dropped that tilt and `U` came out wrong. With `sgu = sgl = 0` for
both peaks, the new `compute_UB` reproduces the original calculation exactly.
"""


class TripleAxisUB:
    """
    A class to handle UB matrix calculations and coordinate conversions 
    for a Triple Axis Spectrometer (TAS) using the Busing-Levy method 
    and Gram-Schmidt orthogonalization.
    """
    
    # Conversion constant for neutrons: E (meV) = NEUTRON_CONSTANT * k^2 (A^-2)
    NEUTRON_CONSTANT = 2.07214178

    def __init__(self, a, b, c, alpha, beta, gamma, d_m=3.354, d_a=3.354):
        """
        Initialize lattice parameters and calculate the static B matrix.
        Angles should be provided in degrees. Default crystal d-spacings 
        are set to Pyrolytic Graphite (PG 002) = 3.354 Angstroms.
        """
        self.a = a
        self.b = b
        self.c = c
        self.alpha = np.radians(alpha)
        self.beta = np.radians(beta)
        self.gamma = np.radians(gamma)
        
        self.d_m = d_m
        self.d_a = d_a
        
        # Internal state matrices
        self.B = None
        self.U = None
        self.UB = None
        
        # Current instrument beam properties
        self.ki = None
        self.kf = None
        
        # Calculate the B matrix immediately upon initialization
        self._build_B_matrix()

    def _build_B_matrix(self):
        """Builds the standard Busing-Levy B matrix mapping HKL to crystal Cartesian space."""
        cos_a, cos_b, cos_g = np.cos(self.alpha), np.cos(self.beta), np.cos(self.gamma)
        sin_a, sin_b, sin_g = np.sin(self.alpha), np.sin(self.beta), np.sin(self.gamma)
        
        # Direct cell volume
        V = self.a * self.b * self.c * np.sqrt(
            1 - cos_a**2 - cos_b**2 - cos_g**2 + 2 * cos_a * cos_b * cos_g
        )
        
        # Reciprocal lattice parameters (without 2*pi factor, standard Busing-Levy convention)
        a_star = self.b * self.c * sin_a / V
        b_star = self.a * self.c * sin_b / V
        c_star = self.a * self.b * sin_g / V
        
        cos_a_star = (cos_b * cos_g - cos_a) / (sin_b * sin_g)
        cos_b_star = (cos_a * cos_g - cos_b) / (sin_a * sin_g)
        cos_g_star = (cos_a * cos_b - cos_g) / (sin_a * sin_b)
        
        sin_b_star = np.sqrt(1 - cos_b_star**2)
        sin_g_star = np.sqrt(1 - cos_g_star**2)
        
        # Populate B matrix elements
        self.B = np.zeros((3, 3))
        self.B[0, 0] = a_star
        self.B[0, 1] = b_star * cos_g_star
        self.B[0, 2] = c_star * cos_b_star
        self.B[1, 1] = b_star * sin_g_star
        self.B[1, 2] = -c_star * sin_b_star * cos_a
        self.B[2, 2] = c_star * sin_b_star * sin_a

    def energy_to_k(self, E):
        """Convert neutron energy (meV) to wavevector magnitude k (A^-1)."""
        return np.sqrt(E / self.NEUTRON_CONSTANT)

    def k_to_energy(self, k):
        """Convert wavevector magnitude k (A^-1) to neutron energy (meV)."""
        return self.NEUTRON_CONSTANT * (k**2)

    def angle_to_k(self, two_theta, d_spacing):
        """Convert a two-theta angle (degrees) of a monochromator/analyzer to wavevector k."""
        theta_rad = np.radians(abs(two_theta) / 2.0)
        wavelength = 2 * d_spacing * np.sin(theta_rad)
        return 2 * np.pi / wavelength

    def set_beam_state(self, m2=None, a2=None, ki=None, kf=None, Ei=None, Ef=None):
        """
        Dynamically sets the current beam configuration (ki, kf) for tracking scans.
        Accepts angles (m2, a2), explicit wavevectors (ki, kf), or energies (Ei, Ef).
        """
        if m2 is not None:
            self.ki = self.angle_to_k(m2, self.d_m)
        elif ki is not None:
            self.ki = ki
        elif Ei is not None:
            self.ki = self.energy_to_k(Ei)
            
        if a2 is not None:
            self.kf = self.angle_to_k(a2, self.d_a)
        elif kf is not None:
            self.kf = kf
        elif Ef is not None:
            self.kf = self.energy_to_k(Ef)

    def _peak_qs_gonio(self, s1, s2, sgu, sgl, m2):
        """
        Computes the 's-frame' Q vector (3D, including any goniometer tilt)
        for a single ELASTIC alignment-peak measurement, given its motor
        readings. This is the tilt-aware generalization of the old
        in-plane-only calc_qs(s1, s2, k) helper that used to live inside
        compute_UB (which implicitly assumed sgu = sgl = 0, i.e. Qz = 0).

        m2 alone defines the wavelength/ki for this peak; the analyzer is
        assumed matched (kf = ki) since alignment peaks are measured
        elastically.
        """
        k = self.angle_to_k(m2, self.d_m)
        s1r, s2r = np.radians(s1), np.radians(s2)
        sgu_r, sgl_r = np.radians(sgu), np.radians(sgl)

        q = np.sqrt(2 * k * k - 2 * k * k * np.cos(s2r))
        theta = np.arctan2(k - k * np.cos(s2r), k * np.sin(s2r))
        omega = s1r - theta

        MatN = np.array([
            [1.0, 0.0, 0.0],
            [0.0, np.cos(sgu_r), -np.sin(sgu_r)],
            [0.0, np.sin(sgu_r), np.cos(sgu_r)],
        ])
        MatM = np.array([
            [np.cos(sgl_r), 0.0, np.sin(sgl_r)],
            [0.0, 1.0, 0.0],
            [-np.sin(sgl_r), 0.0, np.cos(sgl_r)],
        ])
        MatO = np.array([
            [np.cos(omega), -np.sin(omega), 0.0],
            [np.sin(omega), np.cos(omega), 0.0],
            [0.0, 0.0, 1.0],
        ])
        MatTemp = np.linalg.inv(MatN) @ np.linalg.inv(MatM) @ np.linalg.inv(MatO)

        Qtheta = np.array([q, 0.0, 0.0])
        Qnu = MatTemp @ Qtheta
        return self._GONIO_FRAME_FIX @ Qnu

    @staticmethod
    def _unpack_peak(peak):
        """
        Accepts a peak description either as a dict
          {'s1':.., 's2':.., 'sgu':.., 'sgl':.., 'm2':..}
        (sgu/sgl optional, default 0.0) or as a tuple/list
        (s1, s2, sgu, sgl, m2) / (s1, s2, m2) (sgu, sgl default 0.0).
        Returns (s1, s2, sgu, sgl, m2).
        """
        if isinstance(peak, dict):
            s1, s2 = peak['s1'], peak['s2']
            m2 = peak['m2']
            sgu = peak.get('sgu', 0.0)
            sgl = peak.get('sgl', 0.0)
        elif len(peak) == 5:
            s1, s2, sgu, sgl, m2 = peak
        elif len(peak) == 3:
            s1, s2, m2 = peak
            sgu, sgl = 0.0, 0.0
        else:
            raise ValueError(
                "peak must be a dict with keys s1, s2, m2 (sgu/sgl optional), "
                "or a tuple of (s1, s2, sgu, sgl, m2) / (s1, s2, m2)."
            )
        return s1, s2, sgu, sgl, m2

    def compute_UB(self, hkl1, peak1, hkl2, peak2):
        """
        Calculates the U and UB matrices from two measured alignment peaks,
        including any sample goniometer tilt (sgu, sgl) present during each
        measurement.

        Parameters
        ----------
        hkl1, hkl2 : array-like
            (H, K, L) indices of each alignment reflection.
        peak1, peak2 : dict or tuple
            Per-peak measured motor state.

            Dictionary form::

                {'s1': .., 's2': .., 'sgu': .., 'sgl': .., 'm2': ..}

            Tuple forms::

                (s1, s2, sgu, sgl, m2)
                (s1, s2, m2)

            `sgu` and `sgl` default to 0.0 when omitted. All values are in
            degrees. `m2` alone sets the wavelength for that peak
            (`ki = kf` assumed, i.e. an elastic alignment measurement); the
            two peaks may use different `m2` values, for example if the
            monochromator was retuned between scans.

        Notes
        -----
        Each peak's sgu/sgl is used as measured, so the two alignment peaks
        do NOT need to share the same tilt - if the sample was deliberately
        or accidentally retilted between measuring peak 1 and peak 2, that is
        correctly accounted for. With sgu = sgl = 0 for both peaks, this
        reproduces the original in-plane-only calculation exactly.
        """
        s1_1, s2_1, sgu1, sgl1, m2_1 = self._unpack_peak(peak1)
        s1_2, s2_2, sgu2, sgl2, m2_2 = self._unpack_peak(peak2)

        qs1 = self._peak_qs_gonio(s1_1, s2_1, sgu1, sgl1, m2_1)
        qs2 = self._peak_qs_gonio(s1_2, s2_2, sgu2, sgl2, m2_2)

        # Gram-Schmidt on the real/experimental sample frame (s-frame).
        # Now genuinely 3D: qs1, qs2 may have nonzero z-components if either
        # peak was measured with the goniometer tilted.
        # Peak 1 acts as the strict, primary trusted axis
        es1 = qs1 / np.linalg.norm(qs1)
        ns = np.cross(es1, qs2)
        es3 = ns / np.linalg.norm(ns)
        es2 = np.cross(es3, es1)
        Ts = np.column_stack((es1, es2, es3))
        
        # Gram-Schmidt on the ideal crystal Cartesian frame (c-frame)
        hc1 = self.B @ np.array(hkl1)
        hc2 = self.B @ np.array(hkl2)
        
        ec1 = hc1 / np.linalg.norm(hc1)
        nc = np.cross(ec1, hc2)
        ec3 = nc / np.linalg.norm(nc)
        ec2 = np.cross(ec3, ec1)
        Tc = np.column_stack((ec1, ec2, ec3))
        
        # Calculate final orientation metrics
        self.U = Ts @ Tc.T
        self.UB = self.U @ self.B
        
        # Initialize instrument default run state to match peak 1's elastic
        # wavelength. This is only a placeholder default - call
        # set_beam_state() afterward to set the actual ki/kf you intend to
        # run the experiment at (see module docstring for why the order
        # matters).
        k_default = self.angle_to_k(m2_1, self.d_m)
        self.ki = k_default
        self.kf = k_default

    def angles_to_hkl(self, s1, s2):
        """
        Forward Calculation: Converts current motor positions (s1, s2) 
        in degrees back to reciprocal coordinates (H, K, L).
        In-plane only (no sample tilt circles). See angles_to_hkl_gonio for
        the goniometer-aware (sgu/sgl) version.
        """
        if self.UB is None:
            raise ValueError("UB matrix must be calculated using compute_UB first.")
        if self.ki is None or self.kf is None:
            raise ValueError("Instrument state (ki, kf) must be set.")
            
        s1_r, s2_r = np.radians(s1), np.radians(s2)
        
        # Inelastic implementation mapping asymmetric vectors to sample frame
        qx = self.ki * np.cos(s1_r) - self.kf * np.cos(s2_r - s1_r)
        qy = -self.ki * np.sin(s1_r) - self.kf * np.sin(s2_r - s1_r)
        q_s = np.array([qx, qy, 0.0])
        
        hkl = np.linalg.inv(self.UB) @ q_s / (2 * np.pi)
        return hkl

    def hkl_to_angles(self, H, K, L, detector_sign=1):
        """
        Reverse Calculation: Converts a target (H, K, L) coordinate to 
        required motor angles (s1, s2) in degrees using current ki and kf.
        detector_sign = 1 for scattering to the left, -1 for scattering to the right.
        In-plane only (no sample tilt circles).
        """
        if self.UB is None:
            raise ValueError("UB matrix must be calculated using compute_UB first.")
        if self.ki is None or self.kf is None:
            raise ValueError("Instrument state (ki, kf) must be set.")
            
        # Target vector in sample coordinates
        q_s = 2 * np.pi * self.UB @ np.array([H, K, L])
        qx, qy, qz = q_s[0], q_s[1], q_s[2]
        
        # Geometry constraint check
        if abs(qz) > 1e-4:
            raise ValueError(f"Target HKL requires out-of-plane scattering (Qz={qz:.4f}). Goniometer tilt needed.")
            
        q2 = qx**2 + qy**2
        
        # Asymmetric Law of Cosines for detector arm position
        cos_s2 = (self.ki**2 + self.kf**2 - q2) / (2 * self.ki * self.kf)
        if abs(cos_s2) > 1.0:
            raise ValueError("Target Q magnitude is Kinematically unreachable with current energy states.")
            
        s2_rad = detector_sign * np.arccos(cos_s2)
        
        # Exact non-symmetric components calculation for sample table position (s1)
        A = self.ki - self.kf * np.cos(s2_rad)
        B = self.kf * np.sin(s2_rad)
        
        cos_s1 = (A * qx - B * qy) / q2
        sin_s1 = (-B * qx - A * qy) / q2
        s1_rad = np.arctan2(sin_s1, cos_s1)
        
        return np.degrees(s1_rad), np.degrees(s2_rad)

    # ------------------------------------------------------------------
    # Goniometer (sgu / sgl) angle-to-HKL conversion
    # ------------------------------------------------------------------
    #
    # These reproduce the AnglesToQhkl reference calculation, but use the
    # class's own UB (from compute_UB) instead of taking UBMat as an
    # argument, and use self.d_m / self.d_a for the monochromator/analyzer
    # d-spacings (instead of a single hard-coded PG002 d-spacing) so they
    # stay consistent with the rest of the class.
    #
    # Convention (matches AnglesToQhkl):
    #   m2 : monochromator 2-theta (deg)  -> sets ki
    #   a2 : analyzer 2-theta (deg)       -> sets kf
    #   s1 : sample table rotation (deg)
    #   s2 : sample scattering angle / detector 2-theta (deg)
    #   sgu: upper sample tilt circle (deg), 0 = flat
    #   sgl: lower sample tilt circle (deg), 0 = flat

    def _gonio_k_from_two_theta(self, two_theta_deg, d_spacing):
        """ki/kf from a FULL monochromator/analyzer two-theta angle, matching
        the angle_to_k convention used elsewhere in the class (and in
        AnglesToQhkl, where m2/a2 are likewise full two-theta angles)."""
        two_theta_rad = np.radians(two_theta_deg)
        return np.pi / np.sin(two_theta_rad / 2.0) / d_spacing

    # AnglesToQhkl's "theta-frame" (where Q sits along x when sgu=sgl=0) is
    # rotated by a fixed 90 degrees relative to the (qx, qy) lab frame used by
    # angles_to_hkl/hkl_to_angles elsewhere in this class. This constant
    # rotation reconciles the two conventions so that, with sgu = sgl = 0,
    # angles_to_hkl_gonio reproduces angles_to_hkl exactly (verified to
    # machine precision). It is a fixed change of basis, independent of
    # omega/sgu/sgl, so it is applied identically regardless of tilt.
    _GONIO_FRAME_FIX = np.array([
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    def angles_to_hkl_gonio(self, m2, s1, s2, a2, sgu=0.0, sgl=0.0):
        """
        Single-point angle -> HKL conversion including sample goniometer
        tilts (sgu, sgl), using the class's own UB matrix.

        Parameters
        ----------
        m2, s1, s2, a2, sgu, sgl : float
            Instrument motor angles in degrees (same meaning/order as
            AnglesToQhkl, minus the UBMat argument).

        Returns
        -------
        numpy.ndarray, shape (3,)
            (H, K, L)
        """
        if self.UB is None:
            raise ValueError("UB matrix must be calculated using compute_UB first.")

        d_m, d_a = self.d_m, self.d_a

        phirad = np.radians(s2)
        s1rad = np.radians(s1)
        sgu_rad = np.radians(sgu)
        sgl_rad = np.radians(sgl)

        ki = self._gonio_k_from_two_theta(m2, d_m)
        kf = self._gonio_k_from_two_theta(a2, d_a)

        q = np.sqrt(ki * ki + kf * kf - 2 * ki * kf * np.cos(phirad))

        theta_rad = np.arctan2(ki - kf * np.cos(phirad), kf * np.sin(phirad))
        omega_rad = s1rad - theta_rad

        MatN = np.array([
            [1.0, 0.0, 0.0],
            [0.0, np.cos(sgu_rad), -np.sin(sgu_rad)],
            [0.0, np.sin(sgu_rad), np.cos(sgu_rad)],
        ])
        MatM = np.array([
            [np.cos(sgl_rad), 0.0, np.sin(sgl_rad)],
            [0.0, 1.0, 0.0],
            [-np.sin(sgl_rad), 0.0, np.cos(sgl_rad)],
        ])
        MatO = np.array([
            [np.cos(omega_rad), -np.sin(omega_rad), 0.0],
            [np.sin(omega_rad), np.cos(omega_rad), 0.0],
            [0.0, 0.0, 1.0],
        ])

        MatTemp = np.linalg.inv(MatN) @ np.linalg.inv(MatM) @ np.linalg.inv(MatO)

        Qtheta = np.array([q, 0.0, 0.0])
        Qnu = MatTemp @ Qtheta
        Qnu = self._GONIO_FRAME_FIX @ Qnu

        hkl = np.linalg.inv(self.UB) @ Qnu / (2 * np.pi)
        return hkl

    def angles_to_hkl_gonio_batch(self, m2, s1, s2, a2, sgu=0.0, sgl=0.0):
        """
        Vectorized angle -> HKL conversion including sample goniometer
        tilts, for many data points at once.

        Parameters
        ----------
        m2, s1, s2, a2 : array-like, shape (N,)
            Instrument motor angles in degrees.
        sgu, sgl : array-like shape (N,) or scalar, default 0.0
            Sample tilt circles in degrees. Scalars are broadcast to all N
            points (e.g. for an in-plane scan where both tilts are zero).

        Returns
        -------
        numpy.ndarray, shape (N, 3)
            (H, K, L) for each input point.
        """
        if self.UB is None:
            raise ValueError("UB matrix must be calculated using compute_UB first.")

        m2 = np.atleast_1d(np.asarray(m2, dtype=float))
        s1 = np.atleast_1d(np.asarray(s1, dtype=float))
        s2 = np.atleast_1d(np.asarray(s2, dtype=float))
        a2 = np.atleast_1d(np.asarray(a2, dtype=float))
        N = m2.shape[0]
        sgu = np.broadcast_to(np.asarray(sgu, dtype=float), (N,))
        sgl = np.broadcast_to(np.asarray(sgl, dtype=float), (N,))

        if not (s1.shape[0] == s2.shape[0] == a2.shape[0] == N):
            raise ValueError("m2, s1, s2, a2 must all have the same length.")

        d_m, d_a = self.d_m, self.d_a

        phirad = np.radians(s2)
        s1rad = np.radians(s1)
        sgu_rad = np.radians(sgu)
        sgl_rad = np.radians(sgl)

        ki = self._gonio_k_from_two_theta(m2, d_m)
        kf = self._gonio_k_from_two_theta(a2, d_a)

        q = np.sqrt(ki * ki + kf * kf - 2 * ki * kf * np.cos(phirad))

        theta_rad = np.arctan2(ki - kf * np.cos(phirad), kf * np.sin(phirad))
        omega_rad = s1rad - theta_rad

        zeros, ones = np.zeros(N), np.ones(N)
        cos_u, sin_u = np.cos(sgu_rad), np.sin(sgu_rad)
        cos_l, sin_l = np.cos(sgl_rad), np.sin(sgl_rad)
        cos_o, sin_o = np.cos(omega_rad), np.sin(omega_rad)

        # Build (N, 3, 3) stacks of each rotation matrix
        MatN = np.stack([
            np.stack([ones, zeros, zeros], axis=-1),
            np.stack([zeros, cos_u, -sin_u], axis=-1),
            np.stack([zeros, sin_u, cos_u], axis=-1),
        ], axis=-2)

        MatM = np.stack([
            np.stack([cos_l, zeros, sin_l], axis=-1),
            np.stack([zeros, ones, zeros], axis=-1),
            np.stack([-sin_l, zeros, cos_l], axis=-1),
        ], axis=-2)

        MatO = np.stack([
            np.stack([cos_o, -sin_o, zeros], axis=-1),
            np.stack([sin_o, cos_o, zeros], axis=-1),
            np.stack([zeros, zeros, ones], axis=-1),
        ], axis=-2)

        # Batched inverse + matmul (numpy treats the last two axes as the matrix)
        MatTemp = np.linalg.inv(MatN) @ np.linalg.inv(MatM) @ np.linalg.inv(MatO)

        Qtheta = np.zeros((N, 3))
        Qtheta[:, 0] = q
        Qnu = np.einsum('nij,nj->ni', MatTemp, Qtheta)
        Qnu = np.einsum('ij,nj->ni', self._GONIO_FRAME_FIX, Qnu)

        UB_inv = np.linalg.inv(self.UB)
        hkl = np.einsum('ij,nj->ni', UB_inv, Qnu) / (2 * np.pi)
        return hkl
