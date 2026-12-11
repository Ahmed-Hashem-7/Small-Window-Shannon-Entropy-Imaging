"""Shared simulation constants and grid geometry for all project modules."""

# Acoustic & transducer parameters
C = 1540.0          # Speed of sound (m/s)
FS = 50e6           # RF sampling frequency (Hz)
F0 = 5e6            # Centre frequency (Hz)

# Spatial grid spacing & phantom dimensions
DZ = 1e3 * C / (2 * FS)  # 0.0154 mm axial sample spacing
DX = 0.1                 # 0.1 mm lateral sample spacing
SIZE = 30.0              # 30.0 x 30.0 mm phantom size

# Grid dimensions: arrays are shaped (NZ, NX)
NZ = 1948
NX = 300

# Pulse / beam dimensions (mm)
# PULSE_LEN is the TOTAL pulse length of the paper (0.89 mm). It is used ONLY as the
# entropy window unit (SL = 1 -> 0.89 mm side). It is NOT the width of the pulse envelope.
PULSE_LEN = 0.89
# ENV_FWHM is the axial FWHM of the Gaussian pulse envelope used to build the PSF.
# An 80 % bandwidth pulse at 5 MHz is about 0.17 mm; 0.30 mm matched the paper's entropy
# values and trends best in tests. Change it here to tune the simulation.
ENV_FWHM = 0.30
BEAM_W = 1.66       # Lateral beam width / FWHM (mm)

# Histogram bins for the entropy estimate (the paper does not state it; 52-64 gives
# paper-level values, 56 is used as the default).
N_BINS = 56


LAM_Z = 1e3 * C / (2 * F0)   # 0.154 mm carrier period along depth (round trip)
DYN_RANGE_DB = 40.0
