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

# Target pulse / beam dimensions (mm)
PULSE_LEN = 0.89    # Axial pulse length (mm)
BEAM_W = 1.66       # Lateral beam width / FWHM (mm)


LAM_Z = 1e3 * C / (2 * F0)   # 0.154 mm
DYN_RANGE_DB = 40.0
