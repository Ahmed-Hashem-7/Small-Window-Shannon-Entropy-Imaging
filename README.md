# Small-Window Shannon Entropy Imaging

Python reproduction of Tsui P-H et al., *"Small-window parametric imaging based on information entropy for ultrasound tissue characterization"*, Scientific Reports 7:41004 (2017).

Shannon entropy of the backscattered RF signal is computed in a sliding window only one pulse length wide (SL = 1). We test the paper's claims with two simulators.

## The two simulators

| | Simulator 1 (`psf_rf.py`) | Simulator 2 (`usim.py`) |
|---|---|---|
| Reproduces | the paper's computer simulations (Types I–III, Figs. 1–6) | the paper's phantom experiments (Types A–D, Figs. 7–10) |
| Model | RF = phantom ⊛ PSF (2-D convolution), 5 MHz, 50 MHz sampling | 128-element linear array, 0.30 mm pitch, 6 MHz (5–8 MHz), 75 % bandwidth, 40 MHz sampling |
| Transmit | none (the paper's model) | **focused** (f/2, focus 10/20/30 mm) or **steered plane waves** (7 angles, −10°…+10°, coherent compounding) |
| Propagation | none | element directivity, spreading, frequency-dependent **attenuation** (dB/cm/MHz) |
| Receive | none | **delay-and-sum beamforming**, dynamic receive focus (f/1.5), Hann apodization |

Simulator 2 computes full synthetic-aperture data in the frequency domain and builds any transmit from it. Its focused beam matches PyMUST (MUST toolbox) `pfield` with field correlation r = 0.998 and the same 1.00 mm focal width.

## Run

```bash
pip install -r requirements.txt
python -m unittest test_entropy                          # 11 tests
python run_all.py                                        # simulator 1: experiments E1-E4
python phantom_experiments.py --seeds 5 --workers 6      # simulator 2: 90 simulations (~1 h on 6 cores)
python phantom_analysis.py                               # statistics + figures/phantom/*.png
```

The simulations are deterministic (fixed seeds), so repeated runs give identical numbers.

## Results (SL = 1, mean of 5 phantoms)

**Simulator 1 vs paper (simulations):**
- Correlation with the paper's values is r = 0.975 (Type I) and r = 0.994 (Type II).
- Mean error is 0.107 bits (≈ 2 %), a constant offset from the unreported histogram bin count.
- The boundary artifact at SL = 1 is 3.3× weaker than at SL = 4.

**Simulator 2 vs paper (phantoms)** (`results_phantom_summary.json`):

| Test | Paper | Ours |
|---|---|---|
| A: scatterer density 2 → 16 /mm² | 4.41 → 5.00 | 4.19 → 5.20 (Spearman ρ = +0.96) |
| B: glass beads 0 → 0.3 g | 5.12 → 4.92 | 5.33 → 5.01 (ρ = −0.88) |
| C: attenuation 0.3 → 1.2 dB/cm/MHz | entropy slope ≈ 0 | echo −0.28 → −0.94 dB/mm, entropy ≤ 0.005 bits/mm |
| D: mass in vs out of transmit focus | 4.69 → 4.91 (p < 0.05) | 5.06 → 5.16 (p = 0.004) |
| D: frequency 5 → 8 MHz | no significant change | 5.22 → 4.83 (p < 0.001), from the smaller resolution cell |
| Steering (extra) | — | SL = 1 ring ≈ 2.7× weaker than SL = 4 for both focused and plane-wave imaging |

## Files

| File | Role |
|---|---|
| `config.py`, `phantoms.py`, `psf_rf.py` | simulator 1 |
| `entropy.py` | sliding-window Shannon entropy (works with both simulators) |
| `experiments.py`, `run_all.py` | simulator 1 experiments |
| `usim.py` | simulator 2: probe, STA simulation, focusing, plane-wave steering, DAS, B-mode |
| `phantom_experiments.py`, `phantom_analysis.py` | simulator 2 experiments, statistics and figures |
| `results_phantom.json`, `results_phantom_summary.json` | simulator 2 results |
| `test_entropy.py` | unit tests |
