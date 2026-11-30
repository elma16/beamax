# Examples

Start with the [ring quickstart](quickstart/2d_ring_quickstart.ipynb): simulate
photoacoustic data on a ring of detectors and reconstruct it by time reversal
and the adjoint. Each example is split into cells, so you can change the
phantom, the detectors or the beam budget and rerun from that cell.

## Gallery

### Quickstart

- [`2d_ring_quickstart.py`](quickstart/2d_ring_quickstart.py) — Simulate ring photoacoustic data with k-Wave and MSGB, and reconstruct it using time reversal and the adjoint. _(requires `beamax[kwave,viz-mpl]`; excluded from default smoke)_ [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/quickstart/2d_ring_quickstart.ipynb)

### Reconstruction

- [`2d_limited_view.py`](reconstruction/2d_limited_view.py) — Compare k-Wave, MSGB and Hybrid reconstructions of a square from one face or a semicircle. _(requires `beamax[kwave,viz-mpl]`; excluded from default smoke)_ [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/reconstruction/2d_limited_view.ipynb)

### Rays and autodiff

- [`2d_ray_bending.py`](rays/2d_ray_bending.py) — Trace 2D rays through a smooth field with $G(\mathbf{x},\mathbf{p})=c(\mathbf{x})|\mathbf{p}|$. _(requires `beamax[viz-mpl]`; excluded from default smoke)_ [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/rays/2d_ray_bending.ipynb)
- [`2d_rays_autodiff.py`](rays/2d_rays_autodiff.py) — Optimise a neural sound-speed field through the Gaussian beam ray ODE. _(requires `beamax[viz-mpl,autodiff]`; excluded from default smoke)_ [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/rays/2d_rays_autodiff.ipynb)

### Single Gaussian beam diagnostics

- [`single_gaussian_beam_absorption.py`](single-gaussian-beam/single_gaussian_beam_absorption.py) — Compare lossless and absorbing Gaussian beams with k-Wave. _(requires `beamax[kwave,viz-mpl]`; excluded from default smoke)_ [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/single-gaussian-beam/single_gaussian_beam_absorption.ipynb)

## Smoke testing

Examples marked `Example smoke: false` are skipped by default. To include them:

```bash
python tools/run_examples.py --directory examples --include-optional --silent-figures
```
