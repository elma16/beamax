# Single Gaussian beam absorption

[Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/single-gaussian-beam/single_gaussian_beam_absorption.ipynb) · [View Python script](https://github.com/elma16/beamax/blob/v0.4.0/examples/single-gaussian-beam/single_gaussian_beam_absorption.py)

Compare a lossless and a damped 1D beam with k-Wave. The example sets
`lam=5.0` in `compute_gaussian_beam_real` and converts it to k-Wave's
absorption coefficient. Requires `beamax[kwave,viz-mpl]`.

```python
u_loss = msgb_real_beam(domain, ts, lam=0.0)
u_abs = msgb_real_beam(domain, ts, lam=5.0)
alpha_db = lam_to_alpha_db_per_cm(5.0, c0)
```

![Absorbing k-Wave and MSGB fields in space and time, their difference, the maximum amplitude over time and the final snapshots](../assets/examples/single_gaussian_beam_absorption.png)
