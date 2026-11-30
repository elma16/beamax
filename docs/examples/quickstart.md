# Ring detector quickstart

[Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/quickstart/2d_ring_quickstart.ipynb) · [View Python script](https://github.com/elma16/beamax/blob/v0.4.0/examples/quickstart/2d_ring_quickstart.py)

Record two wave packets on a ring of 256 detectors and reconstruct the initial
pressure with k-Wave and multiscale Gaussian beams (MSGB). To run locally,
install `beamax[kwave,viz-mpl]`.

With the grid and transforms set up in the notebook, reuse the same detector
surface and time samples for all three MSGB calls.

```python
pressure = msgb.forward(p0, domain, detectors=ring, ts=ts, wpt=image_wpt)
inverse = dict(detectors=ring, ts=ts, data_wpt=data_wpt)
tr = msgb.time_reversal(pressure, domain, **inverse)
adj = msgb.adjoint(pressure, domain, **inverse)
```

![Initial pressure and reconstructions by k-Wave and MSGB, with a profile through the high-frequency packet](../assets/examples/2d_ring_quickstart_reconstruction.png)

MSGB recovers the high-frequency packet and distorts the low-frequency one.
k-Wave recovers roughly 44% of the high-frequency packet amplitude by time
reversal and roughly 100% with the scaled adjoint in this example. Both
displayed adjoints use the scale that best fits the k-Wave adjoint to the
initial pressure.

The forward comparison uses the same snapped grid nodes for both solvers.
MSGB reconstructs from a separate recording at the exact ring positions.
The notebook shows the sensor traces, packet recovery scores and coefficient
plots. For reconstructing a smaller region, see [detector surfaces](../api/surfaces.md#ring-time-reversal-and-a-region-of-interest).
