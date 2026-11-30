# Limited view with a planar sensor or a semicircle

[Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/reconstruction/2d_limited_view.ipynb) · [View Python script](https://github.com/elma16/beamax/blob/v0.4.0/examples/reconstruction/2d_limited_view.py)

Compare k-Wave, MSGB and Hybrid reconstructions of a square from the same
k-Wave recording for each aperture. Hybrid uses k-Wave for the low frequencies
and MSGB for the high frequencies. To run locally, install `beamax[kwave,viz-mpl]`.

The planar sensor barely recovers the top and bottom edges. The semicircle
recovers much of both.

| Planar sensor | Semicircle |
| --- | --- |
| [![Reconstruction comparison from a planar sensor](../assets/examples/2d_limited_view_reconstruction.png)](../assets/examples/2d_limited_view_reconstruction.png) | [![Reconstruction comparison from a semicircle](../assets/examples/2d_limited_view_semicircle_reconstruction.png)](../assets/examples/2d_limited_view_semicircle_reconstruction.png) |

For each aperture, a least-squares fit of the k-Wave adjoint to the known
initial pressure gives one scale. The plots and relative L2 differences use
that same scale for all three adjoints.

To switch from the planar array to the semicircle, uncomment the last line in
the aperture cell.

```python
detectors = DetectorSurface.plane(
    2, axis=0, value=0.0, spacing=(1e-4,), shape=(128,), front=1
)
# detectors = DetectorSurface.arc((6.4e-3, 6.4e-3), 6e-3, np.pi / 2, 3 * np.pi / 2, 128)
```

`prepare_open_data` tapers and pads the traces before the periodic wave-packet
transform. Run the notebook with each aperture to compare forward traces and
relative L2 differences from k-Wave.
