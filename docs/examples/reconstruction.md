# Limited view: a planar sensor or a semicircle

A detector records an edge only if it lies on the edge's normal. A planar
sensor along one face of the image therefore misses edges that run towards it,
and no reconstruction can recover them. This example images a uniform 6.4 mm
square from one face and compares three solvers on the same measurement:
k-Wave, multiscale Gaussian beams (MSGB), and the Hybrid solver, which hands
low frequencies to k-Wave and the rest to MSGB.

Choose the aperture in one cell. The default is a planar sensor of 128
elements covering the left face. Uncomment the next line to place 128 elements
on the left half of a 6 mm ring instead.

```python
detectors = DetectorSurface.plane(
    2, axis=0, value=0.0, spacing=(1e-4,), shape=(128,), front=1
)
# detectors = DetectorSurface.arc((6.4e-3, 6.4e-3), 6e-3, np.pi / 2, 3 * np.pi / 2, 128)
```

k-Wave records the pressure, and every reconstruction starts from its sensor
data. The wave-packet transform treats the detector axis as periodic, so
`prepare_open_data` tapers the outer elements and pads the sensor data with
silent channels; MSGB and Hybrid reconstruct from the padded sensor data and
chart. k-Wave injects the time-reversed data on grid nodes, so the
semicircle's elements are moved to the nearest nodes, at most 0.061 mm.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/reconstruction/2d_limited_view.ipynb)

## Planar sensor on one face

![The k-Wave sensor data of the planar sensor, its differences from MSGB and Hybrid, and the traces at the detector where k-Wave and MSGB differ most](../assets/examples/2d_limited_view_forward.png)

![The square with the planar sensor on the left, the time reversals and adjoints of k-Wave, MSGB and Hybrid, and profiles along the dashed line](../assets/examples/2d_limited_view_reconstruction.png)

The example measures the jump each time reversal recovers across each edge of
the square. A perfect edge scores 1, and an edge seen from one side only
scores about 0.5, because half of its sound travels away from the detectors.

| Edge | k-Wave | MSGB | Hybrid |
| --- | --- | --- | --- |
| left | 0.50 | 0.47 | 0.48 |
| right | 0.43 | 0.44 | 0.46 |
| bottom | 0.02 | 0.06 | 0.02 |
| top | 0.02 | 0.04 | 0.02 |

The planar sensor lies on the normals of the left and right edges only, so the
top and bottom edges disappear. The profile along the dashed line crosses
them and shows no jump.

## Semicircle

![The k-Wave sensor data of the semicircle, its differences from MSGB and Hybrid, and the traces at the detector where k-Wave and MSGB differ most](../assets/examples/2d_limited_view_semicircle_forward.png)

![The square with the semicircle on the left, the time reversals and adjoints of k-Wave, MSGB and Hybrid, and profiles along the dashed line](../assets/examples/2d_limited_view_semicircle_reconstruction.png)

| Edge | k-Wave | MSGB | Hybrid |
| --- | --- | --- | --- |
| left | 0.52 | 0.46 | 0.51 |
| right | 0.49 | 0.43 | 0.48 |
| bottom | 0.44 | 0.29 | 0.41 |
| top | 0.44 | 0.29 | 0.42 |

The semicircle also faces the top and bottom edges and recovers most of their
jump.

## Accuracy against k-Wave

Relative L2 differences from k-Wave:

| | Planar: MSGB | Planar: Hybrid | Semicircle: MSGB | Semicircle: Hybrid |
| --- | --- | --- | --- | --- |
| Forward | 41% | 4.4% | 41% | 6.4% |
| Time reversal | 39% | 7.5% | 46% | 9.7% |
| Adjoint | 72% | 5.5% | 72% | 12% |

A uniform square has most of its energy at low frequencies, where Gaussian
beams are least accurate, so MSGB alone adds a smooth distortion. Hybrid
removes most of it. The semicircle's Hybrid differences are larger partly
because k-Wave records its off-grid elements by linear interpolation and
injects at the nearest grid nodes, while MSGB uses the exact element
positions. 

```python
--8<-- "examples/reconstruction/2d_limited_view.py"
```
