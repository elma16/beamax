# Quickstart: a ring of detectors

Simulate photoacoustic measurements with k-Wave and multiscale Gaussian beams
(MSGB), and reconstruct the initial pressure by time reversal and the adjoint.
The example needs `beamax[kwave,viz-mpl]` and runs on a CPU in under a minute.

1. A 12.8 mm square of water holds two wave packets inside a ring of radius
   6 mm. The low-frequency packet has a 2 mm wavelength and sits at the
   centre. The high-frequency packet has a 0.25 mm wavelength, 2.5 grid points
   per wavelength. On and outside the ring, the initial pressure is below
   2 × 10⁻⁴ of its peak.
2. 256 detectors record the pressure for 8.8 µs. k-Wave records at the grid
   nodes nearest the detectors, at most 0.06 mm away. MSGB records at the same
   nodes, so the two solvers' sensor data can be compared.
3. `MSGBSolver.forward` decomposes the initial pressure into wave packets and
   propagates the strongest 2,048 as Gaussian beams to the detectors.
4. Each solver reconstructs its own sensor data by `time_reversal` and
   `adjoint`. MSGB reconstructs from sensor data taken at the exact ring
   positions.
5. `eval_points` reconstructs a region of interest at a lower cost.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/quickstart/2d_ring_quickstart.ipynb)

## Sensor data

![The k-Wave sensor data against detector and time, its difference from MSGB, and both traces at the detector where they differ most](../assets/examples/2d_ring_quickstart_forward.png)

The MSGB and k-Wave sensor data differ by 7.4% in relative L2. The trace
below is at the detector where they differ most, on the side of the
low-frequency packet. There MSGB records a small signal before sound from the
packets arrives.

## Reconstructions

![The initial pressure, the time reversals and adjoints of k-Wave and MSGB, and profiles along the dashed line through the high-frequency packet](../assets/examples/2d_ring_quickstart_reconstruction.png)

Every panel shares one colour scale. The adjoint has different units from the
initial pressure: it is the transpose of the forward map, used to compute
gradients in iterative reconstruction. Both adjoints are scaled by the single
factor that best fits the k-Wave adjoint to the initial pressure. The example
projects each reconstruction onto each packet, where 1 is perfect recovery,
and measures the relative L2 error within 5.5 mm of the centre.

| | Low-frequency packet | High-frequency packet | Error |
| --- | --- | --- | --- |
| k-Wave time reversal | 1.00 | 0.44 | 28.5% |
| MSGB time reversal | 1.07 | 1.00 | 37.3% |
| k-Wave adjoint | 0.93 | 1.00 | 18.7% |
| MSGB adjoint | 0.99 | 1.01 | 34.4% |

MSGB recovers the high-frequency packet and distorts the low-frequency one,
because Gaussian beams are a high-frequency approximation. More beams do not
help: the time-reversal error stays at 37% from 2,048 to 32,768 beams. The
[limited-view example](reconstruction.md) shows how the Hybrid solver hands
low frequencies to k-Wave.

k-Wave's time reversal imposes the sensor data as a Dirichlet condition on
the detector nodes, which is only first-order accurate in the grid spacing.
At 2.5 grid points per wavelength it recovers less than half of the
high-frequency packet. The k-Wave adjoint injects the sensor data as a source
and recovers all of it.

MSGB does not reconstruct the k-Wave sensor data. k-Wave records off the grid
by linear interpolation, which damps a wave with 2.5 grid points per
wavelength: from the interpolated sensor data, MSGB recovers only 0.56 of the
high-frequency packet.

## Wave-packet coefficients

The example also plots where the energy sits in each wave-packet transform.
The first plate shows the coefficients of the initial pressure and the error
of keeping only the 2,048 largest packets.

![Sound speed, initial pressure, the logarithm of its wave-packet coefficients, and the error of the 2,048-packet approximation](../assets/examples/2d_ring_quickstart_forward_setup.png)

The second shows the MSGB sensor data at the ring and its coefficients. Sound
reaching the ring travels no faster than the speed of sound, so the
coefficients lie inside the dashed cone.

![Sound speed, initial pressure, the MSGB sensor data against time and angle, and the logarithm of its wave-packet coefficients with the light cone](../assets/examples/2d_ring_quickstart_inverse_setup.png)

```python
--8<-- "examples/quickstart/2d_ring_quickstart.py"
```
