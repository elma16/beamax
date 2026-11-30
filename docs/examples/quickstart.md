# Quickstart: a ring of detectors

Simulate photoacoustic measurements and reconstruct the initial pressure with
multiscale Gaussian beams (MSGB). The example needs only Beamax and Matplotlib,
and runs on a CPU in under a minute.

1. A 12.8 mm square of water holds two wave packets: a coarse one with a
   1.0 mm wavelength and a fine one with a 0.55 mm wavelength.
2. A ring of 256 detectors records the pressure for 8.8 µs.
3. `MSGBSolver.forward` decomposes the initial pressure into wave packets and
   propagates the strongest 2,048 as Gaussian beams to the detectors.
4. `time_reversal` and `adjoint` send the record back into the domain.
5. `eval_points` reconstructs a region of interest at a lower cost.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/quickstart/2d_ring_quickstart.ipynb)

The top row shows the initial pressure inside the ring and the recorded
pressure against detector angle and time. The middle and bottom rows show the
time reversal and the adjoint. On the left are the trace at the marked
detector and the time-reversal profile along the dashed line.

![Initial pressure in the ring, the recorded pressure, the time reversal and the adjoint, with the trace at one detector and a profile through both packets](../assets/examples/2d_ring_quickstart.png)

Projected onto each packet, the time reversal recovers 0.94 of the coarse
packet and 0.97 of the fine one, where 1 is a perfect reconstruction. The
relative L2 error inside the ring is 23%. Most of it is a faint background and
a slight distortion, larger for the coarse packet, because Gaussian beams are a
high-frequency approximation. The [limited-view example](reconstruction.md)
shows how the Hybrid solver hands low frequencies to k-Wave. The adjoint has
the same shape but different units: it is the transpose of the forward map,
used to compute gradients in iterative reconstruction.

## Wave-packet coefficients

The example also plots where the energy sits in each wave-packet transform.
The first plate shows the coefficients of the initial pressure and the error
of keeping only the 2,048 largest packets.

![Sound speed, initial pressure, the logarithm of its wave-packet coefficients, and the error of the 2,048-packet approximation](../assets/examples/2d_ring_quickstart_forward_setup.png)

The second shows the recorded pressure and its coefficients. Sound reaching
the ring travels no faster than the speed of sound, so the coefficients lie
inside the dashed cone.

![Sound speed, initial pressure, the recorded pressure against time and angle, and the logarithm of its wave-packet coefficients with the light cone](../assets/examples/2d_ring_quickstart_inverse_setup.png)

```python
--8<-- "examples/quickstart/2d_ring_quickstart.py"
```
