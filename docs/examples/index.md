# Examples

Each example is a script split into cells. Open it as a notebook in Colab, or
run the cells one at a time in an editor that understands `# %%` markers. Change
the phantom, the detectors or the number of beams and rerun from that cell.

| Example | What you will see | Notebook |
| --- | --- | --- |
| [Quickstart](quickstart.md) | A low- and a high-frequency wave packet imaged with a ring of 256 detectors, comparing the sensor data, time reversals and adjoints of k-Wave and MSGB. | [Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/quickstart/2d_ring_quickstart.ipynb) |
| [Limited view](reconstruction.md) | A square reconstructed from a planar sensor on one face or a semicircle, with k-Wave, MSGB and the Hybrid solver side by side. | [Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/reconstruction/2d_limited_view.ipynb) |

The examples use double precision. MSGB runs on the selected JAX device and
the Python k-Wave backend runs on the CPU. Each example displays its plot in a
notebook and saves a PNG under `plots/`.

To run the scripts locally, install the example dependencies from the checkout.

```sh
python -m pip install -e ".[kwave,viz-mpl]"
python examples/quickstart/2d_ring_quickstart.py
```

For other detector shapes, the [detector surface guide](../api/surfaces.md)
explains how to order measured traces and reconstruct a region of interest.
To run your own low-frequency solver in the Hybrid solver, see the
[hybrid backend guide](../guides/custom-low-frequency-solvers.md).
