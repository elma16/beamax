# Examples

Run the examples locally or open the notebooks in Colab.

| Example | What you will see | Notebook |
| --- | --- | --- |
| [Quickstart](quickstart.md) | Simulate ring measurements and reconstruct the initial pressure. | [Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/quickstart/2d_ring_quickstart.ipynb) |
| [Limited view](reconstruction.md) | See which edges a planar array and a semicircle recover. | [Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/reconstruction/2d_limited_view.ipynb) |
| [Ray bending](rays.md#2d-ray-bending) | Follow rays through a sound-speed lens. | [Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/rays/2d_ray_bending.ipynb) |
| [Ray autodiff](rays.md#2d-rays-autodiff) | Optimise sound speed to focus a set of rays. | [Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/rays/2d_rays_autodiff.ipynb) |
| [Gaussian beam absorption](single-gaussian-beam.md) | Compare a damped beam with k-Wave. | [Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/single-gaussian-beam/single_gaussian_beam_absorption.ipynb) |

To run the Quickstart script from a local checkout, install the example extras.

```sh
python -m pip install -e ".[kwave,viz-mpl]"
python examples/quickstart/2d_ring_quickstart.py
```
