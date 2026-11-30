# Rays and autodiff

## 2D ray bending

[Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/rays/2d_ray_bending.ipynb) · [View Python script](https://github.com/elma16/beamax/blob/v0.4.0/examples/rays/2d_ray_bending.py)

Use `solve_ODE_base` to trace 60 parallel rays through a sound-speed lens and
measure how their directions change. Requires `beamax[viz-mpl]`.

```python
xt, pt, _, _ = gb_solvers.solve_ODE_base(
    x0, p0, m0, a0, mode, ts, speed_field, 0.0, solver_config
)
```

![Sixty rays bending through a smooth sound-speed lens](../assets/examples/2d_ray_bending.png)

## 2D rays autodiff

[Open in Colab](https://colab.research.google.com/github/elma16/beamax/blob/v0.4.0/examples/rays/2d_rays_autodiff.ipynb) · [View Python script](https://github.com/elma16/beamax/blob/v0.4.0/examples/rays/2d_rays_autodiff.py)

Differentiate through the ray solver with `jax.value_and_grad` to optimise
a neural sound-speed field for a chosen focal point. Requires
`beamax[viz-mpl,autodiff]`.

![Rays through the initial and the optimised sound-speed fields, converging on the focus](../assets/examples/2d_rays_autodiff.png)
