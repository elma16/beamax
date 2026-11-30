"""Cross-method consistency tests for MSGB forward, TR, and adjoint.

Tiny grids exercise all/scan/Pallas and real/complex aggregation while checking
batching, shape, and sign consistency.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamax import geometry, utils
from beamax.decomposition import DyadicDecomposition
from beamax.gb import gb_solvers
from beamax.solvers.msgb_solvers.msgb_solver import MSGBSolver
from beamax.transforms import MSWPT, compute_frames


jax.config.update("jax_enable_x64", True)


def _make_test_signal_2d(dyadic, wpt, *, box_indices=(34, 6), k_values=None):
    """Build a sparse 2D signal from MSWPT frames (matches test_fwd_solver helper)."""
    if k_values is None:
        k_values = (jnp.array([10, 20]), jnp.array([8, 3]))
    KXY = dyadic.fourier_meshgrid
    signal = 0
    for box_idx, k in zip(box_indices, k_values):
        frame_ft = compute_frames(dyadic, box_idx, k, KXY, wpt.redundancy, "none")
        signal += utils.unitary_ifft(frame_ft)
    return signal / jnp.max(jnp.abs(signal))


def _solver(sum_method, *, batch_size=64, experimental_config=None):
    return MSGBSolver(
        thr=200,
        thr_strat="top_n",
        batch_size=batch_size,
        input_type="spatial",
        ode_solver=gb_solvers.solve_ODE_base,
        tr_ode_solver=gb_solvers.solve_ODE_batch_t,
        sum_method=sum_method,
        experimental_config=experimental_config,
    )


class TestForwardAggregationConsistency:
    """All forward `sum_method` variants must agree on small 1D and 2D problems.

    Summation does not depend on how the beams are integrated, so the
    closed-form homogeneous integrator keeps compilation short.
    """

    @pytest.mark.parametrize(
        ("ndim", "periodic", "use_complex", "methods"),
        [
            pytest.param(
                1,
                True,
                False,
                ("all_real", "scan_real", "pallas_real"),
                id="1d-periodic-real",
            ),
            pytest.param(
                1, False, True, ("all_complex", "scan_complex"), id="1d-open-complex"
            ),
            pytest.param(
                2, True, False, ("all_real", "scan_real"), id="2d-periodic-real"
            ),
        ],
    )
    def test_all_methods_match(self, ndim, periodic, use_complex, methods):
        n = (128,) if ndim == 1 else (64, 64)
        domain = geometry.Domain(
            N=n, dx=(1e-4,) * ndim, c=1500.0, periodic=(periodic,) * ndim
        )
        dyadic = DyadicDecomposition(
            num_levels=2, N=n, num_boxes_levels=(4, 8), box_aspect_ratio=(1,) * ndim
        )
        wpt = MSWPT(dyadic, redundancy=2, windowing="rectangular")
        signal = (
            dict(box_indices=(9, 6), k_values=(jnp.array([10]), jnp.array([8])))
            if ndim == 1
            else {}
        )
        p0 = _make_test_signal_2d(dyadic, wpt, **signal)
        if not use_complex:
            p0 = p0.real
        sensors = geometry.Sensor(binary_mask=jnp.ones(n), domain=domain)
        ts = jnp.array([0.0])

        results = []
        for method in methods:
            solver = MSGBSolver(
                thr=100,
                thr_strat="top_n",
                batch_size=26,
                input_type="spatial",
                ode_solver=gb_solvers.solve_hom_diag,
                sum_method=method,
            )
            results.append(np.asarray(solver.forward(p0, domain, sensors, ts, wpt)))

        for method, result in zip(methods[1:], results[1:]):
            diff = np.max(np.abs(results[0] - result))
            assert diff < 1e-12, (
                f"forward {ndim}D: method {method!r} differs from {methods[0]!r} "
                f"by max abs diff {diff:.3e}"
            )


def _build_data_domain(domain, ts, *, over_resolve=2):
    """Build a frequency-cropped (Nt', Ns) data domain and matching MSWPT.

    Mirrors what `examples/.../2d_time_reversal_and_adjoint.py` does. Kept here
    so the consistency test is self-contained.
    """
    nt_cropped = over_resolve * domain.N[0]
    if domain.ndim == 1:
        nt_data = nt_cropped
        domain_data = geometry.Domain(
            N=(nt_data,),
            dx=(float((ts[-1] - ts[0]) / (nt_data - 1)),),
            c=domain.c,
            periodic=(False,),
            cfl=domain.cfl,
        )
        dyadic = DyadicDecomposition(
            num_levels=2,
            N=(nt_data,),
            num_boxes_levels=(4, 8),
            box_aspect_ratio=(1,),
        )
    else:
        nt_data = nt_cropped
        ns = domain.N[1]
        domain_data = geometry.Domain(
            N=(nt_data, ns),
            dx=(float((ts[-1] - ts[0]) / (nt_data - 1)), float(domain.dx[1])),
            c=domain.c,
            periodic=(False, False),
            cfl=domain.cfl,
        )
        n_min = min(nt_data, ns)
        box_aspect = (nt_data // n_min, ns // n_min)
        dyadic = DyadicDecomposition(
            num_levels=2,
            N=(nt_data, ns),
            num_boxes_levels=(4, 8),
            box_aspect_ratio=box_aspect,
        )
    wpt = MSWPT(dyadic, redundancy=2, windowing="rectangular_mirror")
    return domain_data, wpt


def _synth_sensor_data(domain, ts, *, key_seed=0):
    """Create a synthetic record for solver-agreement tests."""
    key = jax.random.PRNGKey(key_seed)
    nt_data = 2 * domain.N[0]
    if domain.ndim == 1:
        return jax.random.normal(key, (nt_data,)) * 0.01
    return jax.random.normal(key, (nt_data, domain.N[1])) * 0.01


class TestTimeReversalAggregationConsistency:
    """TR sum_method variants must agree on tiny 1D + 2D problems."""

    def test_1d_all_methods_match(self):
        n = (64,)
        domain = geometry.Domain(
            N=n,
            dx=(1.0 / n[0],),
            c=lambda x: 1.0 + 0.0 * x[..., 0],
            cfl=0.3,
            periodic=(False,),
        )
        ts = domain.generate_time_domain()
        data_domain, data_wpt = _build_data_domain(domain, ts)
        sensor_mask = jnp.zeros(n).at[0].set(1.0)
        sources = geometry.Sensor(domain=domain, binary_mask=sensor_mask)
        eval_sensors = geometry.Sensor(domain=domain, binary_mask=jnp.ones(n))

        data = _synth_sensor_data(domain, ts)

        methods = ["all_real", "scan_real", "pallas_real"]
        results = []
        for sm in methods:
            out = _solver(sm, batch_size=16).time_reversal(
                data=data,
                domain=domain,
                sensors=eval_sensors,
                sources=sources,
                ts=ts,
                data_domain=data_domain,
                data_wpt=data_wpt,
            )
            results.append(np.asarray(out))

        for i, sm in enumerate(methods[1:], 1):
            diff = np.max(np.abs(results[0] - results[i]))
            assert diff < 1e-8, (
                f"TR 1D: {sm!r} differs from all_real by max abs diff {diff:.3e}"
            )

    def test_2d_all_methods_match(self):
        n = (32, 32)
        domain = geometry.Domain(
            N=n,
            dx=(1e-4, 1e-4),
            c=lambda x: 1500.0 + 0.0 * x[..., 0],
            cfl=0.3,
            periodic=(False, False),
        )
        ts = domain.generate_time_domain()
        data_domain, data_wpt = _build_data_domain(domain, ts)
        sensor_mask = jnp.zeros(n).at[0, :].set(1.0)
        sources = geometry.Sensor(domain=domain, binary_mask=sensor_mask)
        eval_sensors = geometry.Sensor(domain=domain, binary_mask=jnp.ones(n))

        data = _synth_sensor_data(domain, ts)

        results = []
        methods = ["all_real", "scan_real"]
        for sm in methods:
            out = _solver(sm, batch_size=8).time_reversal(
                data=data,
                domain=domain,
                sensors=eval_sensors,
                sources=sources,
                ts=ts,
                data_domain=data_domain,
                data_wpt=data_wpt,
            )
            results.append(np.asarray(out))

        assert results[0].size == n[0] * n[1]
        assert np.all(np.isfinite(results[0]))
        for i, sm in enumerate(methods[1:], 1):
            diff = np.max(np.abs(results[0] - results[i]))
            assert diff < 1e-8, (
                f"TR 2D: {sm!r} differs from all_real by max abs diff {diff:.3e}"
            )


class TestAdjointAggregationConsistency:
    """Adjoint sum_method variants must agree on a tiny 2D problem."""

    def test_2d_all_methods_match(self):
        n = (32, 32)
        domain = geometry.Domain(
            N=n,
            dx=(1e-4, 1e-4),
            c=lambda x: 1500.0 + 0.0 * x[..., 0],
            cfl=0.3,
            periodic=(False, False),
        )
        ts = domain.generate_time_domain()
        data_domain, data_wpt = _build_data_domain(domain, ts)
        sensor_mask = jnp.zeros(n).at[0, :].set(1.0)
        sources = geometry.Sensor(domain=domain, binary_mask=sensor_mask)
        eval_sensors = geometry.Sensor(domain=domain, binary_mask=jnp.ones(n))

        data = _synth_sensor_data(domain, ts)

        results = []
        methods = ["all_real", "scan_real"]
        for sm in methods:
            out = _solver(sm, batch_size=8).adjoint(
                data=data,
                domain=domain,
                sensors=eval_sensors,
                sources=sources,
                ts=ts,
                data_domain=data_domain,
                data_wpt=data_wpt,
                window=jnp.ones(data.shape[0]),
            )
            results.append(np.asarray(out))

        assert results[0].size == n[0] * n[1]
        assert np.all(np.isfinite(results[0]))
        for i, sm in enumerate(methods[1:], 1):
            diff = np.max(np.abs(results[0] - results[i]))
            assert diff < 1e-8, (
                f"adjoint 2D: {sm!r} differs from all_real by max abs diff {diff:.3e}"
            )
