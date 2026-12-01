from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamax import Domain, DyadicDecomposition, MSWPT
from beamax.gb.gb_solvers import solve_hom_diag, solve_hom_TR
from beamax.solvers import MSGBSolver
from beamax.surfaces import (
    DetectorSurface,
    match_packets,
    reduced_hessian,
    ring_adjoint,
    ring_dirichlet_from_source,
    surface_time_reversal,
)


def test_mask_permutation_and_duplicate_grid_cells():
    domain = Domain((128, 128), (1e-4,) * 2, (False,) * 2)
    sparse = DetectorSurface.circle((6.4e-3, 6.4e-3), 6e-3, 32)
    positions = np.asarray(sparse.positions())
    cells = np.rint(positions / np.asarray(domain.dx)).astype(int)
    field = np.arange(np.prod(domain.N)).reshape(domain.N)
    data = field[np.asarray(sparse.to_sensor(domain).binary_mask, bool)]
    np.testing.assert_array_equal(
        data[sparse.mask_to_chart(domain)], field[tuple(cells.T)]
    )
    dense = DetectorSurface.circle((6.4e-3, 6.4e-3), 6e-3, 512)
    with pytest.raises(ValueError, match="distinct"):
        dense.to_sensor(domain)


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
def test_exact_mask_orders_a_translated_ring_and_square_traces(x64):
    with jax.enable_x64(x64):
        domain = Domain((14, 11), (0.1, 0.2), (False, False))
        ring = DetectorSurface.circle((0.7, 1.0), 0.4, 4)
        mapping = ring.to_mask(domain)
        chart_cells = np.array([[11, 5], [7, 7], [3, 5], [7, 3]])
        expected_mask = np.zeros(domain.N, dtype=bool)
        expected_mask[tuple(chart_cells.T)] = True
        assert mapping.binary_mask.dtype == bool
        np.testing.assert_array_equal(mapping.binary_mask, expected_mask)
        np.testing.assert_array_equal(
            mapping.realized_positions, domain.grid[tuple(chart_cells.T)]
        )
        np.testing.assert_array_equal(mapping.mask_to_chart, [3, 2, 0, 1])
        np.testing.assert_array_equal(mapping.chart_to_mask, [2, 3, 1, 0])

        # Each value identifies both its time row and its physical receiver.
        field = np.arange(np.prod(domain.N)).reshape(domain.N)
        times = 1000 * np.arange(4)[:, None]
        mask_traces = times + field[expected_mask]
        chart_traces = times + field[tuple(chart_cells.T)]
        np.testing.assert_array_equal(
            mask_traces[:, mapping.mask_to_chart], chart_traces
        )
        np.testing.assert_array_equal(
            chart_traces[:, mapping.chart_to_mask], mask_traces
        )


def test_mask_flattens_two_patch_axes_in_chart_order():
    domain = Domain((7, 6, 3), (0.5, 0.25, 0.5), (False,) * 3)
    patch = DetectorSurface.parametric(
        lambda t: jnp.array([2 - t[1], 0.5 + t[0], 0.5]),
        3,
        (0.0, 0.0),
        (0.25, 0.5),
        (2, 3),
        front_vector=(0, 0, 1),
    )
    mapping = patch.to_mask(domain)
    np.testing.assert_array_equal(mapping.mask_to_chart, [4, 2, 0, 5, 3, 1])
    np.testing.assert_array_equal(mapping.realized_positions, patch.positions())
    np.testing.assert_array_equal(
        mapping.realized_positions[mapping.chart_to_mask],
        domain.grid[mapping.binary_mask],
    )


def test_off_grid_ring_requires_snapping_and_reports_realized_nodes():
    domain = Domain((16, 16), (0.125, 0.125), (False, False))
    ring = DetectorSurface.circle((1.025, 0.85), 0.5, 4)
    with pytest.raises(ValueError, match="off-grid"):
        ring.to_mask(domain)
    with pytest.raises(TypeError, match="boolean"):
        ring.to_mask(domain, snap="false")
    mapping = ring.to_mask(domain, snap=True)
    expected = [[1.5, 0.875], [1.0, 1.375], [0.5, 0.875], [1.0, 0.375]]
    np.testing.assert_array_equal(mapping.realized_positions, expected)
    np.testing.assert_allclose(ring.positions(), np.array(expected) + [0.025, -0.025])
    np.testing.assert_array_equal(
        mapping.binary_mask, ring.to_sensor(domain).binary_mask
    )
    np.testing.assert_array_equal(mapping.mask_to_chart, ring.mask_to_chart(domain))


def test_mask_requires_distinct_nodes():
    domain = Domain((8, 3), (1.0, 1.0), (False, False))
    folded = DetectorSurface.parametric(
        lambda t: jnp.array([t[0] ** 2, 1.0]),
        2,
        (-1.0,),
        (1.0,),
        (4,),
        front_vector=(0, 1),
    )
    with pytest.raises(ValueError, match="distinct"):
        folded.to_mask(domain)

    # Both float32 positions round to index 4 on the actual grid.
    with jax.enable_x64(False):
        domain = Domain((8, 8), (0.1, 0.1), (False, False))
        close = DetectorSurface.plane(
            2, value=0.2, origin=(0.35,), spacing=(0.05,), shape=(2,)
        )
        with pytest.raises(ValueError, match="distinct"):
            close.to_mask(domain, snap=True)


@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("x", [-0.01, 1.0, np.nan, np.inf])
def test_mask_rejects_invalid_positions_before_snapping(x, snap):
    domain = Domain((8,), (0.125,), (False,))
    with pytest.raises(ValueError, match="half-open|finite"):
        DetectorSurface.point(x).to_mask(domain, snap=snap)


@pytest.mark.parametrize(("x", "node"), [(0.0625, 0), (0.1875, 2), (0.99, 7)])
def test_snapped_point_handles_halfway_ties_and_last_interval(x, node):
    domain = Domain((8,), (0.125,), (False,))
    point = DetectorSurface.point(x)
    with pytest.raises(ValueError, match="off-grid"):
        point.to_mask(domain)
    mapping = point.to_mask(domain, snap=True)
    np.testing.assert_array_equal(np.flatnonzero(mapping.binary_mask), [node])
    np.testing.assert_array_equal(mapping.realized_positions, [[node * 0.125]])
    np.testing.assert_array_equal(mapping.mask_to_chart, [0])
    np.testing.assert_array_equal(mapping.chart_to_mask, [0])


def test_open_arc_padding_masks_packet_centres_and_retains_original_midpoint():
    surface = DetectorSurface.arc((0.0, 0.0), 1.0, 0.1, 1.7, 16)
    data, padded = surface.prepare_open_data(
        jnp.ones((8, 16)), padding=(8,), taper=(3,)
    )
    assert data.shape == (8, 32) and padded.shape == (32,)
    assert np.all(np.asarray(data)[:, :9] == 0) and np.all(
        np.asarray(data)[:, -9:] == 0
    )
    np.testing.assert_allclose(np.asarray(data)[:, 11:21], 1.0)
    vth, valid = padded.active_parameters(padded.params_flat())
    np.testing.assert_array_equal(
        valid, np.r_[np.zeros(8), np.ones(16), np.zeros(8)].astype(bool)
    )
    np.testing.assert_allclose(padded.points(vth[8:24]), surface.positions(), atol=2e-6)
    with pytest.raises(ValueError, match="Periodic"):
        DetectorSurface.circle((0.0, 0.0), 1.0, 16).prepare_open_data(
            jnp.ones((8, 16)), padding=(8,), taper=(0,)
        )

    with pytest.raises(ValueError, match="already has padded"):
        padded.prepare_open_data(data, padding=(2,), taper=(1,))
    with pytest.raises(ValueError, match="leave an interior"):
        surface.prepare_open_data(jnp.ones((8, 16)), padding=(0,), taper=(8,))
    with pytest.raises(ValueError, match="nonnegative integer"):
        surface.prepare_open_data(jnp.ones((8, 16)), padding=(-1,), taper=(0,))
    with pytest.raises(ValueError, match="data must have shape"):
        surface.prepare_open_data(jnp.ones((16, 8)), padding=(0,), taper=(0,))


def test_acquisition_grid_checks_match_chart():
    domain = Domain((16,), (0.1,), (False,))
    circle = DetectorSurface.circle((0.0, 0.0), 1.0, 16)
    with pytest.raises(ValueError, match="axes"):
        circle.check_data_domain(domain)
    with pytest.raises(ValueError, match="sensor axes"):
        circle.check_data_domain(Domain((16, 8), (0.1, *circle.spacing), (False, True)))
    with pytest.raises(ValueError, match="sensor spacing"):
        circle.check_data_domain(Domain((16, 16), (0.1, 1.0), (False, True)))


@pytest.fixture(
    params=["point", "oblique", "ellipse", "polar", "sphere", "cylinder", "torus"]
)
def surface_chart(request):
    make = {
        "point": lambda: DetectorSurface.point(0.2, front=-1),
        "oblique": lambda: DetectorSurface.parametric(
            lambda t: jnp.stack([t[0], t[1], 0.2 * t[0] + t[1]]),
            3,
            (0.0, 0.0),
            (0.1, 0.1),
            (8, 8),
            front_vector=(0.0, 0.0, 1.0),
        ),
        "ellipse": lambda: DetectorSurface.ellipse((0.0, 0.0), 3.0, 2.0, 16),
        "polar": lambda: DetectorSurface.polar(
            (0.0, 0.0), lambda t: 2.0 + 0.1 * jnp.cos(3 * t), 16
        ),
        "sphere": lambda: DetectorSurface.sphere_band(
            (0.0, 0.0, 0.0), 2.0, 0.5, 2.0, 8, 16
        ),
        "cylinder": lambda: DetectorSurface.cylinder(
            (0.0, 0.0, 0.0), 2.0, -1.0, 1.0, 8, 8
        ),
        "torus": lambda: DetectorSurface.torus((0.0, 0.0, 0.0), 3.0, 1.0, 8, 8),
    }
    return make[request.param]()


def test_chart_differential_geometry(surface_chart):
    s = surface_chart
    th = s.params_flat()[:: max(1, s.num_sensors // 4)]
    assert np.all(s.area_element(th) > 0)
    np.testing.assert_allclose(jnp.linalg.norm(s.normal(th), axis=-1), 1, atol=1e-6)
    if s.m:
        lhs = s.hessian(th)
        rhs = jnp.einsum(
            "bki,biac->bkac", s.jacobian(th), s.christoffel(th)
        ) + jnp.einsum("bk,bac->bkac", s.normal(th), s.second_fundamental_form(th))
        np.testing.assert_allclose(lhs, rhs, atol=1e-5)
        k = np.sort(np.linalg.eigvals(np.asarray(s.shape_operator(th))).real, axis=-1)
        np.testing.assert_allclose(s.principal_curvatures(th), k, atol=1e-5)


def test_float32_grazing_packet_has_finite_placeholder():
    surface = DetectorSurface.plane(
        2, axis=0, value=0.0, origin=(0.0,), spacing=(1.0,), shape=(8,)
    )
    with jax.enable_x64(False):
        tau = jnp.array([1320387.875])
        eta = jnp.nextafter(tau / 1500.0, 0.0)[:, None]
        launch = match_packets(
            surface,
            jnp.zeros((1, 1)),
            tau,
            eta,
            1j * jnp.eye(2)[None],
            lambda x: 1500.0 + 0 * x[0],
        )
        assert not bool(launch["hyperbolic"][0])
        assert np.isfinite(launch["M"]).all()


def test_curved_trace_hessian_round_trip(surface_chart):
    s = surface_chart
    th = s.params_flat()[:: max(1, s.num_sensors // 4)]
    count = len(th)
    tau = jnp.ones(count) * 1e6
    eta = jnp.zeros((count, s.m))
    mt = jnp.broadcast_to(1j * jnp.eye(s.ndim), (count, s.ndim, s.ndim))
    b = match_packets(s, th, tau, eta, mt, lambda x: 1.1 + 0.02 * x[0])
    matched = reduced_hessian(s, th, b["p"], b["M"], b["xdot"], b["pdot"])
    assert np.isfinite(b["M"]).all() and np.all(b["hyperbolic"])
    np.testing.assert_allclose(matched, mt, atol=3e-6)


def test_time_reversal_rejects_mismatched_coordinates_and_complex_traces():
    domain = Domain((16,), (0.1,), (False,))
    wpt = MSWPT(DyadicDecomposition(1, domain.N, (4,), (1,)), 2, "rectangular_mirror")
    surface = DetectorSurface.point()
    data = np.zeros(16)
    args = (domain, wpt, surface, domain, 8)
    with pytest.raises(ValueError, match="same shape"):
        surface_time_reversal(data[:-1], *args)
    with pytest.raises(ValueError, match="real-valued"):
        surface_time_reversal(data.astype(complex), *args)
    with pytest.raises(ValueError, match="coordinate axis"):
        surface_time_reversal(data, *args, eval_points=np.zeros((8, 2)))
    with pytest.raises(ValueError, match="aggregate_method"):
        surface_time_reversal(data, *args, aggregate_method="unknown")
    with pytest.raises(ValueError, match="top_n"):
        surface_time_reversal(data, domain, wpt, surface, domain, 3.5)
    periodic = Domain(domain.N, domain.dx, (True,))
    with pytest.raises(ValueError, match="free-space"):
        surface_time_reversal(data, domain, wpt, surface, periodic, 8)


@pytest.mark.parametrize("n,window", [(12, "rectangular_mirror"), (16, "rectangular")])
def test_unpaired_frame_surface_image_matches_full_complex_planar_reference(n, window):
    domain = Domain((n,), (0.1,), (False,), c=1.0)
    surface = DetectorSurface.point(0.0)
    wpt = MSWPT(DyadicDecomposition(1, domain.N, (4,), (1,)), 2, window)
    data = jnp.asarray(np.random.default_rng(893).normal(size=n))
    points = domain.grid
    full = MSGBSolver(
        thr=wpt.total_coeffs,
        thr_strat="top_n",
        batch_size=8,
        input_type="spatial",
        ode_solver=solve_hom_diag,
        tr_ode_solver=solve_hom_TR,
        sum_method="all_complex",
    )
    reference = full.time_reversal(
        data.copy().astype(complex),
        domain,
        points,
        surface.to_sensor(domain),
        jnp.arange(n) * 0.1,
        domain,
        wpt,
    )
    actual, diag = surface_time_reversal(
        data, domain, wpt, surface, domain, wpt.total_coeffs, batch_size=8
    )
    assert diag["coefficients"].shape == (wpt.total_coeffs,)
    assert not isinstance(reference, tuple)
    np.testing.assert_allclose(actual, reference.real, rtol=2e-5, atol=2e-5)


def test_surface_time_reversal_roi_matches_full_grid():
    centre, radius = (0.0016, 0.0016), 0.001
    surf = DetectorSurface.circle(centre, radius, 32)
    dom = Domain((32, 32), (1e-4, 1e-4), (False, False))
    dd = Domain((32, 32), (5e-8, *surf.spacing), (False, True))
    wpt = MSWPT(DyadicDecomposition(1, dd.N, (4,), (1, 1)), 2, "rectangular_mirror")
    data = np.random.default_rng(10).normal(size=dd.N)
    kw = dict(batch_size=16)
    points = dom.grid[11:14, 18:22]
    full, _ = surface_time_reversal(data, dd, wpt, surf, dom, 64, **kw)
    roi, _ = surface_time_reversal(
        data, dd, wpt, surf, dom, 64, eval_points=points, **kw
    )
    np.testing.assert_allclose(roi, full[11:14, 18:22], atol=1e-5, rtol=1e-4)
    for method in ("terminal_xla", "all"):
        alternate, _ = surface_time_reversal(
            data,
            dd,
            wpt,
            surf,
            dom,
            64,
            eval_points=points,
            aggregate_method=method,
            **kw,
        )
        np.testing.assert_allclose(alternate, roi, atol=1e-5, rtol=1e-4)


def test_ring_adjoint_pairing_uses_the_expected_measure():
    centre, radius = (0.0016, 0.0016), 0.001
    surf = DetectorSurface.circle(centre, radius, 32)
    dom = Domain((32, 32), (1e-4, 1e-4), (False, False))
    dd = Domain((32, 32), (5e-8, *surf.spacing), (False, True))
    wpt = MSWPT(DyadicDecomposition(1, dd.N, (4,), (1, 1)), 2, "rectangular_mirror")
    data = np.random.default_rng(10).normal(size=dd.N)
    kw: dict[str, Any] = dict(batch_size=16)
    points = dom.grid[11:14, 18:22]
    kw.update(centre=centre, radius=radius, eval_points=points)
    by_sum, _ = ring_adjoint(data, dd, wpt, dom, 64, pairing="element_sum", **kw)
    by_arc, _ = ring_adjoint(data, dd, wpt, dom, 64, pairing="arc_length", **kw)
    assert np.linalg.norm(by_arc) > 0
    np.testing.assert_allclose(
        by_sum * (2 * np.pi * radius / 32), by_arc, rtol=5e-4, atol=2e-8
    )


def test_ring_symbol_discards_evanescent_mode_and_rejects_unknown_symbol():
    # An angular Nyquist mode lies outside the propagating cone at every time frequency.
    F = np.tile((-1.0) ** np.arange(16), (8, 1))
    for symbol in ("exact", "principal"):
        np.testing.assert_allclose(
            ring_dirichlet_from_source(F, 1.0, 1.0, 1500.0, symbol), 0
        )
    with pytest.raises(ValueError, match="symbol"):
        ring_dirichlet_from_source(F, 1.0, 1.0, 1500.0, "typo")
    with pytest.raises(ValueError, match="must be real"):
        ring_dirichlet_from_source(F * 1j, 1.0, 1.0, 1500.0)
    with pytest.raises(ValueError, match="finite and positive"):
        ring_dirichlet_from_source(F, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="guard"):
        ring_dirichlet_from_source(F, 1.0, 1.0, 1500.0, guard=1.0)


def test_ring_acquisition_contract():
    centre = (1.0, 1.0)
    surface = DetectorSurface.circle(centre, 0.5, 8)
    domain = Domain((8, 8), (0.25,) * 2, (False,) * 2)
    acquisition = Domain((8, 8), (0.1, *surface.spacing), (False, True))
    wpt = MSWPT(
        DyadicDecomposition(1, acquisition.N, (4,), (1, 1)), 2, "rectangular_mirror"
    )
    kw = dict(centre=centre, radius=0.5, pairing="element_sum")
    data = np.zeros(acquisition.N)
    with pytest.raises(ValueError, match="acquisition grid"):
        ring_adjoint(data[0], acquisition, wpt, domain, 8, **kw)
    with pytest.raises(ValueError, match="real and finite"):
        ring_adjoint(data + np.nan, acquisition, wpt, domain, 8, **kw)
    short = Domain((1, 8), acquisition.dx, acquisition.periodic)
    with pytest.raises(ValueError, match="at least two times"):
        ring_adjoint(data[:1], short, wpt, domain, 8, **kw)
    with pytest.raises(ValueError, match="common sound speed"):
        ring_adjoint(data, acquisition, wpt, domain, 8, boundary_speed=10.0, **kw)
    with pytest.raises(ValueError, match="pairing"):
        ring_adjoint(data, acquisition, wpt, domain, 8, **(kw | {"pairing": "linear"}))
    damped = Domain(domain.N, domain.dx, domain.periodic, c=domain.c, lam=0.4)
    with pytest.raises(NotImplementedError, match="requires a lossless domain"):
        ring_adjoint(data, acquisition, wpt, damped, 8, **kw)
