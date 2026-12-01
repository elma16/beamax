"""Fast hybrid-solver validation, dispatch, and helper tests."""

import warnings

import jax.numpy as jnp
import pytest

from beamax import geometry, utils
from beamax.solvers.hybrid_solver import (
    HybridBackend,
    HybridContext,
    HybridSolver,
    HybridSolverConfig,
    _interpolate_fourier,
    _interpolate_zoom,
)
from beamax.solvers.hybrid_solver_utils import (
    downsample_domain,
    downsample_p0,
    find_bounding_corner_indices,
    get_indices_between_two_opposing_corners,
    get_indices_with_norm_less_than,
    resize_sensor_mask,
    split_frequency_components,
)


class TestHybridSolverConfigValidation:
    def test_missing_both_split_specs_raises(self):
        with pytest.raises(ValueError, match="box_corners or cutoff_freq"):
            HybridSolverConfig()

    def test_both_split_specs_raises(self):
        with pytest.raises(ValueError, match="only one"):
            HybridSolverConfig(box_corners=jnp.array([0, 1]), cutoff_freq=0.5)

    def test_order_out_of_range_raises(self):
        with pytest.raises(ValueError, match="order must be 0-5"):
            HybridSolverConfig(box_corners=jnp.array([0, 1]), order=99)

    def test_unknown_window_type_raises(self):
        with pytest.raises(ValueError, match="window_type"):
            HybridSolverConfig(
                box_corners=jnp.array([0, 1]),
                window_type="hamming",
            )

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"box_corners": jnp.array([0.0, 1.0])}, "integer indices"),
            ({"cutoff_freq": 0.0}, "positive"),
            ({"box_corners": jnp.array([0, 1]), "input_type": "bad"}, "input_type"),
            (
                {"box_corners": jnp.array([0, 1]), "interp_method": "bad"},
                "interp_method",
            ),
            ({"box_corners": jnp.array([0, 1]), "dt_oversample": -1}, "dt_oversample"),
            ({"box_corners": jnp.array([0, 1]), "beta": 0.0}, "beta"),
        ],
    )
    def test_invalid_numeric_and_enum_configuration_raises(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            HybridSolverConfig(**kwargs)


class _DummySolver:
    """No-op solver used to construct HybridSolver instances without a real backend."""

    def forward(self, *args, **kwargs):
        return jnp.zeros((4, 4))

    def time_reversal(self, *args, **kwargs):
        return jnp.zeros((4, 4))

    def adjoint(self, *args, **kwargs):
        return jnp.zeros((4, 4))


def _dummy_backend() -> HybridBackend:
    return HybridBackend.from_beamax_solver(_DummySolver())


class _StrictHybridHFSolver:
    """Small strict-signature HF test double for hybrid dispatch tests."""

    def forward(self, data, domain, sensors, ts):
        sensor_count = int(jnp.sum(sensors))
        return jnp.zeros((len(ts), sensor_count))

    def time_reversal(self, data, domain, sensors, sources, ts):
        return jnp.zeros(domain.N)

    def adjoint(self, data, domain, sensors, sources, ts):
        return jnp.zeros(domain.N)


def _small_hybrid_inputs():
    """Build a small domain/WPT/sensor bundle for dispatch tests."""
    from beamax.decomposition import DyadicDecomposition
    from beamax.transforms import MSWPT

    domain = geometry.Domain(
        N=(32, 32),
        dx=(1.0, 1.0),
        c=lambda x: 1.0 + 0.0 * x[..., 0],
        periodic=(True, True),
    )
    dyadic = DyadicDecomposition(
        num_levels=2,
        N=domain.N,
        num_boxes_levels=(4, 8),
        box_aspect_ratio=(1, 1),
    )
    wpt = MSWPT(dyadic, redundancy=2, windowing="rectangular")
    mask = jnp.ones(domain.N)
    sensors = geometry.Sensor(binary_mask=mask, domain=domain)
    ts = jnp.array([0.0, 1.0])
    return domain, wpt, sensors, ts


def _manual_context() -> HybridContext:
    domain, _, sensors, ts = _small_hybrid_inputs()
    mask = sensors.binary_mask
    return HybridContext(
        domain=domain,
        component_domain=domain,
        component_sensor_mask=mask,
        ts=ts,
        target_shape=domain.N,
        sources=sensors,
    )


@pytest.mark.parametrize("operation", ["forward", "time_reversal", "adjoint"])
def test_hybrid_backend_accepts_single_operation(operation):
    """A backend may expose any one hybrid operation."""

    def op(component, context):
        return component

    if operation == "forward":
        backend = HybridBackend(forward=op)
        assert backend.supports("forward")
    elif operation == "time_reversal":
        backend = HybridBackend(time_reversal=op)
        assert backend.supports("time_reversal")
    else:
        backend = HybridBackend(adjoint=op)
        assert backend.supports("adjoint")

    assert backend.operations == (operation,)


def test_hybrid_backend_accepts_multiple_operations():
    """A backend may expose multiple operation callables."""

    def op(component, context):
        return component

    backend = HybridBackend(forward=op, time_reversal=op)
    assert backend.operations == ("forward", "time_reversal")


def test_hybrid_backend_rejects_empty_backend():
    """A backend with no operation is not useful and must fail at construction."""
    with pytest.raises(ValueError, match="at least one operation"):
        HybridBackend()


def test_hybrid_backend_missing_operation_raises_clear_error():
    """Missing LF operations fail only when requested."""

    def forward(component, context):
        return component

    backend = HybridBackend(forward=forward, name="forward-only-test")
    with pytest.raises(NotImplementedError, match="time_reversal"):
        backend.require("time_reversal")


def test_hybrid_backend_from_beamax_solver_wraps_forward_signature():
    """The compatibility helper adapts the old beamax solver argument order."""
    seen = {}

    class BeamaxStyleSolver:
        def forward(self, data, domain, sensors, ts):
            seen["domain"] = domain
            seen["sensors"] = sensors
            seen["ts"] = ts
            return jnp.asarray(data) + 1

    backend = HybridBackend.from_beamax_solver(BeamaxStyleSolver())
    context = _manual_context()
    out = backend.require("forward")(jnp.zeros(context.domain.N), context)

    assert jnp.allclose(out, 1)
    assert seen["domain"] is context.component_domain
    assert seen["sensors"] is context.component_sensor_mask
    assert seen["ts"] is context.ts


def test_forward_only_lf_backend_works_with_hybrid_forward():
    """Hybrid forward dispatch uses the stable (component, context) LF signature."""
    domain, wpt, sensors, ts = _small_hybrid_inputs()
    seen = {}

    def lf_forward(component, context):
        seen["component_shape"] = component.shape
        seen["context"] = context
        return jnp.ones(context.target_shape)

    solver = HybridSolver(
        hf_solver=_StrictHybridHFSolver(),
        lf_backend=HybridBackend(forward=lf_forward),
        box_corners=jnp.array([0, 1]),
        downsample=False,
    )
    out = solver.forward(jnp.zeros(domain.N), domain, sensors, ts, wpt)

    assert out.shape == (len(ts), int(jnp.sum(sensors.binary_mask)))
    assert jnp.allclose(out, 1)
    assert seen["component_shape"] == domain.N
    assert isinstance(seen["context"], HybridContext)
    assert seen["context"].target_shape == out.shape


def test_forward_only_lf_backend_time_reversal_fails_clearly():
    """Calling an unsupported LF inverse operation raises the backend error."""
    domain, wpt, sensors, ts = _small_hybrid_inputs()
    solver = HybridSolver(
        hf_solver=_StrictHybridHFSolver(),
        lf_backend=HybridBackend(forward=lambda component, context: component),
        box_corners=jnp.array([0, 1]),
        downsample=False,
    )

    with pytest.raises(NotImplementedError, match="time_reversal"):
        solver.time_reversal(
            jnp.zeros(domain.N),
            domain,
            sensors,
            sensors,
            ts,
            domain,
            wpt,
            wpt,
        )


def test_lf_time_reversal_receives_hybrid_context():
    """LF time reversal receives context rather than fragile positional args."""
    domain, wpt, sensors, ts = _small_hybrid_inputs()
    seen = {}

    def lf_time_reversal(component, context):
        seen["component_shape"] = component.shape
        seen["context"] = context
        return jnp.ones(context.component_domain.N)

    solver = HybridSolver(
        hf_solver=_StrictHybridHFSolver(),
        lf_backend=HybridBackend(time_reversal=lf_time_reversal),
        box_corners=jnp.array([0, 1]),
        downsample=False,
    )
    out = solver.time_reversal(
        jnp.zeros(domain.N),
        domain,
        sensors,
        sensors,
        ts,
        domain,
        wpt,
        wpt,
    )

    assert out.shape == domain.N
    assert jnp.allclose(out, 1)
    assert seen["component_shape"] == domain.N
    assert isinstance(seen["context"], HybridContext)
    assert seen["context"].sources is sensors
    assert seen["context"].target_shape == domain.N


def test_lf_adjoint_receives_hybrid_context():
    """LF adjoint receives context rather than fragile positional args."""
    domain, wpt, sensors, ts = _small_hybrid_inputs()
    seen = {}

    def lf_adjoint(component, context):
        seen["component_shape"] = component.shape
        seen["context"] = context
        return jnp.ones(context.component_domain.N)

    solver = HybridSolver(
        hf_solver=_StrictHybridHFSolver(),
        lf_backend=HybridBackend(adjoint=lf_adjoint),
        box_corners=jnp.array([0, 1]),
        downsample=False,
    )
    out = solver.adjoint(
        jnp.zeros(domain.N),
        domain,
        sensors,
        sensors,
        ts,
        domain,
        wpt,
        wpt,
    )

    assert out.shape == domain.N
    assert jnp.allclose(out, 1)
    assert seen["component_shape"] == domain.N
    assert isinstance(seen["context"], HybridContext)
    assert seen["context"].sources is sensors
    assert seen["context"].target_shape == domain.N


def test_hybrid_solver_unknown_interp_method_raises():
    """The constructor must reject an unrecognised interp_method."""
    with pytest.raises(ValueError, match="interp_method"):
        HybridSolver(
            hf_solver=_DummySolver(),
            lf_backend=_dummy_backend(),
            box_corners=jnp.array([0, 1]),
            interp_method="bilinear",
        )


def test_fourier_interpolation_inverts_unitary_lf_crop():
    """The hybrid resize exactly cancels the paired unitary LF crop."""
    i, j = jnp.meshgrid(jnp.arange(8), jnp.arange(8), indexing="ij")
    full = 1.0 + 0.2 * jnp.cos(2 * jnp.pi * i / 8) + 0.3 * jnp.cos(2 * jnp.pi * j / 8)
    coarse_ft = utils.crop_centered(utils.unitary_fft(full), (4, 4))
    coarse = utils.unitary_ifft(coarse_ft)

    reconstructed = _interpolate_fourier(coarse, full.shape)

    assert jnp.allclose(reconstructed, full, atol=5e-7)


def test_hybrid_forward_fourier_normalization_for_planar_sensor_data():
    """Domain-volume scaling restores amplitudes after detector-grid resize."""
    full_domain = geometry.Domain(
        N=(8, 8),
        dx=(1.0, 1.0),
        c=lambda x: 1.0 + 0.0 * x[..., 0],
        periodic=(True, True),
    )
    coarse_domain = geometry.Domain(
        N=(4, 4),
        dx=(2.0, 2.0),
        c=lambda x: 1.0 + 0.0 * x[..., 0],
        periodic=(True, True),
    )
    config = HybridSolverConfig(
        box_corners=jnp.array([0, 1]),
        downsample=True,
        interp_method="fourier",
    )
    # A 2-D unitary crop inflates the coarse LF field, and hence any linear
    # sensor prediction, by sqrt((8/4)^2) = 2.
    backend = HybridBackend(forward=lambda component, context: 2.0 * jnp.ones((3, 4)))
    solver = HybridSolver(
        hf_solver=_StrictHybridHFSolver(), lf_backend=backend, config=config
    )
    context = HybridContext(
        domain=full_domain,
        component_domain=coarse_domain,
        component_sensor_mask=jnp.ones(coarse_domain.N),
        ts=jnp.arange(3.0),
        target_shape=(3, 8),
    )

    result = solver._run_lf_backend(
        "forward",
        jnp.zeros(coarse_domain.N),
        context,
        apply_windowing=False,
        apply_interpolation=True,
    )

    assert result.shape == (3, 8)
    assert jnp.allclose(result, 1.0, atol=5e-7)


def test_zoom_interpolation_returns_target_shape():
    """Spline interpolation returns exactly the requested shape."""
    arr = jnp.arange(16.0).reshape(4, 4)
    out = _interpolate_zoom(arr, (8, 8), order=3)
    assert out.shape == (8, 8)


@pytest.mark.parametrize("factory", [HybridSolver, HybridSolver.create_with_domain])
def test_hybrid_solver_rejects_config_with_keyword_configuration(factory):
    """Explicit and keyword configuration cannot be mixed."""
    kwargs = {
        "hf_solver": _DummySolver(),
        "lf_backend": _dummy_backend(),
        "config": HybridSolverConfig(box_corners=jnp.array([0, 1])),
        "cutoff_freq": 1.0,
    }
    if factory is HybridSolver.create_with_domain:
        kwargs["domain"] = geometry.Domain(
            N=(4, 4),
            dx=(1.0, 1.0),
            c=lambda x: 1.0 + 0.0 * x[..., 0],
            periodic=(True, True),
        )

    with pytest.raises(ValueError, match="either config"):
        factory(**kwargs)


def test_apply_kaiser_window_zero_oversample_is_passthrough():
    """dt_oversample=0 must short-circuit the Kaiser window."""
    solver = HybridSolver(
        hf_solver=_DummySolver(),
        lf_backend=_dummy_backend(),
        box_corners=jnp.array([0, 1]),
        window_type="kaiser",
        dt_oversample=0,
    )
    data = jnp.ones((10, 3))
    out = solver._apply_kaiser_window(data)
    assert jnp.array_equal(out, data)


def test_apply_tukey_window_zero_oversample_is_passthrough():
    """dt_oversample=0 must short-circuit the Tukey window."""
    solver = HybridSolver(
        hf_solver=_DummySolver(),
        lf_backend=_dummy_backend(),
        box_corners=jnp.array([0, 1]),
        window_type="tukey",
        dt_oversample=0,
    )
    data = jnp.ones((10, 3))
    out = solver._apply_tukey_window(data)
    assert jnp.array_equal(out, data)


def test_apply_kaiser_window_1d_input():
    """The Kaiser path must also handle 1D (time-only) inputs."""
    solver = HybridSolver(
        hf_solver=_DummySolver(),
        lf_backend=_dummy_backend(),
        box_corners=jnp.array([0, 1]),
        window_type="kaiser",
        dt_oversample=4,
    )
    data = jnp.ones((20,))
    out = solver._apply_kaiser_window(data)
    assert out.shape == data.shape
    assert float(out[-1]) < 1.0


def test_apply_tukey_window_1d_input():
    """The Tukey path must also handle 1D (time-only) inputs."""
    solver = HybridSolver(
        hf_solver=_DummySolver(),
        lf_backend=_dummy_backend(),
        box_corners=jnp.array([0, 1]),
        window_type="tukey",
        dt_oversample=10,
    )
    data = jnp.ones((30,))
    out = solver._apply_tukey_window(data)
    assert out.shape == data.shape
    assert float(out[-1]) < 1.0


@pytest.mark.parametrize("window_type", ["kaiser", "tukey"])
def test_window_broadcasts_over_multidimensional_detector_data(window_type):
    solver = HybridSolver(
        hf_solver=_DummySolver(),
        lf_backend=_dummy_backend(),
        box_corners=jnp.array([0, 1]),
        window_type=window_type,
        dt_oversample=4,
    )
    data = jnp.ones((12, 3, 5))
    out = solver._apply_window(data)
    assert out.shape == data.shape
    assert jnp.all(out[-1] < 1.0)


def test_downsample_domain_preserves_and_resamples_medium_fields():
    c = jnp.arange(16.0).reshape(4, 4) + 1500.0
    alpha = jnp.linspace(0.1, 0.4, 16).reshape(4, 4)
    domain = geometry.Domain(
        N=(4, 4),
        dx=(0.1, 0.2),
        c=c,
        density=1000.0,
        alpha_coeff=alpha,
        alpha_power=1.5,
        lam=0.25,
        periodic=(False, False),
    )

    coarse = downsample_domain(domain, jnp.ones((2, 2)))

    assert coarse.N == (2, 2)
    assert coarse.dx == pytest.approx((0.2, 0.4))
    assert jnp.allclose(coarse.sound_speed_array, c[::2, ::2])
    assert coarse.alpha_coeff_array is not None
    assert coarse.density_array is not None
    assert coarse.alpha_power_array is not None
    assert jnp.allclose(coarse.alpha_coeff_array, alpha[::2, ::2])
    assert jnp.allclose(coarse.density_array, 1000.0)
    assert jnp.allclose(coarse.alpha_power_array, 1.5)
    assert coarse.lam == pytest.approx(0.25)


def test_downsample_domain_interpolates_integer_medium_values():
    domain = geometry.Domain(
        N=(5,), dx=(1.0,), c=jnp.arange(1400, 1405), periodic=(False,)
    )
    coarse = downsample_domain(domain, jnp.zeros((3,)))
    expected = 1400 + jnp.arange(3) * (5 / 3)
    assert jnp.issubdtype(coarse.sound_speed_array.dtype, jnp.floating)
    assert jnp.allclose(coarse.sound_speed_array, expected)


def test_crop_preserves_rectangular_fourier_support_and_dc():
    spectrum = jnp.zeros((8, 12)).at[3, 4].set(2).at[4, 6].set(5)
    bounds = jnp.array([[3, 5], [4, 9]])
    cropped = downsample_p0(spectrum, bounds, use_power_of_two=False)
    assert cropped.shape == (2, 5)
    assert cropped[0, 0] == 2
    assert cropped[1, 2] == 5


def test_resize_sensor_mask_rounds_active_voxels_to_target_coordinates():
    mask = jnp.zeros((8, 12), dtype=bool).at[2, 4].set(True).at[7, 11].set(True)
    resized = resize_sensor_mask(mask, (4, 3))
    expected = jnp.zeros((4, 3), dtype=bool).at[1, 1].set(True).at[3, 2].set(True)
    assert jnp.array_equal(resized, expected)


def test_find_bounding_corner_indices_empty_raises():
    """find_bounding_corner_indices must reject empty index sets."""
    centers = jnp.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="empty"):
        find_bounding_corner_indices(centers, jnp.array([], dtype=jnp.int32))


def test_find_bounding_corner_indices_single_point():
    """A single index returns it twice (caller is expected to handle this)."""
    centers = jnp.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    c1, c2 = find_bounding_corner_indices(centers, jnp.array([1]))
    assert c1 == c2 == 1


def test_find_bounding_corner_indices_1d_falls_back_to_extremes():
    """In 1D, both 'min' and 'max' corners coincide; the fallback path picks the
    furthest point so the two corners actually differ.
    """
    centers = jnp.array([[-3.0], [-1.0], [2.0], [5.0]])
    c1, c2 = find_bounding_corner_indices(centers, jnp.arange(4))
    assert c1 != c2
    assert {c1, c2} == {0, 3}


def test_get_indices_between_two_opposing_corners_smoke():
    """Lattice-like centres: the helper returns indices forming a bounding box."""
    centers = jnp.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]],
        dtype=jnp.float64,
    )
    # corner 0 = (0,0), corner 3 = (1,1); the bounding box covers {0,1,2,3}.
    idx = get_indices_between_two_opposing_corners(centers, 0, 3)
    idx_set = set(int(i) for i in idx)
    assert 0 in idx_set
    assert 3 in idx_set
    assert 4 not in idx_set


def test_get_indices_with_norm_less_than_inclusive_vs_exclusive():
    """Sanity-check the inclusive flag (used by split_frequency_components)."""
    centers = jnp.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    incl = set(
        int(i) for i in get_indices_with_norm_less_than(centers, 1.0, inclusive=True)
    )
    excl = set(
        int(i) for i in get_indices_with_norm_less_than(centers, 1.0, inclusive=False)
    )
    assert 2 in incl
    assert 2 not in excl


def test_split_frequency_components_requires_exactly_one_split_spec():
    """Both/neither cutoff_freq and box_corners → ValueError."""
    from beamax.decomposition import DyadicDecomposition
    from beamax.transforms import MSWPT

    dyadic = DyadicDecomposition(
        num_levels=2,
        N=(32, 32),
        num_boxes_levels=(4, 8),
        box_aspect_ratio=(1, 1),
    )
    wpt = MSWPT(dyadic, redundancy=2, windowing="rectangular")
    p0 = jnp.zeros((32, 32))
    sensors_mask = jnp.ones((32, 32))
    domain = geometry.Domain(
        N=(32, 32),
        dx=(1.0, 1.0),
        c=lambda x: 1.0 + 0.0 * x[..., 0],
        periodic=(True, True),
    )

    with pytest.raises(ValueError, match="Exactly one"):
        split_frequency_components(
            p0=p0,
            input_type="spatial",
            output_type="spatial",
            wpt=wpt,
            sensors_mask=sensors_mask,
            domain=domain,
            windowing="rectangular",
            cutoff_freq=None,
            box_corners=None,
        )


def test_split_frequency_components_empty_lf_warns_and_returns_zero_lf():
    """When the LF index set is empty, the helper warns and returns p0_LF = 0."""
    from beamax.decomposition import DyadicDecomposition
    from beamax.transforms import MSWPT

    dyadic = DyadicDecomposition(
        num_levels=2,
        N=(32, 32),
        num_boxes_levels=(4, 8),
        box_aspect_ratio=(1, 1),
    )
    wpt = MSWPT(dyadic, redundancy=2, windowing="rectangular")
    p0 = jnp.ones((32, 32))
    sensors_mask = jnp.ones((32, 32))
    domain = geometry.Domain(
        N=(32, 32),
        dx=(1.0, 1.0),
        c=lambda x: 1.0 + 0.0 * x[..., 0],
        periodic=(True, True),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p0_hf, p0_lf, mask_out, dom_out = split_frequency_components(
            p0=p0,
            input_type="spatial",
            output_type="spatial",
            wpt=wpt,
            sensors_mask=sensors_mask,
            domain=domain,
            windowing="rectangular",
            cutoff_freq=1e-12,
            box_corners=None,
        )
    assert any("empty" in str(w.message).lower() for w in caught)
    assert jnp.allclose(p0_lf, 0.0)
    assert mask_out is sensors_mask
    assert dom_out is domain


def test_hybrid_fourier_input_with_fourier_configured_msgb():
    import numpy as np
    from beamax import Domain, DyadicDecomposition, MSWPT, Sensor
    from beamax.gb.gb_solvers import solve_hom_diag
    from beamax.solvers import MSGBSolver

    dom = Domain((32,), (0.1,), (True,), c=1.0)
    wpt = MSWPT(DyadicDecomposition(1, dom.N, (4,), (1,)), 2, "rectangular_mirror")
    p = jnp.cos(2 * jnp.pi * 8 * jnp.arange(32) / 32)
    src = Sensor(dom, binary_mask=jnp.ones(dom.N))
    ts = jnp.array([0.0, 0.1])
    lf = HybridBackend(
        forward=lambda arr, ctx: jnp.broadcast_to(arr, (len(ts), len(arr)))
    )

    def run(input_type, field):
        beams = MSGBSolver(32, "top_n", 8, input_type, solve_hom_diag, "all_real")
        solver = HybridSolver(
            hf_solver=beams,
            lf_backend=lf,
            cutoff_freq=5,
            downsample=False,
            input_type=input_type,
        )
        assert beams.input_type == input_type
        return solver.forward(field, dom, src, ts, wpt)

    np.testing.assert_allclose(
        run("fourier", utils.unitary_fft(p)), run("spatial", p), atol=2e-6
    )


@pytest.mark.parametrize("normal_cell,size", [(8, 16), (9, 32)])
@pytest.mark.parametrize("as_mask", [False, True])
def test_lf_grid_keeps_each_fine_receiver_in_place(normal_cell, size, as_mask):
    import numpy as np
    from beamax import Domain, DyadicDecomposition, MSWPT
    from beamax.surfaces import DetectorSurface

    domain = Domain((32, 32), (0.125,) * 2, (False, False), c=1.0)
    chart = DetectorSurface.plane(
        2, value=normal_cell * 0.125, origin=(1.0,), spacing=(0.25,), shape=(4,)
    )
    detectors = chart.to_mask(domain).binary_mask if as_mask else chart
    ts = jnp.arange(4) * 0.025
    wpt = MSWPT(
        DyadicDecomposition(2, domain.N, (4, 8), (1, 1)), 2, "rectangular_mirror"
    )
    field = 1.0 + 0.25 * jnp.cos(2 * jnp.pi * domain.grid[..., 1] / 4.0)

    class ZeroHF:
        def forward(self, data, domain, *, detectors, ts):
            return jnp.zeros((len(ts), 4))

    def record_low(data, ctx):
        assert tuple(ctx.component_domain.N) == (size, size)
        mask = np.asarray(ctx.component_sensor_mask, bool)
        np.testing.assert_array_equal(
            ctx.component_domain.grid[mask], chart.positions()
        )
        return jnp.broadcast_to(data[mask], (len(ctx.ts), 4))

    solver = HybridSolver(
        hf_solver=ZeroHF(),
        lf_backend=HybridBackend(forward=record_low),
        cutoff_freq=4.0,
        downsample=True,
        use_pow2=True,
        use_time_extension=False,
        use_windowing=False,
    )
    actual = solver.forward(field, domain, detectors=detectors, ts=ts, wpt=wpt)
    _, low, _, _ = solver._split_frequencies(field, None, wpt, domain, downsample=False)
    reference = low.real[chart.to_mask(domain).binary_mask]
    np.testing.assert_allclose(
        actual, np.broadcast_to(reference, (4, 4)), atol=2e-6, rtol=2e-5
    )
