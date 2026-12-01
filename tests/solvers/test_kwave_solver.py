import jax.numpy as jnp
import jax
import pytest
from pathlib import Path
from typing import Any
import numpy as np
import os
import tempfile
from unittest.mock import Mock

from beamax import geometry, utils

try:
    import beamax.solvers.kwave_solver as kwave_solver_module
    from beamax.solvers.kwave_solver import KWaveSolver
    from kwave.options.simulation_options import SimulationOptions
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency.
    missing = exc.name or ""
    if missing != "kwave" and not missing.startswith("kwave."):
        raise
    pytest.skip(
        f"k-wave-python stack is unavailable: {exc}",
        allow_module_level=True,
    )


jax.config.update("jax_enable_x64", True)

_SOLVER_KWARGS: dict[str, Any] = dict(
    smooth_p0=False,
    backend="cpp",
    device="cpu",
    quiet=True,
)


def _kwave_cpp_binary_available() -> bool:
    if os.environ.get("CI") and os.environ.get("BEAMAX_RUN_KWAVE_CPP_TESTS") != "1":
        return False
    try:
        binary_path, _ = kwave_solver_module._select_cpp_binary_path({"device": "cpu"})
    except (OSError, FileNotFoundError):
        return False
    return binary_path.exists()


requires_kwave_cpp_binary = pytest.mark.skipif(
    not _kwave_cpp_binary_available(),
    reason=(
        "k-wave-python C++ OMP binary tests are disabled on CI unless "
        "BEAMAX_RUN_KWAVE_CPP_TESTS=1 is set, or the binary is unavailable."
    ),
)


def _match_image_shape(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.array(arr)
    if arr.shape == shape:
        return arr
    if arr.T.shape == shape:
        return arr.T
    raise ValueError(
        f"Cannot match output shape {arr.shape} to reference shape {shape}."
    )


@pytest.mark.parametrize(
    ("periodic", "N"),
    [(True, (64, 64)), (False, (32, 32, 32))],
)
@requires_kwave_cpp_binary
def test_kwave_linear(periodic, N):
    """The 2D/3D wrapper remains linear across boundary modes."""
    d = len(N)
    dx = (1e-4,) * d
    periodic = (periodic,) * d

    def c(x):
        return 1 + 0 * x[..., 0]

    domain = geometry.Domain(N=N, dx=dx, c=c, periodic=periodic)
    ts = domain.generate_time_domain()

    sensors_line = jnp.zeros(N)
    sensors_line = sensors_line.at[0, ...].set(1)

    kwave_solver = KWaveSolver(**_SOLVER_KWARGS)

    p0_a = jax.random.normal(jax.random.PRNGKey(0), N)
    p0_a = p0_a / jnp.max(jnp.abs(p0_a))
    p0_b = jax.random.normal(jax.random.PRNGKey(1), N)
    p0_b = p0_b / jnp.max(jnp.abs(p0_b))
    scale = jax.random.normal(jax.random.PRNGKey(2), ())
    p0_sum = p0_a + scale * p0_b

    pt_a = kwave_solver.forward(p0=p0_a, domain=domain, sensors=sensors_line, ts=ts)
    pt_b = kwave_solver.forward(p0=p0_b, domain=domain, sensors=sensors_line, ts=ts)

    pt_sum = kwave_solver.forward(p0=p0_sum, domain=domain, sensors=sensors_line, ts=ts)

    pt_sum_lin = pt_a + scale * pt_b

    assert jnp.allclose(pt_sum, pt_sum_lin, atol=1e-5)


@requires_kwave_cpp_binary
def test_kwave_converges():
    """
    Test that the k-wave solver converges to a solution in a periodic domain.

    Compare a solution with a refined grid to a solution with a coarser grid.
    """
    d = 2
    N = (32,) * d
    dx = (1e-4,) * d
    periodic = (True,) * d
    cfl = 0.3536

    def c(x):
        return 1 + 0 * x[..., 0]

    domain = geometry.Domain(N=N, dx=dx, c=c, periodic=periodic, cfl=cfl)
    ts = domain.generate_time_domain()

    sensors_line = jnp.zeros(N)
    sensors_line = sensors_line.at[(slice(None),) * (d - 1) + (0,)].set(1)
    kwave_solver = KWaveSolver(**_SOLVER_KWARGS)

    p0 = jnp.zeros(N)
    p0 = p0.at[tuple(n // 2 for n in N)].set(1)

    N_refine = tuple(n * 2 for n in N)
    dx_refine = tuple(d / 2 for d in dx)

    p0_refine = utils.interpolate_fourier(
        p0, N_refine, input_type="spatial", output_type="spatial"
    ).real * 2 ** (d / 2)

    slices = tuple(slice(None, None, 2) for _ in range(p0.ndim))
    assert jnp.allclose(p0, p0_refine[slices], atol=1e-6), (
        f"p0 and p0_refine are not close: {jnp.max(jnp.abs(p0 - p0_refine[slices]))}"
    )

    domain_refine = geometry.Domain(
        N=N_refine, dx=dx_refine, c=c, periodic=periodic, cfl=cfl
    )
    sensors_refine = jnp.zeros(N_refine)
    sensors_refine = sensors_refine.at[(slice(None),) * (d - 1) + (0,)].set(1)

    ts_refine = domain_refine.generate_time_domain()

    pt = kwave_solver.forward(p0=p0, domain=domain, sensors=sensors_line, ts=ts)

    pt_refine = kwave_solver.forward(
        p0=p0_refine, domain=domain_refine, sensors=sensors_refine, ts=ts_refine
    )

    assert jnp.allclose(pt, pt_refine[slices], atol=2e-6), (
        f"pt and pt_refine are not close: {jnp.max(jnp.abs(pt - pt_refine[slices]))}"
    )


def test_python_terminal_pressure_keeps_cells_inside_pml():
    shape = (12, 8)
    domain = geometry.Domain(N=shape, dx=(1e-4,) * 2, c=1500.0, periodic=(False,) * 2)
    solver = KWaveSolver(backend="python", pml_inside=True, pml_size=(2, 1), quiet=True)
    ts = np.arange(9) * 1.5e-8
    p0 = np.random.default_rng(12).standard_normal(shape)
    all_cells = np.ones(shape, dtype=bool)
    receivers = np.zeros(shape, dtype=bool)
    receivers[(0, 4, 10), (5, 2, 7)] = True

    history = solver.forward(p0, domain, all_cells, ts)
    final = solver.forward(p0, domain, receivers, ts, record="p_final")
    np.testing.assert_allclose(final, history[-1].reshape(shape), atol=1e-12)

    # The first pressure sample is p0 at each receiver, including receivers in the PML.
    residual = np.zeros((ts.size, int(receivers.sum())))
    residual[0] = [0.75, -0.25, 2.0]
    image = solver.adjoint(
        residual, domain, receivers, receivers, ts, data_layout="nt_ns"
    )
    expected = np.zeros(shape)
    expected[receivers] = residual[0]
    np.testing.assert_allclose(image, expected, atol=1e-12)


def test_kwave_adjoint_dot_product():
    """
    Numerical adjoint check: <A x, y> = <x, A^T y>.

    Both propagations use the Python backend. The adjoint method includes the
    Appendix-B source/terminal scalings, so this comparison needs no fitted or
    empirical normalization.
    """
    N = (48, 24)
    dx = (1e-4, 1e-4)
    periodic = (False, False)
    cfl = 0.3

    def c(x):
        return 1500 + 0 * x[..., 0]

    domain = geometry.Domain(N=N, dx=dx, c=c, cfl=cfl, periodic=periodic)
    ts = domain.generate_time_domain()
    sensor_mask = jnp.zeros(N)
    sensor_mask = sensor_mask.at[0, :].set(1)
    sensor_mask = sensor_mask.at[:, 0].set(1)
    sensors_all = jnp.ones(N)

    # Exercise the Python forward and adjoint as one operator pair.
    python_kwargs: dict[str, Any] = {**_SOLVER_KWARGS, "backend": "python"}
    solver = KWaveSolver(**python_kwargs)

    x = np.array(jax.random.normal(jax.random.PRNGKey(0), N, dtype=jnp.float32))
    Ax_nt_ns = np.array(solver.forward(p0=x, domain=domain, sensors=sensor_mask, ts=ts))
    Ax = Ax_nt_ns.T
    y = np.array(jax.random.normal(jax.random.PRNGKey(1), Ax.shape, dtype=jnp.float32))

    Aty = np.array(
        solver.adjoint(
            data=y,
            domain=domain,
            sensors=sensors_all,
            sources=sensor_mask,
            ts=ts,
            data_layout="ns_nt",
        )
    )
    Aty = _match_image_shape(Aty, x.shape)

    lhs = float(np.sum(Ax * y))
    rhs = float(np.sum(x * Aty))
    rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), np.finfo(float).eps)

    assert rel_err < 3e-5


def test_kwave_adjoint_dot_product_3d():
    """The same unfitted transpose check must hold for a 3D detector plane."""
    N = (18, 14, 12)
    dx = (1e-4,) * 3
    c0 = 1500.0
    dt = 0.25 * dx[0] / c0
    nt = 36
    domain = geometry.Domain(
        N=N,
        dx=dx,
        c=c0,
        density=1000.0,
        periodic=(False,) * 3,
    )
    ts = np.arange(nt, dtype=float) * dt
    sensor_mask = np.zeros(N)
    sensor_mask[3, :, :] = 1

    grid = np.meshgrid(*(np.arange(n) for n in N), indexing="ij")
    x = np.exp(
        -sum(
            ((grid[axis] - (N[axis] / 2 + 0.15 * axis)) / (2.0 + 0.3 * axis)) ** 2
            for axis in range(3)
        )
    )
    solver = KWaveSolver(
        backend="python",
        device="cpu",
        pml_inside=False,
        pml_size=4,
        smooth_p0=False,
        quiet=True,
    )
    Ax = np.asarray(solver.forward(x, domain, sensor_mask, ts)).T
    rng = np.random.default_rng(8)
    y = rng.standard_normal(Ax.shape)
    y *= np.sin(np.pi * np.arange(nt) / (nt - 1)) ** 2
    Aty = np.asarray(
        solver.adjoint(
            y,
            domain,
            np.ones(N),
            sensor_mask,
            ts,
            data_layout="ns_nt",
        )
    )

    lhs = float(np.vdot(Ax, y).real)
    rhs = float(np.vdot(x, Aty).real)
    rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), np.finfo(float).eps)
    assert rel_err < 1e-6


def test_build_adjoint_source_matches_matlab_shift_sum_fold():
    sensor_data_ns_nt = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )
    p_src = KWaveSolver._build_adjoint_source(sensor_data_ns_nt)

    # MATLAB reference:
    # r = flip(sensor_data, 2)
    # p_adj = [r, 0] + [0, r]
    # p_adj(:, end-1) += p_adj(:, end)
    # p_src = p_adj(:, 1:end-1)
    expected = np.array(
        [
            [3.0, 5.0, 4.0],
            [6.0, 11.0, 13.0],
        ]
    )
    assert np.array_equal(p_src, expected)


def test_cpp_sensor_channels_are_reordered_to_c_order(monkeypatch):
    """A 3D detector plane must not acquire a tangential-axis swap."""
    shape = (2, 3, 4)
    mask = np.zeros(shape, dtype=int)
    mask[0, :, :] = 1
    nt = 5

    flat_f = np.flatnonzero(mask.ravel(order="F"))
    coords_f = np.column_stack(np.unravel_index(flat_f, shape, order="F"))
    channel_code = np.asarray([100 * i + 10 * j + k for i, j, k in coords_f])
    raw_ns_nt = np.repeat(channel_code[:, None], nt, axis=1)

    solver = KWaveSolver(backend="cpp")
    monkeypatch.setattr(
        solver,
        "_run_simulation",
        lambda *args, **kwargs: {"p": raw_ns_nt},
    )
    domain = geometry.Domain(
        N=shape,
        dx=(1.0, 1.0, 1.0),
        c=1.0,
        periodic=(False, False, False),
    )
    out = solver.forward(np.zeros(shape), domain, mask, np.arange(nt, dtype=float))

    coords_c = np.argwhere(mask)
    expected = np.asarray([100 * i + 10 * j + k for i, j, k in coords_c])
    assert np.array_equal(out[0], expected)
    assert np.array_equal(out, np.repeat(expected[None, :], nt, axis=0))


def test_python_sensor_channels_keep_c_order(monkeypatch):
    shape = (2, 3, 4)
    mask = np.zeros(shape, dtype=int)
    mask[0, :, :] = 1
    nt = 3
    expected = np.arange(np.count_nonzero(mask))
    raw_ns_nt = np.repeat(expected[:, None], nt, axis=1)

    solver = KWaveSolver(backend="python")
    monkeypatch.setattr(
        solver,
        "_run_simulation",
        lambda *args, **kwargs: {"p": raw_ns_nt},
    )
    domain = geometry.Domain(
        N=shape,
        dx=(1.0, 1.0, 1.0),
        c=1.0,
        periodic=(False, False, False),
    )
    out = solver.forward(np.zeros(shape), domain, mask, np.arange(nt, dtype=float))
    assert np.array_equal(out, np.repeat(expected[None, :], nt, axis=0))


@requires_kwave_cpp_binary
def test_cpp_and_python_3d_planar_sensor_channels_agree():
    """Integration regression for the C++ Fortran-order channel conversion."""
    N = (14, 12, 10)
    dx = (1e-4,) * 3
    domain = geometry.Domain(
        N=N,
        dx=dx,
        c=1500.0,
        cfl=0.3,
        periodic=(False, False, False),
    )
    ts = domain.generate_time_domain()
    mask = jnp.zeros(N).at[0, :, :].set(1)
    grid = np.meshgrid(*(np.arange(n) for n in N), indexing="ij")
    p0 = np.exp(
        -(
            (grid[0] - 7.2) ** 2 / 5.0
            + (grid[1] - 3.1) ** 2 / 3.0
            + (grid[2] - 7.3) ** 2 / 2.0
        )
    )
    kwargs = dict(
        pml_inside=False,
        pml_size=4,
        smooth_p0=False,
        device="cpu",
        quiet=True,
    )
    cpp = np.asarray(KWaveSolver(**kwargs, backend="cpp").forward(p0, domain, mask, ts))
    python = np.asarray(
        KWaveSolver(**kwargs, backend="python").forward(p0, domain, mask, ts)
    )
    relative_error = np.linalg.norm(cpp - python) / np.linalg.norm(python)
    assert relative_error < 1e-4


def test_default_solver_kwargs():
    solver = KWaveSolver()
    assert solver._solver_kwargs["backend"] == "cpp"
    assert solver._solver_kwargs["pml_inside"] is False
    assert solver._solver_kwargs["smooth_p0"] is False
    assert solver._solver_kwargs["debug"] is False


def test_partial_kwargs_extend_beamax_defaults():
    solver = KWaveSolver(device="gpu")

    assert solver._solver_kwargs["backend"] == "cpp"
    assert solver._solver_kwargs["device"] == "gpu"
    assert solver._solver_kwargs["smooth_p0"] is False


def test_legacy_options_cannot_be_mixed_with_unified_kwargs():
    with pytest.raises(TypeError, match="cannot be mixed"):
        KWaveSolver(simulation_options=object(), backend="python")


def test_legacy_default_scratch_directory_is_delegated_to_kwave():
    solver = KWaveSolver(simulation_options=SimulationOptions())

    assert "data_path" not in solver._solver_kwargs


def test_legacy_custom_scratch_directory_is_retained(tmp_path):
    path = str(tmp_path)
    solver = KWaveSolver(simulation_options=SimulationOptions(data_path=path))

    assert solver._solver_kwargs["data_path"] == path


def test_unified_explicit_system_temp_directory_is_retained():
    path = tempfile.gettempdir()
    solver = KWaveSolver(data_path=path)

    assert solver._solver_kwargs["data_path"] == path


def test_legacy_save_only_preserves_translated_output_path():
    options = SimulationOptions(save_to_disk=True, save_to_disk_exit=True)
    translated = kwave_solver_module.options_to_kwargs(options)
    solver = KWaveSolver(simulation_options=options)

    assert solver._solver_kwargs["save_only"] is True
    assert solver._solver_kwargs.get("data_path") == translated.get("data_path")


def test_execution_options_work_without_simulation_options(monkeypatch):
    execution_options = object()
    monkeypatch.setattr(
        kwave_solver_module,
        "options_to_kwargs",
        lambda simulation, execution: {"backend": "python", "quiet": True},
    )

    solver = KWaveSolver(execution_options=execution_options)

    assert solver._solver_kwargs["backend"] == "python"
    assert solver._solver_kwargs["quiet"] is True
    assert solver._solver_kwargs["smooth_p0"] is False


def test_normalize_kwave_binary_path_accepts_file_and_directory(tmp_path):
    binary = tmp_path / "kspaceFirstOrder-OMP"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")

    assert (
        kwave_solver_module._normalize_kwave_binary_path(binary, device="cpu") == binary
    )
    assert (
        kwave_solver_module._normalize_kwave_binary_path(tmp_path, device="cpu")
        == binary
    )


def test_reused_cpp_data_path_removes_only_stale_input(tmp_path):
    stale_input = tmp_path / "kwave_input.h5"
    existing_output = tmp_path / "kwave_output.h5"
    stale_input.write_bytes(b"old input")
    existing_output.write_bytes(b"old output")

    kwave_solver_module._remove_stale_cpp_input({"data_path": tmp_path})

    assert not stale_input.exists()
    assert existing_output.read_bytes() == b"old output"


def test_cpp_binary_path_prefers_explicit_over_env(tmp_path, monkeypatch):
    explicit_dir = tmp_path / "explicit"
    env_dir = tmp_path / "env"
    explicit_dir.mkdir()
    env_dir.mkdir()
    explicit_binary = explicit_dir / "kspaceFirstOrder-OMP"
    env_binary = env_dir / "kspaceFirstOrder-OMP"
    explicit_binary.write_text("", encoding="utf-8")
    env_binary.write_text("", encoding="utf-8")

    monkeypatch.setenv("BEAMAX_KWAVE_BINARY_PATH", str(env_dir))

    kwargs = {"backend": "cpp", "device": "cpu", "binary_path": str(explicit_dir)}
    selected = kwave_solver_module._configure_cpp_binary_kwargs(kwargs)

    assert selected == explicit_binary
    assert kwargs["binary_path"] == str(explicit_binary)


def test_cpp_binary_path_uses_env_when_no_explicit_path(tmp_path, monkeypatch):
    env_binary = tmp_path / "kspaceFirstOrder-OMP"
    env_binary.write_text("", encoding="utf-8")

    monkeypatch.setenv("BEAMAX_KWAVE_BINARY_PATH", str(tmp_path))

    kwargs = {"backend": "cpp", "device": "cpu"}
    selected = kwave_solver_module._configure_cpp_binary_kwargs(kwargs)

    assert selected == env_binary
    assert kwargs["binary_path"] == str(env_binary)


def test_cpp_binary_path_omits_default_binary_path(tmp_path, monkeypatch):
    monkeypatch.delenv("BEAMAX_KWAVE_BINARY_PATH", raising=False)
    install = Mock()
    monkeypatch.setattr(kwave_solver_module, "install_kwave_metal", install)
    monkeypatch.setattr(
        kwave_solver_module,
        "_default_kwave_binary_path",
        lambda device: tmp_path / "kspaceFirstOrder-OMP",
    )

    kwargs = {"backend": "cpp", "device": "cpu"}
    selected = kwave_solver_module._configure_cpp_binary_kwargs(kwargs)

    assert selected == tmp_path / "kspaceFirstOrder-OMP"
    assert "binary_path" not in kwargs
    install.assert_not_called()


@pytest.mark.parametrize("selection", ["automatic", "environment", "explicit"])
def test_metal_forward_selects_binary_and_gpu_device(tmp_path, monkeypatch, selection):
    installed = tmp_path / "installed-metal"
    install = Mock(return_value=installed)
    monkeypatch.setattr(kwave_solver_module, "metal_supported", lambda: True)
    monkeypatch.setattr(kwave_solver_module, "install_kwave_metal", install)
    monkeypatch.delenv("BEAMAX_KWAVE_BINARY_PATH", raising=False)
    expected = installed
    options = {}
    if selection in ("environment", "explicit"):
        expected = tmp_path / "kspaceFirstOrder-Metal"
        expected.touch()
        monkeypatch.setenv("BEAMAX_KWAVE_BINARY_PATH", str(tmp_path))
    if selection == "explicit":
        expected = tmp_path / "custom-metal"
        expected.touch()
        options["binary_path"] = expected

    domain = geometry.Domain(N=(4, 6), dx=(1.0, 1.0), c=1.0, periodic=(True, True))
    mask = np.zeros(domain.N, dtype=bool)
    mask[1, 3] = True
    ts = np.arange(8, dtype=float)
    run = Mock(return_value={"p": np.arange(8, dtype=float)})
    monkeypatch.setattr(kwave_solver_module, "kspaceFirstOrder", run)

    solver = KWaveSolver(backend="cpp", device="metal", **options)
    install.assert_not_called()
    solver.forward(np.ones(domain.N), domain, mask, ts)
    if selection == "automatic":
        install.assert_called_once_with()
    else:
        install.assert_not_called()
    run.assert_called_once()
    kwargs = run.call_args.kwargs
    assert (kwargs["backend"], kwargs["device"]) == ("cpp", "gpu")
    assert kwargs["binary_path"] == str(expected)


@pytest.mark.parametrize(
    ("options", "backend", "device", "engine"),
    [
        ({}, "cpp", "cpu", "OMP"),
        ({"backend": "python"}, "python", "cpu", None),
        ({"backend": "mac"}, "cpp", "gpu", "Metal"),
        ({"backend": "cpp", "device": "metal"}, "cpp", "gpu", "Metal"),
        ({"backend": "cpp", "device": "gpu"}, "cpp", "gpu", "CUDA"),
    ],
)
@pytest.mark.parametrize("operation", ["forward", "time_reversal", "adjoint"])
def test_selected_backend_handles_each_operator(
    monkeypatch, tmp_path, options, backend, device, engine, operation
):
    domain = geometry.Domain(N=(4, 6), dx=(1.0, 1.0), c=1.0, periodic=(True, True))
    mask = np.ones(domain.N, dtype=bool)
    ts = np.arange(8, dtype=float)
    output = {"p_final": np.ones(domain.N), "p": np.ones((8, mask.size))}
    upstream = Mock(return_value=output)
    adapter = Mock(return_value=output)
    binaries = {name: tmp_path / name for name in ("Metal", "OMP", "CUDA")}
    for binary in binaries.values():
        binary.touch()
    install = Mock(return_value=binaries["Metal"])
    monkeypatch.delenv("BEAMAX_KWAVE_BINARY_PATH", raising=False)
    monkeypatch.setattr(kwave_solver_module, "metal_supported", lambda: True)
    monkeypatch.setattr(kwave_solver_module, "install_kwave_metal", install)
    monkeypatch.setattr(kwave_solver_module, "kspaceFirstOrder", upstream)
    monkeypatch.setattr(kwave_solver_module, "run_native_simulation", adapter)
    monkeypatch.setattr(
        kwave_solver_module,
        "_default_kwave_binary_path",
        lambda device: binaries["CUDA" if device == "gpu" else "OMP"],
    )
    solver = KWaveSolver(**options)
    if operation == "forward":
        solver.forward(np.ones(domain.N), domain, mask, ts)
    else:
        getattr(solver, operation)(
            np.ones((mask.size, ts.size)), domain, mask, mask, ts
        )

    if backend == "cpp" and operation != "forward":
        adapter.assert_called_once()
        upstream.assert_not_called()
        assert Path(adapter.call_args.kwargs["binary_path"]) == binaries[engine]
    else:
        upstream.assert_called_once()
        adapter.assert_not_called()
        kwargs = upstream.call_args.kwargs
        assert (kwargs["backend"], kwargs["device"]) == (backend, device)
        if engine == "Metal":
            assert Path(kwargs["binary_path"]) == binaries[engine]
    assert install.call_count == int(engine == "Metal")


@pytest.mark.parametrize("backend", ["cpp", "mac"])
@pytest.mark.parametrize("option", ["use_sg", "use_kspace"])
@pytest.mark.parametrize("operation", ["forward", "time_reversal", "adjoint"])
def test_native_unsupported_options_are_explicit(backend, option, operation):
    domain = geometry.Domain(N=(4, 6), dx=(1.0, 1.0), c=1.0, periodic=(True, True))
    mask = np.ones(domain.N, dtype=bool)
    ts = np.arange(8, dtype=float)
    with pytest.raises((ValueError, NotImplementedError), match=option):
        solver = KWaveSolver(backend=backend, **{option: False})
        if operation == "forward":
            solver.forward(np.ones(domain.N), domain, mask, ts)
        else:
            getattr(solver, operation)(
                np.ones((mask.size, ts.size)), domain, mask, mask, ts
            )


@pytest.mark.parametrize("operation", ["forward", "time_reversal", "adjoint"])
def test_field_returning_operations_reject_save_only(operation):
    domain = geometry.Domain(N=(4, 6), dx=(1.0, 1.0), c=1.0, periodic=(True, True))
    mask = np.ones(domain.N, dtype=bool)
    ts = np.arange(8, dtype=float)
    with pytest.raises(ValueError, match="save_only"):
        solver = KWaveSolver(save_only=True)
        if operation == "forward":
            solver.forward(np.ones(domain.N), domain, mask, ts)
        else:
            getattr(solver, operation)(
                np.ones((mask.size, ts.size)), domain, mask, mask, ts
            )


def test_mac_rejects_explicit_cpu_device():
    with pytest.raises(ValueError, match="device"):
        KWaveSolver(backend="mac", device="cpu")


def test_metal_install_failure_can_be_retried(tmp_path, monkeypatch):
    monkeypatch.delenv("BEAMAX_KWAVE_BINARY_PATH", raising=False)
    monkeypatch.setattr(kwave_solver_module, "metal_supported", lambda: True)
    binary = tmp_path / "kspaceFirstOrder-Metal"
    install = Mock(side_effect=[OSError("download interrupted"), binary])
    monkeypatch.setattr(kwave_solver_module, "install_kwave_metal", install)
    kwargs = {"device": "metal"}

    with pytest.raises(OSError, match="download interrupted"):
        kwave_solver_module._configure_cpp_binary_kwargs(kwargs)

    assert kwave_solver_module._configure_cpp_binary_kwargs(kwargs) == binary
    assert kwargs == {"device": "gpu", "binary_path": str(binary)}
    assert install.call_count == 2


def test_metal_requires_supported_host(monkeypatch):
    monkeypatch.setattr(kwave_solver_module, "metal_supported", lambda: False)

    with pytest.raises(RuntimeError, match="Apple silicon"):
        kwave_solver_module._select_cpp_binary_path({"device": "metal"})


def test_metal_requires_cpp_backend():
    with pytest.raises(ValueError, match="backend='cpp'"):
        KWaveSolver(backend="python", device="metal")


def test_cpp_backend_has_power_law_absorption_sensitivity():
    import kwave

    binary_path = Path(kwave.BINARY_PATH) / "kspaceFirstOrder-OMP"
    if not binary_path.exists():
        pytest.skip(f"C++ OMP binary is unavailable: {binary_path}")

    N = (32, 32)
    dx = (1e-4, 1e-4)
    ts = jnp.arange(80) * 2e-8

    x = np.arange(N[0])[:, None]
    y = np.arange(N[1])[None, :]
    p0 = np.exp(-((x - 16) ** 2 + (y - 16) ** 2) / (2 * 3**2)).astype(np.float32)

    sensors = jnp.zeros(N, dtype=jnp.int32)
    sensors = sensors.at[4, :].set(1)

    def _domain(alpha_coeff):
        return geometry.Domain(
            N=N,
            dx=dx,
            c=1500.0,
            density=1000.0,
            periodic=(True, True),
            alpha_coeff=alpha_coeff,
            alpha_power=1.5,
        )

    solver_kwargs: dict[str, Any] = {
        **_SOLVER_KWARGS,
        "pml_size": 4,
        "pml_inside": True,
        "num_threads": 1,
    }
    cpp_solver = KWaveSolver(**solver_kwargs)
    python_kwargs: dict[str, Any] = {**solver_kwargs, "backend": "python"}
    py_solver = KWaveSolver(**python_kwargs)

    try:
        cpp_lossless = np.asarray(
            cpp_solver.forward(p0, _domain(0.0), sensors, ts), dtype=float
        )
        cpp_absorbing = np.asarray(
            cpp_solver.forward(p0, _domain(50.0), sensors, ts), dtype=float
        )
    except RuntimeError:
        raise
    except Exception as exc:
        pytest.skip(f"C++ OMP binary could not run: {exc}")

    py_lossless = np.asarray(
        py_solver.forward(p0, _domain(0.0), sensors, ts), dtype=float
    )
    py_absorbing = np.asarray(
        py_solver.forward(p0, _domain(50.0), sensors, ts), dtype=float
    )

    cpp_rel = np.linalg.norm(cpp_absorbing - cpp_lossless) / max(
        np.linalg.norm(cpp_lossless), np.finfo(float).eps
    )
    py_rel = np.linalg.norm(py_absorbing - py_lossless) / max(
        np.linalg.norm(py_lossless), np.finfo(float).eps
    )

    assert py_rel > 1e-2
    assert cpp_rel > 1e-4


def test_coerce_sensor_data_layout_accepts_nt_ns_and_ns_nt():
    source_mask = np.zeros((4, 4))
    source_mask[0, 0] = 1
    source_mask[0, 1] = 1
    ns_nt = np.arange(10).reshape(2, 5)
    nt_ns = ns_nt.T

    out_auto_ns_nt = KWaveSolver._coerce_sensor_data_layout(
        ns_nt, source_mask, data_layout="auto", op_name="test"
    )
    out_auto_nt_ns = KWaveSolver._coerce_sensor_data_layout(
        nt_ns, source_mask, data_layout="auto", op_name="test"
    )
    out_explicit_nt_ns = KWaveSolver._coerce_sensor_data_layout(
        nt_ns, source_mask, data_layout="nt_ns", op_name="test"
    )

    assert np.array_equal(out_auto_ns_nt, ns_nt)
    assert np.array_equal(out_auto_nt_ns, ns_nt)
    assert np.array_equal(out_explicit_nt_ns, ns_nt)


def test_coerce_sensor_data_layout_rejects_mismatched_shapes():
    source_mask = np.zeros((4, 4))
    source_mask[0, :3] = 1
    data = np.zeros((5, 2))

    with pytest.raises(ValueError):
        KWaveSolver._coerce_sensor_data_layout(
            data, source_mask, data_layout="auto", op_name="test"
        )
