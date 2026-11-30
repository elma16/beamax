"""Compare k-Wave, MSGB and Hybrid reconstructions of a square from one face or a semicircle.

Example extras: kwave,viz-mpl
Example smoke: false
"""

# %% Import Beamax
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

from beamax import Domain, DyadicDecomposition, MSWPT, utils
from beamax.gb.gb_solvers import solve_hom_diag
from beamax.solvers import HybridBackend, HybridSolver, KWaveSolver, MSGBSolver
from beamax.surfaces import DetectorSurface

jax.config.update("jax_enable_x64", True)


# %% Measure how much of each edge a reconstruction recovers
# An edge sends its sound along its normal, so a detector records it only if
# the detector lies on that normal. Average the reconstruction just inside and
# just outside each edge of the square, away from the corners: the difference
# is 1 for a perfect edge and about 0.5 for an edge seen from one side only.
def edge_jumps(image, start, stop, depth=3):
    """Return the jump across the left, right, bottom and top edges."""
    middle = slice(start + 8, stop - 8)
    inner, outer = (start + depth, stop - 1 - depth), (start - depth, stop + depth - 1)
    return {
        "left": image[inner[0], middle].mean() - image[outer[0], middle].mean(),
        "right": image[inner[1], middle].mean() - image[outer[1], middle].mean(),
        "bottom": image[middle, inner[0]].mean() - image[middle, outer[0]].mean(),
        "top": image[middle, inner[1]].mean() - image[middle, outer[1]].mean(),
    }


# %% Time a solve
def timed(label, solve, *args, **kwargs):
    start = perf_counter()
    result = np.asarray(solve(*args, **kwargs))  # Wait for the solve to finish.
    print(f"{label:<22} {perf_counter() - start:6.2f} s")
    return result


# %% Plot the acquisition and the reconstructions
# One column per solver. The rows show the recorded pressure, time reversal and
# the adjoint; the left column shows p0, the trace at the marked detector and a
# time-reversal profile along the dashed line.
SOLVER_NAMES = {
    "k-Wave": r"\mathrm{k\text{-}Wave}",
    "MSGB": r"\mathrm{MSGB}",
    "Hybrid": r"\mathrm{Hybrid}",
}


def plot_comparison(
    p0,
    domain,
    positions,
    ts,
    records,
    reversals,
    adjoints,
    *,
    receiver,
    column,
    elements,
    symbol,
):
    n = len(records)
    fig, grid = plt.subplots(
        3,
        n + 2,
        figsize=(2.8 * (n + 1) + 0.3, 8.4),
        layout="constrained",
        width_ratios=(1,) * (n + 1) + (0.05,),
    )
    axes = grid[:, : n + 1]
    grid_step = domain.dx[0] * 1e3
    extent = (-grid_step / 2, (p0.shape[0] - 0.5) * grid_step) * 2
    receiver_x, receiver_y = np.asarray(positions).T * 1e3
    sensor_markers = dict(s=4, c="red", marker="^", linewidths=0)
    element_step = elements[1] - elements[0]
    times = np.asarray(ts) * 1e6
    time_step = times[1] - times[0]
    trace_extent = (
        elements[0] - element_step / 2,
        elements[-1] + element_step / 2,
        times[-1] + time_step / 2,
        -time_step / 2,
    )
    profile_x = column * grid_step
    profile_y = np.arange(p0.shape[1]) * grid_step
    axes[0, 0].imshow(p0.T, extent=extent, origin="lower", cmap="viridis")
    axes[0, 0].scatter(receiver_x, receiver_y, **sensor_markers)
    axes[0, 0].scatter(
        receiver_x[receiver],
        receiver_y[receiver],
        s=24,
        c="red",
        marker="^",
        edgecolors="black",
        linewidths=0.8,
    )
    axes[0, 0].set_title(r"$p_0$")

    axes[2, 0].plot(profile_y, p0[column], "k-", lw=1.6, label=r"$p_0$")
    for (name, record), style in zip(records.items(), ("-", "--", ":")):
        axes[1, 0].plot(times, record[:, receiver], style, label=name)
        axes[2, 0].plot(profile_y, reversals[name][column], style, label=name)
    axes[1, 0].set(xlabel=r"$t$", ylabel=rf"$g({symbol}_\ast,t)$")
    axes[1, 0].legend(frameon=False, fontsize="small")
    axes[2, 0].set(xlabel=r"$y$", ylabel=r"$p_{\mathrm{TR}}(x_\ast,y)$")
    axes[2, 0].legend(frameon=False, fontsize="small")

    groups = (
        ("g", records),
        (r"p_{\mathrm{TR}}", reversals),
        (r"p_{\mathrm{adj}}", adjoints),
    )
    for row, (field_symbol, fields) in enumerate(groups):
        vmin = min(np.min(field) for field in fields.values())
        vmax = max(np.max(field) for field in fields.values())
        for ax, (name, field) in zip(axes[row, 1:], fields.items()):
            panel = ax.imshow(
                field if row == 0 else field.T,
                extent=trace_extent if row == 0 else extent,
                origin="upper" if row == 0 else "lower",
                aspect="auto" if row == 0 else "equal",
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
            )
            ax.set_title(rf"${field_symbol}^{{{SOLVER_NAMES[name]}}}$")
            if row == 0:
                ax.axvline(elements[receiver], color="black", lw=0.8, ls="--")
            else:
                ax.scatter(receiver_x, receiver_y, **sensor_markers)
            if row == 1:
                ax.axvline(profile_x, color="black", lw=0.8, ls="--")
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-3, 3))
        fig.colorbar(panel, cax=grid[row, -1], format=fmt)
    axes[0, 1].set(xlabel=rf"${symbol}$", ylabel=r"$t$")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.set_box_aspect(1)
    return fig


def main():
    # %% Define the grid and the medium
    domain = Domain(N=(128, 128), dx=(1e-4, 1e-4), periodic=(False, False), c=1500.0)

    # %% Make the initial pressure: a uniform square
    # A 6.4 mm square in the middle of the image. Its sharp edges carry every
    # direction the aperture might miss.
    p0 = np.zeros(domain.N)
    side = slice(domain.N[0] // 4, 3 * domain.N[0] // 4)
    p0[side, side] = 1.0

    # %% Choose the aperture
    # A planar sensor covering the left face: 128 elements, 0.1 mm apart.
    # Uncomment the semicircle to place 128 elements on the left half of a 6 mm
    # ring instead. They are 0.15 mm apart, so each has its own grid node.
    detectors = DetectorSurface.plane(
        2, axis=0, value=0.0, spacing=(1e-4,), shape=(128,), front=1
    )
    # detectors = DetectorSurface.arc((6.4e-3, 6.4e-3), 6e-3, np.pi / 2, 3 * np.pi / 2, 128)
    positions = np.asarray(detectors.positions())
    # The wave-packet transform treats the detector axis as periodic. Taper the
    # outer 4 elements and add silent ones at each end up to 256 channels, so
    # the two ends of the aperture are not joined.
    pad, taper = (256 - detectors.num_sensors) // 2, 4
    real = slice(pad, pad + detectors.num_sensors)

    # %% Configure the three solvers
    # k-Wave uses its Python backend with a 20-cell absorbing layer outside the
    # grid. MSGB keeps the 2,048 largest wave packets. Hybrid sends packets with
    # centre frequencies below 16 Fourier bins to k-Wave and the rest to MSGB.
    ts = jnp.linspace(0.0, 12e-6, 512)
    image_wpt = MSWPT(
        DyadicDecomposition(3, domain.N, (4, 8, 16), (1, 1)), 2, "rectangular_mirror"
    )
    kwave = KWaveSolver(
        backend="python", pml_size=20, pml_inside=False, smooth_p0=False, quiet=True
    )
    msgb = MSGBSolver(
        thr=2048,
        thr_strat="top_n",
        batch_size=256,
        input_type="spatial",
        ode_solver=solve_hom_diag,
        sum_method="scan_real",
    )

    # %% Map the detectors to grid nodes for the k-Wave inverses
    # k-Wave injects the time-reversed data on grid nodes. The linear array lies
    # on nodes; an arc is moved to the nearest ones. The adjoint weights each
    # detector by the length of aperture it covers.
    snapped = detectors.to_mask(domain, snap=True)
    moved = np.linalg.norm(snapped.realized_positions - positions, axis=1).max()
    print(f"Largest detector move for the k-Wave inverses: {moved * 1e3:.3f} mm")
    lengths = np.asarray(detectors.area_element(detectors.params_flat()))
    lengths = lengths * np.prod(detectors.spacing)

    def kwave_inverse(solve, data, **options):
        """Run a k-Wave inverse on the real detectors, in grid-node order."""
        data = np.asarray(data)
        if data.shape[1] != detectors.num_sensors:
            data = data[:, real]  # Drop the silent padding channels.
        return solve(
            data[:, snapped.chart_to_mask],
            domain,
            detectors=snapped.binary_mask,
            ts=ts,
            **options,
        )

    def kwave_adjoint(data):
        return kwave_inverse(
            kwave.adjoint,
            data,
            pairing="surface_area",
            element_measures=lengths[snapped.chart_to_mask],
        )

    hybrid = HybridSolver(
        hf_solver=msgb,
        lf_backend=HybridBackend(
            forward=HybridBackend.from_beamax_solver(kwave).forward,
            time_reversal=lambda data, _: kwave_inverse(kwave.time_reversal, data),
            adjoint=lambda data, _: kwave_adjoint(data),
            detector_api=True,
            name="k-Wave on grid nodes",
        ),
        cutoff_freq=16.0,
        downsample=False,
    )

    # %% Record the pressure with each solver
    # 512 samples over 12 µs, long enough for sound from every segment to arrive.
    print(f"MSGB device: {jax.default_backend()} | k-Wave: Python on CPU")
    acquisition = dict(detectors=detectors, ts=ts)
    records = {
        "k-Wave": timed("k-Wave forward", kwave.forward, p0, domain, **acquisition),
        "MSGB": timed(
            "MSGB forward", msgb.forward, p0, domain, **acquisition, wpt=image_wpt
        ),
        "Hybrid": timed(
            "Hybrid forward", hybrid.forward, p0, domain, **acquisition, wpt=image_wpt
        ),
    }

    # %% Prepare the measured record
    # Every inverse starts from the k-Wave record, tapered at both ends. MSGB
    # and Hybrid also need the padded channels and the matching padded chart.
    padded, chart = detectors.prepare_open_data(
        records["k-Wave"], padding=(pad,), taper=(taper,)
    )
    tapered = np.asarray(padded)[:, real]
    data_wpt = MSWPT(
        DyadicDecomposition(
            3, padded.shape, (4, 8, 16), (padded.shape[0] // padded.shape[1], 1)
        ),
        2,
        "rectangular_mirror",
    )
    inverse = dict(detectors=chart, ts=ts, data_wpt=data_wpt)

    # %% Reconstruct by time reversal and by the adjoint
    reversals = {
        "k-Wave": timed(
            "k-Wave time reversal", kwave_inverse, kwave.time_reversal, tapered
        ),
        "MSGB": timed(
            "MSGB time reversal", msgb.time_reversal, padded, domain, **inverse
        ),
        "Hybrid": timed(
            "Hybrid time reversal", hybrid.time_reversal, padded, domain, **inverse
        ),
    }
    adjoints = {
        "k-Wave": timed("k-Wave adjoint", kwave_adjoint, tapered),
        "MSGB": timed(
            "MSGB adjoint",
            msgb.adjoint,
            padded,
            domain,
            **inverse,
            pairing="surface_area",
        ),
        "Hybrid": timed(
            "Hybrid adjoint",
            hybrid.adjoint,
            padded,
            domain,
            **inverse,
            pairing="surface_area",
        ),
    }
    for operation, fields in (
        ("Forward", records),
        ("Time reversal", reversals),
        ("Adjoint", adjoints),
    ):
        print(
            f"{operation} relative L2 difference from k-Wave | "
            f"MSGB {utils.rel_l2(fields['k-Wave'], fields['MSGB']):.1%} | "
            f"Hybrid {utils.rel_l2(fields['k-Wave'], fields['Hybrid']):.1%}"
        )

    # %% Check which edges each reconstruction recovers
    # The planar sensor lies on the normals of the left and right edges only, so
    # the top and bottom edges disappear. The semicircle also faces the top and
    # bottom edges and recovers most of their jump.
    jumps = {
        name: edge_jumps(image, side.start, side.stop)
        for name, image in reversals.items()
    }
    print("edge      " + "".join(f"{name:>9s}" for name in jumps))
    for edge in ("left", "right", "bottom", "top"):
        print(f"{edge:<10s}" + "".join(f"{jumps[name][edge]:9.2f}" for name in jumps))

    # %% Plot the acquisition and the reconstructions
    # The marked detector is where k-Wave and MSGB differ most. The profile runs
    # along y through the middle of the square, across its top and bottom edges.
    fig = plot_comparison(
        p0,
        domain,
        positions,
        ts,
        records,
        reversals,
        adjoints,
        receiver=int(
            np.argmax(np.linalg.norm(records["k-Wave"] - records["MSGB"], axis=0))
        ),
        column=domain.N[0] // 2,
        elements=np.arange(detectors.num_sensors),
        symbol="n",
    )
    out = Path("plots/reconstruction/2d_limited_view.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if "inline" in plt.get_backend().lower():
        plt.show()
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
