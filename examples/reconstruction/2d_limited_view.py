"""Compare k-Wave, MSGB and Hybrid reconstructions of a square from one face or a semicircle.

Example extras: kwave,viz-mpl
Example smoke: false
"""

# %% Import Beamax
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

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


# %% Plot the sensor data and the reconstructions
FIGURE_WIDTH = 140 / 25.4  # Inches.
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.formatter.use_mathtext": True,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "image.cmap": "viridis",
}
NAMES = {
    "k-Wave": r"\mathrm{k\text{-}Wave}",
    "MSGB": r"\mathrm{MSGB}",
    "Hybrid": r"\mathrm{Hybrid}",
}


def compact_colorbar(bar):
    """Use a shared power of ten when the ticks need more than two decimals."""
    ticks = np.asarray(bar.get_ticks())
    if np.any(np.abs(ticks - ticks.round(2)) > 1e-12 * np.abs(ticks).max()):
        formatter = ScalarFormatter(useMathText=True, useOffset=False)
        formatter.set_powerlimits((0, 0))
        bar.formatter = formatter
        bar.update_ticks()


@plt.rc_context(STYLE)
def plot_sensor_data(sensor_data, ts, aperture):
    """Show the k-Wave sensor data, each solver's difference from it, and one trace."""
    reference = sensor_data["k-Wave"]
    others = [name for name in sensor_data if name != "k-Wave"]
    differences = {name: reference - sensor_data[name] for name in others}
    data_norm = Normalize(
        min(d.min() for d in sensor_data.values()),
        max(d.max() for d in sensor_data.values()),
    )
    limit = max(np.abs(d).max() for d in differences.values())
    difference_norm = Normalize(-limit, limit)
    extent = (0, aperture, float(ts[-1]), float(ts[0]))

    fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_WIDTH * 7 / 9))
    grid = fig.add_gridspec(
        2, 1 + len(others), height_ratios=(1, 0.75), hspace=0.2, wspace=0.15
    )
    axes = [fig.add_subplot(grid[0, j]) for j in range(1 + len(others))]
    image = axes[0].imshow(reference, extent=extent, aspect="auto", norm=data_norm)
    axes[0].set(title=r"$g^{\mathrm{k\text{-}Wave}}$", xlabel=r"$x_{s}$", ylabel="t")
    for ax, name in zip(axes[1:], others):
        difference = ax.imshow(
            differences[name],
            extent=extent,
            aspect="auto",
            norm=difference_norm,
            cmap="RdBu_r",
        )
        ax.set_title(rf"$g^{{{NAMES['k-Wave']}}} - g^{{{NAMES[name]}}}$")
    for ax in axes:
        ax.set(xticks=[], yticks=[])
    left = make_axes_locatable(axes[0]).append_axes("left", size="7%", pad=0.22)
    fig.colorbar(image, cax=left)
    left.yaxis.set_ticks_position("left")
    right = make_axes_locatable(axes[-1]).append_axes("right", size="7%", pad=0.2)
    compact_colorbar(fig.colorbar(difference, cax=right))

    # Mark the interior detector where k-Wave and MSGB differ most.
    worst = np.abs(differences["MSGB"]).max(axis=0)
    receiver = 1 + int(np.argmax(worst[1:-1]))
    position = np.linspace(0, aperture, reference.shape[1])[receiver]
    for ax in axes:
        line = ax.axvline(position, ls="--", lw=0.9, color="k", zorder=5)
        line.set_path_effects([pe.Stroke(linewidth=1.6, foreground="k"), pe.Normal()])

    ax = fig.add_subplot(grid[1, :])
    ax.plot(ts, reference[:, receiver], label="k-Wave", lw=1.5)
    for name in others:
        ax.plot(ts, sensor_data[name][:, receiver], "--", label=name, lw=1.5)
    ax.set(xlabel="t", ylabel=r"$g(x_{s},t)$")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.4)
    return fig


@plt.rc_context(STYLE)
def plot_reconstructions(p0, reversals, adjoints, positions, grid_size):
    """Show p0, each time reversal and each adjoint on one colour scale."""
    names = list(reversals)
    # Scale every adjoint by the factor that best fits the k-Wave adjoint to p0.
    scale = np.vdot(adjoints["k-Wave"], p0) / np.vdot(
        adjoints["k-Wave"], adjoints["k-Wave"]
    )
    adjoints = {name: scale * field for name, field in adjoints.items()}
    fields = [p0, *reversals.values(), *adjoints.values()]
    vmin, vmax = min(f.min() for f in fields), max(f.max() for f in fields)
    extent = (0, grid_size[0], 0, grid_size[1])
    xs = np.linspace(0, grid_size[0], p0.shape[0])
    ys = np.linspace(0, grid_size[1], p0.shape[1])

    # Profile the interior column with the largest RMS difference from k-Wave.
    errors = [
        np.abs(group[name] - group["k-Wave"])
        for group in (reversals, adjoints)
        for name in names
        if name != "k-Wave"
    ]
    rms = np.sqrt(np.mean(np.square(errors), axis=2)).max(axis=0)
    margin = max(1, int(np.ceil(0.05 * rms.size)))
    column = margin + int(np.argmax(rms[margin:-margin]))

    columns = len(names) + 1
    fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_WIDTH / 0.92))
    grid = fig.add_gridspec(
        4,
        columns,
        height_ratios=(1, 1, 0.62, 0.62),
        left=0.075,
        right=0.90,
        bottom=0.08,
        top=0.95,
        hspace=0.42,
        wspace=0.08,
    )
    rows = (
        [(p0, r"$p_0$")]
        + [(reversals[n], rf"$p_{{\mathrm{{TR}}}}^{{{NAMES[n]}}}$") for n in names],
        [None]
        + [(adjoints[n], rf"$p_{{\mathrm{{Adj}}}}^{{{NAMES[n]}}}$") for n in names],
    )
    for row, panels in enumerate(rows):
        for j, panel in enumerate(panels):
            ax = fig.add_subplot(grid[row, j])
            ax.set(xticks=[], yticks=[])
            if panel is None:
                ax.axis("off")
                continue
            image = ax.imshow(
                panel[0].T,
                origin="lower",
                extent=extent,
                vmin=vmin,
                vmax=vmax,
                aspect="equal",
            )
            ax.set_title(panel[1])
            ax.scatter(*np.asarray(positions).T, s=4, c="red", marker="^", linewidths=0)
            ax.axvline(xs[column], color="k", lw=1.0, ls="--")
            if row == 0:
                top = ax
    fig.canvas.draw()
    box = top.get_position()
    fig.colorbar(image, cax=fig.add_axes([0.92, box.y0, 0.014, box.height]))

    ax_tr = fig.add_subplot(grid[2, :])
    ax_adj = fig.add_subplot(grid[3, :], sharex=ax_tr, sharey=ax_tr)
    styles = (
        ("-", "black", 1.8),
        ("-", "C0", 1.3),
        ("--", "C1", 1.3),
        (":", "C2", 1.3),
    )
    for ax, group, op in ((ax_tr, reversals, "TR"), (ax_adj, adjoints, "Adj")):
        lines = [(p0, r"$p_0$")] + [
            (group[n], rf"$p_{{\mathrm{{{op}}}}}^{{{NAMES[n]}}}$") for n in names
        ]
        for (field, label), (ls, color, lw) in zip(lines, styles):
            ax.plot(ys, field[column], ls=ls, color=color, lw=lw, label=label)
        ax.grid(True, alpha=0.35)
        ax.legend(
            ncol=len(lines),
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            frameon=False,
            columnspacing=1.0,
            handletextpad=0.45,
        )
    ax_tr.set_ylabel(r"$A^{\mathrm{TR}}$")
    ax_tr.tick_params(labelbottom=False)
    ax_adj.set(xlabel="y [m]", ylabel=r"$A^{\mathrm{adj}}$")
    return fig


# %% Show and save a figure
def finish(fig, name):
    out = Path("plots/reconstruction") / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    if "inline" in plt.get_backend().lower():
        plt.show()
    plt.close(fig)
    print(f"Saved {out}")


def main():
    # %% Define the grid and the medium
    domain = Domain(N=(128, 128), dx=(1e-4, 1e-4), periodic=(False, False), c=1500.0)

    # %% Make the initial pressure: a uniform square
    p0 = np.zeros(domain.N)
    side = slice(domain.N[0] // 4, 3 * domain.N[0] // 4)
    p0[side, side] = 1.0

    # %% Choose the aperture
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
    print(f"MSGB device: {jax.default_backend()} | k-Wave: Python on CPU")
    acquisition = dict(detectors=detectors, ts=ts)
    sensor_data = {
        "k-Wave": timed("k-Wave forward", kwave.forward, p0, domain, **acquisition),
        "MSGB": timed(
            "MSGB forward", msgb.forward, p0, domain, **acquisition, wpt=image_wpt
        ),
        "Hybrid": timed(
            "Hybrid forward", hybrid.forward, p0, domain, **acquisition, wpt=image_wpt
        ),
    }

    # %% Prepare the measured sensor data
    padded, chart = detectors.prepare_open_data(
        sensor_data["k-Wave"], padding=(pad,), taper=(taper,)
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
        ("Forward", sensor_data),
        ("Time reversal", reversals),
        ("Adjoint", adjoints),
    ):
        print(
            f"{operation} relative L2 difference from k-Wave | "
            f"MSGB {utils.rel_l2(fields['k-Wave'], fields['MSGB']):.1%} | "
            f"Hybrid {utils.rel_l2(fields['k-Wave'], fields['Hybrid']):.1%}"
        )

    # %% Check which edges each reconstruction recovers
    jumps = {
        name: edge_jumps(image, side.start, side.stop)
        for name, image in reversals.items()
    }
    print("edge      " + "".join(f"{name:>9s}" for name in jumps))
    for edge in ("left", "right", "bottom", "top"):
        print(f"{edge:<10s}" + "".join(f"{jumps[name][edge]:9.2f}" for name in jumps))

    # %% Plot the sensor data
    finish(plot_sensor_data(sensor_data, ts, lengths.sum()), "2d_limited_view_forward")

    # %% Plot the reconstructions
    finish(
        plot_reconstructions(p0, reversals, adjoints, positions, domain.grid_size),
        "2d_limited_view_reconstruction",
    )


if __name__ == "__main__":
    main()
