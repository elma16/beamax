"""Simulate ring photoacoustic data with k-Wave and MSGB, and reconstruct it using time reversal and the adjoint.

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
from matplotlib import rc_context
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

from beamax import Domain, DyadicDecomposition, MSWPT, utils
from beamax.gb.gb_solvers import solve_hom_diag
from beamax.plotter import plot_mswpt_coeffs
from beamax.solvers import KWaveSolver, MSGBSolver
from beamax.surfaces import DetectorSurface
from beamax.transforms import compute_frames

jax.config.update("jax_enable_x64", True)


def main():
    # %% Set up the grid and detector ring
    domain = Domain(N=(128, 128), dx=(1e-4, 1e-4), periodic=(False, False), c=1500.0)
    centre, radius = (6.4e-3, 6.4e-3), 6.0e-3
    ring = DetectorSurface.circle(centre, radius, n=256)
    arc_length = 2 * np.pi * radius / ring.num_sensors

    # %% Make the initial pressure from two wave packets
    # Put a 2 mm wavelength packet at the centre and a 0.25 mm packet to one side.
    def packet(tiles, box, translation):
        """Return the spatial wave packet for a frequency box and a translation."""
        spectrum = compute_frames(
            tiles, box, jnp.array(translation), tiles.fourier_meshgrid, 2, "none"
        )
        return utils.unitary_ifft(spectrum)

    tiles = DyadicDecomposition(2, domain.N, (4, 16), (1, 1))
    packets = (packet(tiles, 13, (4, 4)), packet(tiles, 39, (8, 11)))
    low, high = (np.asarray((p / jnp.max(jnp.abs(p))).T.real) for p in packets)
    p0 = low + high
    outside = np.linalg.norm(np.asarray(domain.grid) - centre, axis=-1) >= radius
    print(f"Largest |p0| on or outside the ring: {np.abs(p0[outside]).max():.0e}")
    ts = jnp.linspace(0.0, 8.8e-6, 512)

    # %% Configure k-Wave and the multiscale Gaussian beam solver
    # k-Wave is a grid solver, so it records and reconstructs at the grid nodes
    # nearest the ring, at most 0.06 mm away.
    kwave = KWaveSolver(
        backend="python", pml_size=20, pml_inside=False, smooth_p0=False, quiet=True
    )
    nodes = ring.to_mask(domain, snap=True)

    def kwave_inverse(solve, data, **options):
        data = np.asarray(data)[:, nodes.chart_to_mask]
        return solve(data, domain, detectors=nodes.binary_mask, ts=ts, **options)

    budget = 2048
    image_wpt = MSWPT(tiles, 2, "rectangular_mirror")
    data_wpt = MSWPT(
        DyadicDecomposition(3, (len(ts), ring.num_sensors), (4, 8, 16), (2, 1)),
        2,
        "rectangular_mirror",
    )
    msgb = MSGBSolver(
        thr=budget,
        thr_strat="top_n",
        batch_size=256,
        input_type="spatial",
        ode_solver=solve_hom_diag,
        sum_method="scan_real",
    )

    # %% Simulate the measurements
    # Compare the two forward solvers at the same grid nodes. MSGB also
    # records at the ring itself, and reconstructs that sensor data.
    def timed(label, solve, *args, **kwargs):
        start = perf_counter()
        result = np.asarray(solve(*args, **kwargs))  # Wait for the solve to finish.
        print(f"{label:<22} {perf_counter() - start:6.2f} s")
        return result

    sensor_data = {
        "k-Wave": timed(
            "k-Wave forward",
            kwave.forward,
            p0,
            domain,
            detectors=nodes.binary_mask,
            ts=ts,
        )[:, nodes.mask_to_chart],
        "MSGB": timed(
            "MSGB forward",
            msgb.forward,
            p0,
            domain,
            jnp.asarray(nodes.realized_positions),
            ts,
            image_wpt,
        ),
    }
    measured = timed(
        "MSGB at the ring",
        msgb.forward,
        p0,
        domain,
        detectors=ring,
        ts=ts,
        wpt=image_wpt,
    )

    # %% Reconstruct by time reversal and by the adjoint
    # Each solver reconstructs its own sensor data.
    inverse = dict(detectors=ring, ts=ts, data_wpt=data_wpt)
    reversals = {
        "k-Wave": timed(
            "k-Wave time reversal",
            kwave_inverse,
            kwave.time_reversal,
            sensor_data["k-Wave"],
        ),
        "MSGB": timed(
            "MSGB time reversal", msgb.time_reversal, measured, domain, **inverse
        ),
    }
    adjoints = {
        "k-Wave": timed(
            "k-Wave adjoint",
            kwave_inverse,
            kwave.adjoint,
            sensor_data["k-Wave"],
            pairing="surface_area",
            element_measures=arc_length,
        ),
        "MSGB": timed("MSGB adjoint", msgb.adjoint, measured, domain, **inverse),
    }

    # %% Compare the MSGB sensor data with k-Wave
    difference = utils.rel_l2(sensor_data["k-Wave"], sensor_data["MSGB"])
    print(f"Forward: MSGB differs from k-Wave by {difference:.1%}")

    # %% Check how much of each packet each reconstruction recovers
    # A packet recovery score of 1 matches its original amplitude. Scale both
    # adjoints by the factor that best fits the k-Wave adjoint to p0, then
    # measure relative L2 error within 5.5 mm of the centre.
    inside = np.linalg.norm(np.asarray(domain.grid) - centre, axis=-1) < 5.5e-3
    reference = adjoints["k-Wave"]
    scale = np.vdot(reference, p0) / np.vdot(reference, reference)
    for operation, images, factor in (
        ("TR", reversals, 1.0),
        ("Adjoint", adjoints, scale),
    ):
        for solver, image in images.items():
            image = factor * image
            amplitudes = [np.vdot(image, p) / np.vdot(p, p) for p in (low, high)]
            error = np.linalg.norm((image - p0)[inside]) / np.linalg.norm(p0[inside])
            print(
                f"{operation:<8}{solver:<7} low {amplitudes[0]:.2f} | "
                f"high {amplitudes[1]:.2f} | error inside the ring {error:.1%}"
            )

    # %% Reconstruct a region of interest
    roi = domain.grid[32:96, 32:96]
    zoom = timed(
        "MSGB region of interest",
        msgb.time_reversal,
        measured,
        domain,
        **inverse,
        eval_points=roi,
    )
    print(f"Region of interest: {zoom.shape}")

    # %% Define the plotting helpers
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

    @rc_context(STYLE)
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
        axes[0].set(
            title=r"$g^{\mathrm{k\text{-}Wave}}$", xlabel=r"$x_{s}$", ylabel="t"
        )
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
            line.set_path_effects(
                [pe.Stroke(linewidth=1.6, foreground="k"), pe.Normal()]
            )

        ax = fig.add_subplot(grid[1, :])
        ax.plot(ts, reference[:, receiver], label="k-Wave", lw=1.5)
        for name in others:
            ax.plot(ts, sensor_data[name][:, receiver], "--", label=name, lw=1.5)
        ax.set(xlabel="t", ylabel=r"$g(x_{s},t)$")
        ax.legend(frameon=False)
        ax.grid(True, alpha=0.4)
        return fig

    @rc_context(STYLE)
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
                ax.scatter(
                    *np.asarray(positions).T, s=4, c="red", marker="^", linewidths=0
                )
                ax.axvline(xs[column], color="k", lw=1.0, ls="--")
                if row == 0:
                    top = ax
        fig.canvas.draw()
        box = top.get_position()
        fig.colorbar(image, cax=fig.add_axes((0.92, box.y0, 0.014, box.height)))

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

    def finish(fig, name):
        out = Path("plots/quickstart") / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
        if "inline" in plt.get_backend().lower():
            plt.show()
        plt.close(fig)
        print(f"Saved {out}")

    # %% Plot the reconstructions
    finish(
        plot_reconstructions(
            p0, reversals, adjoints, ring.positions(), domain.grid_size
        ),
        "2d_ring_quickstart_reconstruction",
    )

    # %% Plot the sensor data
    finish(
        plot_sensor_data(sensor_data, ts, 2 * np.pi * radius),
        "2d_ring_quickstart_forward",
    )

    # %% Set up the coefficient plots
    SETUP_STYLE = {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.formatter.use_mathtext": True,
        "axes.linewidth": 0.8,
        "image.cmap": "viridis",
    }

    def dense_coefficients(wpt, coeffs):
        """Arrange packed coefficients on a dense mosaic for plotting."""
        tiling = wpt.dyadic_decomp
        shape = tuple(wpt.redundancy * n for n in tiling.N)
        centres = (
            wpt.redundancy * np.asarray(tiling.centres_ndim) + np.array(shape) // 2
        )
        coeffs = np.asarray(coeffs)
        mosaic = np.zeros(shape, dtype=coeffs.dtype)
        for level, box_shape in enumerate(wpt.coeff_shapes):
            box_start, box_end = wpt.boxes_cumsum[level : level + 2]
            coeff_start, coeff_end = wpt.coeffs_cumsum[level : level + 2]
            _, height, width = box_shape
            boxes = coeffs[coeff_start:coeff_end].reshape(box_shape)
            for (x, y), box in zip(centres[box_start:box_end], boxes):
                i, j = x - height // 2, y - width // 2
                mosaic[i : i + height, j : j + width] = box
        return mosaic

    def plot_setup_geometry(ax_c, ax_p0, p0, domain, ring):
        """Draw the sound speed and the initial pressure with the detectors."""
        speed = ax_c.imshow(np.asarray(domain.sound_speed_array).T, origin="lower")
        ax_c.set_title(r"$c(\mathbf{x})$")
        source = ax_p0.imshow(np.asarray(p0).T, origin="lower")
        receiver_x, receiver_y = (np.asarray(ring.positions()) / domain.dx).T
        ax_p0.scatter(receiver_x, receiver_y, s=5, c="red", marker="^", linewidths=0)
        ax_p0.set_title(r"$p_0$")
        return speed, source

    @rc_context(SETUP_STYLE)
    def plot_forward_setup(p0, domain, ring, image_wpt, budget):
        """Show p0, its coefficient mosaic and the error of keeping `budget` packets."""
        coeffs = image_wpt.forward(jnp.asarray(p0), input_type="spatial")
        indices = jnp.argsort(-jnp.abs(coeffs), stable=True)[:budget]
        selected = jnp.zeros_like(coeffs).at[indices].set(coeffs[indices])
        nominal = MSWPT(image_wpt.dyadic_decomp, image_wpt.redundancy, "none")
        difference = np.asarray(
            nominal.inverse(selected, output_type="spatial").real - p0
        )

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(FIGURE_WIDTH, FIGURE_WIDTH / 1.05),
            gridspec_kw={"wspace": 0.35, "hspace": 0.35},
        )
        ax_c, ax_p0, ax_coeffs, ax_diff = axes.flat
        speed, source = plot_setup_geometry(ax_c, ax_p0, p0, domain, ring)
        mosaic = plot_mswpt_coeffs(
            ax_coeffs,
            dense_coefficients(image_wpt, coeffs),
            image_wpt.dyadic_decomp,
            log_scale=True,
        )
        ax_coeffs.set(title=r"$\log |c_\gamma|$", aspect="equal")
        limit = np.max(np.abs(difference))
        error = ax_diff.imshow(
            difference.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit
        )
        ax_diff.set_title(r"$p_0^{\mathrm{GB}} - p_0$")

        for ax, panel in zip(axes.flat, (speed, source, mosaic, error)):
            ax.set(xticks=[], yticks=[])
            cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.1)
            bar = fig.colorbar(panel, cax=cax)
            if ax is ax_c:
                bar.set_ticks([float(domain.c)])
            elif ax is ax_diff:
                fmt = ScalarFormatter(useMathText=True, useOffset=False)
                fmt.set_powerlimits((0, 0))
                bar.formatter = fmt
                bar.update_ticks()
        return fig

    @rc_context(SETUP_STYLE)
    def plot_inverse_setup(p0, domain, ring, ts, sensor_data, data_wpt, arc_length):
        """Show the (time, angle) sensor data and its coefficient mosaic with the light cone."""
        coeffs = data_wpt.forward(jnp.asarray(sensor_data), input_type="spatial")
        width = 0.97 * FIGURE_WIDTH
        aspect = 0.64
        fig = plt.figure(figsize=(width, width / aspect))

        # Square panels on top and two full-width 2:1 panels below.
        left, right = 0.08, 0.92
        bar_width, bar_gap, mid_gap = 0.02, 0.015, 0.13
        block_width = (right - left - mid_gap) / 2
        square_width = block_width - bar_width - bar_gap
        wide_width = right - left - bar_width - bar_gap
        square_height, wide_height = aspect * square_width, aspect * wide_width / 2
        row_top = 0.96 - square_height
        row_data = row_top - 0.075 - wide_height
        row_coeffs = row_data - 0.055 - wide_height

        def panel_axes(x, y, panel_width, panel_height):
            ax = fig.add_axes((x, y, panel_width, panel_height), xticks=[], yticks=[])
            bar = fig.add_axes((x + panel_width + bar_gap, y, bar_width, panel_height))
            return ax, bar

        ax_c, bar_c = panel_axes(left, row_top, square_width, square_height)
        ax_p0, bar_p0 = panel_axes(
            left + block_width + mid_gap, row_top, square_width, square_height
        )
        speed, source = plot_setup_geometry(ax_c, ax_p0, p0, domain, ring)
        fig.colorbar(speed, cax=bar_c, ticks=[float(domain.c)])
        fig.colorbar(source, cax=bar_p0)

        ax_data, bar_data = panel_axes(left, row_data, wide_width, wide_height)
        pressure = ax_data.imshow(
            sensor_data.T,
            origin="lower",
            aspect="auto",
            extent=(float(ts[0]), float(ts[-1]), 0, 2 * np.pi),
        )
        ax_data.set(title=r"$g^{\mathrm{MSGB}}$", xlabel=r"$t$", ylabel=r"$\theta$")
        fig.colorbar(pressure, cax=bar_data)

        ax_coeffs, bar_coeffs = panel_axes(left, row_coeffs, wide_width, wide_height)
        nt, ns = sensor_data.shape
        dt = float(ts[1] - ts[0])
        # The cone is plotted in Fourier bins. Use arc length as the sensor step.
        slope = arc_length / (float(domain.c) * dt) * (ns / nt)
        mosaic = plot_mswpt_coeffs(
            ax_coeffs,
            dense_coefficients(data_wpt, coeffs),
            data_wpt.dyadic_decomp,
            asymptote=True,
            asymptote_slope=slope,
            log_scale=True,
        )
        ax_coeffs.set(
            title=r"$\log |c_\gamma|$", xlabel=r"$\gamma_t$", ylabel=r"$\gamma_s$"
        )
        fig.colorbar(mosaic, cax=bar_coeffs)
        return fig

    # %% Plot the wave-packet coefficients
    # The first plot shows the error from keeping only the strongest packets.
    # The dashed cone on the second plot marks the sound-speed limit along the ring.
    finish(
        plot_forward_setup(p0, domain, ring, image_wpt, budget),
        "2d_ring_quickstart_forward_setup",
    )
    finish(
        plot_inverse_setup(p0, domain, ring, ts, measured, data_wpt, arc_length),
        "2d_ring_quickstart_inverse_setup",
    )


if __name__ == "__main__":
    main()
