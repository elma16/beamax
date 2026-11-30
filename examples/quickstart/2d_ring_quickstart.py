"""Simulate ring photoacoustic data with MSGB and reconstruct it by time reversal and the adjoint.

Example extras: viz-mpl
"""

# %% Import Beamax
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

from beamax import Domain, DyadicDecomposition, MSWPT, utils
from beamax.gb.gb_solvers import solve_hom_diag
from beamax.plotter import plot_mswpt_coeffs
from beamax.solvers import MSGBSolver
from beamax.surfaces import DetectorSurface
from beamax.transforms import compute_frames

jax.config.update("jax_enable_x64", True)


# %% Build a wave packet
# A wave packet is one atom of the multiscale wave-packet transform: a Gaussian
# in frequency around one box of a dyadic tiling, shifted to a translation on
# the box's own grid. MSGB propagates each such packet as a Gaussian beam.
def packet(tiles, box, translation):
    """Return the spatial wave packet for a frequency box and a translation."""
    spectrum = compute_frames(
        tiles, box, jnp.array(translation), tiles.fourier_meshgrid, 2, "none"
    )
    return utils.unitary_ifft(spectrum)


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


# %% Plot the wave-packet coefficients of p0 and of the record
# The setup plates show where the energy sits in each wave-packet transform.
FIGURE_WIDTH = 140 / 25.4  # 140 mm, in inches.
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
    centres = wpt.redundancy * np.asarray(tiling.centres_ndim) + np.array(shape) // 2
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


@plt.rc_context(SETUP_STYLE)
def plot_forward_setup(p0, domain, ring, image_wpt, budget):
    """Show p0, its coefficient mosaic and the error of keeping `budget` packets."""
    coeffs = image_wpt.forward(jnp.asarray(p0), input_type="spatial")
    indices = jnp.argsort(-jnp.abs(coeffs), stable=True)[:budget]
    selected = jnp.zeros_like(coeffs).at[indices].set(coeffs[indices])
    nominal = MSWPT(image_wpt.dyadic_decomp, image_wpt.redundancy, "none")
    difference = np.asarray(nominal.inverse(selected, output_type="spatial").real - p0)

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


@plt.rc_context(SETUP_STYLE)
def plot_inverse_setup(p0, domain, ring, ts, record, data_wpt, arc_length):
    """Show the (time, angle) record and its coefficient mosaic with the light cone."""
    coeffs = data_wpt.forward(jnp.asarray(record), input_type="spatial")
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
        ax = fig.add_axes([x, y, panel_width, panel_height], xticks=[], yticks=[])
        bar = fig.add_axes([x + panel_width + bar_gap, y, bar_width, panel_height])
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
        record.T,
        origin="lower",
        aspect="auto",
        extent=(float(ts[0]), float(ts[-1]), 0, 2 * np.pi),
    )
    ax_data.set(title=r"$g$", xlabel=r"$t$", ylabel=r"$\theta$")
    fig.colorbar(pressure, cax=bar_data)

    ax_coeffs, bar_coeffs = panel_axes(left, row_coeffs, wide_width, wide_height)
    nt, ns = record.shape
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


# %% Show and save a figure
def finish(fig, name):
    out = Path("plots/quickstart") / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if "inline" in plt.get_backend().lower():
        plt.show()
    plt.close(fig)
    print(f"Saved {out}")


def main():
    # %% Define the grid and the medium
    # A 12.8 mm square of water at 0.1 mm resolution. The boundaries are open,
    # so waves leave the domain instead of wrapping around.
    domain = Domain(N=(128, 128), dx=(1e-4, 1e-4), periodic=(False, False), c=1500.0)

    # %% Surround the tissue with a ring of detectors
    # 256 detectors on a 6 mm radius. A closed ring sees every edge in the image.
    centre, radius = (6.4e-3, 6.4e-3), 6.0e-3
    ring = DetectorSurface.circle(centre, radius, n=256)

    # %% Make the initial pressure from two wave packets
    # A coarse packet with a 1.0 mm wavelength (1.5 MHz) and a fine packet with a
    # 0.55 mm wavelength (2.7 MHz), 1.6 mm apart. The transpose swaps the x and y
    # axes, which centres them at (6.4, 5.6) mm and (6.4, 7.2) mm. Replace p0
    # with any array of shape domain.N to image your own source.
    tiles = DyadicDecomposition(2, domain.N, (4, 16), (1, 1))
    packets = (packet(tiles, 135, (7, 8)), packet(tiles, 102, (9, 8)))
    scale = jnp.max(jnp.abs(sum(packets)))
    coarse, fine = (np.asarray((p / scale).T.real) for p in packets)
    p0 = coarse + fine

    # %% Choose the recording times
    # 512 samples over 8.8 µs, long enough for sound to cross the ring.
    ts = jnp.linspace(0.0, 8.8e-6, 512)

    # %% Configure the multiscale Gaussian beam solver
    # The image transform splits p0 into wave packets, and the strongest `budget`
    # packets become Gaussian beams. The data transform does the same for the
    # (time, detector) record when reconstructing. Raise the budget for accuracy
    # or lower it for speed.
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
    # The pressure has one row per time sample and one column per detector,
    # ordered by angle around the ring. The first call includes JAX compilation.
    start = perf_counter()
    pressure = msgb.forward(p0, domain, detectors=ring, ts=ts, wpt=image_wpt)
    pressure = np.asarray(pressure)
    print(f"Forward: {pressure.shape} record in {perf_counter() - start:.1f} s")

    # %% Reconstruct by time reversal and by the adjoint
    # Time reversal sends the recorded pressure back into the domain and
    # estimates p0. The adjoint is the transpose of the forward map, used for
    # gradients in iterative reconstruction. Its values have different units.
    start = perf_counter()
    reversed_p0 = np.asarray(
        msgb.time_reversal(pressure, domain, detectors=ring, ts=ts, data_wpt=data_wpt)
    )
    print(f"Time reversal: {perf_counter() - start:.1f} s")
    start = perf_counter()
    adjoint = np.asarray(
        msgb.adjoint(pressure, domain, detectors=ring, ts=ts, data_wpt=data_wpt)
    )
    print(f"Adjoint: {perf_counter() - start:.1f} s")

    # %% Check how much of each packet time reversal recovers
    # Project the time reversal onto each packet: a perfect reconstruction scores
    # 1. Both packets return at almost full amplitude. The remaining error is a
    # faint background and a slight distortion, larger for the coarse packet,
    # because Gaussian beams are a high-frequency approximation. The
    # limited-view example hands low frequencies to k-Wave with the Hybrid solver.
    for name, part in (("coarse", coarse), ("fine", fine)):
        amplitude = np.vdot(reversed_p0, part) / np.vdot(part, part)
        print(f"Recovered amplitude of the {name} packet: {amplitude:.2f}")
    inside = np.linalg.norm(np.asarray(domain.grid) - centre, axis=-1) < 5.5e-3
    error = np.linalg.norm((reversed_p0 - p0)[inside]) / np.linalg.norm(p0[inside])
    print(f"Time reversal relative L2 error inside the ring: {error:.1%}")

    # %% Reconstruct a region of interest
    # Evaluating fewer points is cheaper; the beams themselves are unchanged.
    roi = domain.grid[32:96, 32:96]
    start = perf_counter()
    zoom = msgb.time_reversal(
        pressure, domain, detectors=ring, ts=ts, data_wpt=data_wpt, eval_points=roi
    )
    print(f"Region of interest {zoom.shape}: {perf_counter() - start:.1f} s")

    # %% Plot the acquisition and both reconstructions
    # The marked detector records the most energy. The profile runs along y
    # through both packets.
    fig = plot_comparison(
        p0,
        domain,
        ring.positions(),
        ts,
        {"MSGB": pressure},
        {"MSGB": reversed_p0},
        {"MSGB": adjoint},
        receiver=int(np.argmax(np.linalg.norm(pressure, axis=0))),
        column=domain.N[0] // 2,
        elements=np.arange(ring.num_sensors) * 360 / ring.num_sensors,
        symbol=r"\theta",
    )
    finish(fig, "2d_ring_quickstart")

    # %% Plot the wave-packet coefficients
    # The first plate shows p0, its coefficients and the error of keeping only
    # the `budget` largest packets. The second shows the record and its
    # coefficients, which lie inside the cone set by the speed of sound.
    finish(plot_forward_setup(p0, domain, ring, image_wpt, budget), "forward_setup")
    arc_length = 2 * np.pi * radius / ring.num_sensors
    finish(
        plot_inverse_setup(p0, domain, ring, ts, pressure, data_wpt, arc_length),
        "inverse_setup",
    )


if __name__ == "__main__":
    main()
