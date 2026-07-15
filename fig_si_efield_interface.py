"""SI figure: p-pol E-field strength at the buried film/SiO2 interface.

Single PRL column (3.35 in). Two real-space |E|/|E_inc| distributions at
fixed q = Q_TRACE, rotated so zeta (A above the film/SiO2 interface) runs
horizontally and lateral x (nm) runs vertically: (a) DFT slab model,
(b) graded (sliced) profile. The molecular (TDM) tilt is overlaid on each
map as a row of oriented tick markers progressing through the layer; the
markers are drawn in display units, so the tilt angles are true regardless
of the panel aspect. Panel (c) is the line cut |E|(zeta) for both models on
the shared zeta axis.

Color normalization is anchored to the physical traversal of the window:
vmin is the Si-side intensity (left edge) and vmax the film-bulk intensity
(right edge), so the colormap spans exactly the interface-to-bulk range.

The tilt is taken from the models directly (fig_5 convention), not from the
optical tensor: the graded film via film.orientation(depth) so the bookended
profile reaches its true Si-side value, and the DFT slab from the per-slab
sld.rotation values erf-blended at the internal film interfaces. Inverting
the tensor anisotropy fails here because the isotropic non-resonant
background biases the recovered angle toward the magic angle. The window
ends at zeta = 0; nothing below the oxide is drawn, and no interface
overlays hide the slab-model discontinuity.

Only the data built by the loading cells of efield_phase_brewster.ipynb is
assumed in scope: ENERGY_EV, dft_layers, dft_tensor, graded_layers,
graded_tensor, dft_structure, graded_film.
"""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec, ticker
from scipy.special import erf

from utils.field_profile import substrate_interface_depth, uniaxial_field_map
from utils.helpers.plotting_helper import set_plotting_defaults

set_plotting_defaults()

# ── Configuration ────────────────────────────────────────────────────────────

Q_TRACE = 0.22                          # A^-1, single q for the whole figure
# Start a hair above zero to dodge the boundary-sample artifact visible as a
# vertical spike at the very first zeta sample.
zeta = np.linspace(0.1, 40.0, 1600)     # A above film/SiO2
x_nm = np.linspace(-3.0, 3.0, 240)      # lateral position (nm)

# Model identity carried by color across every panel (fig_5 convention).
C_GRADED, C_DFT = "r", "k"
LS_DFT = (0, (4, 2))

TICK_Z = np.arange(2.0, 39.0, 2.0)      # zeta positions of the tilt ticks (A)
TICK_SIZE = 9                           # tick marker length (points)

# ── Field reconstruction ─────────────────────────────────────────────────────


def stack_geometry(layers):
    """(z_sub, z_sio2): substrate depth and film/SiO2 height above Si."""
    z_sub = substrate_interface_depth(layers)
    z_sio2 = float(layers[-2, 0])
    return z_sub, z_sio2


def amp_on_zeta(layers, tensor):
    """|E|/|E_inc| vs zeta at Q_TRACE (p-pol), zeta = 0 at film/SiO2."""
    z_sub, z_sio2 = stack_geometry(layers)
    fmap = uniaxial_field_map(
        np.array([Q_TRACE]), layers, tensor, ENERGY_EV, "p", z_sub - (zeta + z_sio2)
    )
    return np.sqrt(fmap.intensity)[0]


def slab_gamma_on_zeta(structure, zeta_q, idx=(1, 2, 3)):
    """DFT-slab tilt (rad) at each zeta, from per-slab sld.rotation values.

    fig_5 convention (slab_film_profiles): erf-blended at the two internal
    film interfaces, in the film depth frame measured from the vacuum side;
    zeta above the film/SiO2 interface maps to depth = total - zeta.
    """
    s = [structure[i] for i in idx]
    t = np.array([float(c.thick.value) for c in s])
    a = np.array([float(c.sld.rotation.value) for c in s])
    r1 = max(float(s[1].rough.value), 1e-6)
    r2 = max(float(s[2].rough.value), 1e-6)
    depth = float(t.sum()) - np.asarray(zeta_q, dtype=float)
    step1 = 0.5 * (1.0 + erf((depth - t[0]) / (np.sqrt(2.0) * r1)))
    step2 = 0.5 * (1.0 + erf((depth - t[0] - t[1]) / (np.sqrt(2.0) * r2)))
    return a[0] + (a[1] - a[0]) * step1 + (a[2] - a[1]) * step2


def graded_gamma_on_zeta(film, zeta_q):
    """Graded-film tilt (rad) at each zeta, from the bookended profile.

    film.orientation takes depth from the film's vacuum interface, so the
    Si-side bookend value is reached as zeta -> 0.
    """
    total = float(film.total_thick.value)
    depth = total - np.asarray(zeta_q, dtype=float)
    return np.asarray(film.orientation(depth), dtype=float)


amp_s = amp_on_zeta(dft_layers, dft_tensor)
amp_g = amp_on_zeta(graded_layers, graded_tensor)
gam_s = slab_gamma_on_zeta(dft_structure, TICK_Z)
gam_g = graded_gamma_on_zeta(graded_film, TICK_Z)

# Rotated maps: rows are lateral x, columns are zeta. |E| is laterally
# uniform, so the distribution is the depth profile broadcast across x.
amp2d_s = np.tile(amp_s[None, :], (x_nm.size, 1))
amp2d_g = np.tile(amp_g[None, :], (x_nm.size, 1))

# Interface-to-bulk color normalization: left edge (Si side) sets vmin,
# right edge (film bulk) sets vmax; short-window medians reject edge noise.
_left = zeta < 1.5
_right = zeta > 38.5
amp_lo = float(min(np.median(amp_s[_left]), np.median(amp_g[_left])))
amp_hi = float(max(np.median(amp_s[_right]), np.median(amp_g[_right])))

print(f"tilt range slab {np.degrees(gam_s).min():.1f}-{np.degrees(gam_s).max():.1f} deg")
print(f"tilt range graded {np.degrees(gam_g).min():.1f}-{np.degrees(gam_g).max():.1f} deg")

# ── Figure ───────────────────────────────────────────────────────────────────

FIG_W, FIG_H = 3.35, 4.2
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
gs = gridspec.GridSpec(
    3, 2,
    figure=fig,
    width_ratios=[1.0, 0.045],
    height_ratios=[0.55, 0.55, 0.65],
    wspace=0.06,
    hspace=0.16,
)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a, sharey=ax_a)
ax_c = fig.add_subplot(gs[2, 0], sharex=ax_a)
cax = fig.add_subplot(gs[0:2, 1])

extent = (float(zeta[0]), float(zeta[-1]), float(x_nm[0]), float(x_nm[-1]))
LETTER_FX = [pe.withStroke(linewidth=1.5, foreground="w")]
TICK_FX = [pe.withStroke(linewidth=2.6, foreground="0.15")]


def letter(ax, tag):
    ax.text(
        0.03, 0.90, tag,
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
        path_effects=LETTER_FX,
    )


def overlay_tilt_ticks(ax, gammas):
    """Oriented tick markers along the map midline, one per TICK_Z.

    The (2, 0, angle) line marker renders in display units, so the drawn
    angle equals gamma from the vertical whatever the axes aspect is.
    """
    for z0, gam in zip(TICK_Z, gammas, strict=True):
        ax.plot(
            [z0], [0.0],
            marker=(2, 0, -float(np.degrees(gam))),
            markersize=TICK_SIZE, markeredgewidth=1.3,
            markeredgecolor="w", linestyle="none",
            path_effects=TICK_FX, zorder=8,
        )


for ax, data, gammas, tag, name in (
    (ax_a, amp2d_s, gam_s, "(a)", "Slab"),
    (ax_b, amp2d_g, gam_g, "(b)", "Gradient"),
):
    im = ax.imshow(
        data, origin="lower", extent=extent, aspect="auto",
        cmap="magma", vmin=amp_lo, vmax=amp_hi, interpolation="nearest",
    )
    overlay_tilt_ticks(ax, gammas)
    ax.set_ylabel(name)
    ax.tick_params(labelbottom=False)
    ax.set_yticklabels([])
    ax.grid(False)
    letter(ax, tag)

cbar = fig.colorbar(im, cax=cax, extend="both")
cbar.formatter = ticker.ScalarFormatter(useMathText=True)
cbar.formatter.set_useOffset(True)
cbar.formatter.set_powerlimits((0, 0))
cbar.update_ticks()
cax.set_ylabel(r"$|E| / |E_{\mathrm{inc}}|$", fontsize=8)
cax.tick_params(labelsize=7)
cax.yaxis.offsetText.set_fontsize(7)

# ── (c) line cut on the shared zeta axis ─────────────────────────────────────

ax_c.plot(zeta, amp_g, color=C_GRADED, ls="-", lw=1.3, zorder=6)
ax_c.plot(zeta, amp_s, color=C_DFT, ls=LS_DFT, lw=1.0, zorder=4)
ax_c.set_ylabel(r"$|E| / |E_{\mathrm{inc}}|$")
ax_c.set_xlabel(r"$\zeta$ ($\mathrm{\AA}$)")
ax_c.set_xlim(0.0, float(zeta[-1]))
ax_c.yaxis.set_major_locator(ticker.MaxNLocator(3))
ax_c.set_yticklabels([])

# The oxide sits just beyond the left edge at zeta = 0.
ax_c.text(
    0.02, 0.04, r"$\leftarrow$ SiO$_2$",
    transform=ax_c.transAxes, ha="left", va="bottom",
    fontsize=7, color="0.35",
)

# Direct labels on the curves instead of a legend box.
i_lbl = int(0.72 * zeta.size)
pad = 0.06 * (amp_hi - amp_lo)
ax_c.text(
    zeta[i_lbl], amp_g[i_lbl] + pad, "graded",
    color=C_GRADED, fontsize=8, ha="center", va="bottom",
)
ax_c.text(
    zeta[i_lbl], amp_s[i_lbl] - pad, "DFT slab",
    color=C_DFT, fontsize=8, ha="center", va="top",
)
letter(ax_c, "(c)")

fig.savefig(
    "efield_interface_distribution.png",
    dpi=300, bbox_inches="tight", transparent=True,
)
fig.savefig(
    "efield_interface_distribution.pdf",
    dpi=300, bbox_inches="tight", transparent=True,
)
plt.show()
