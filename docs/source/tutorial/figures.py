"""
The figures of the tutorial, which the plot directive of matplotlib draws when the docs
build. Each function draws one figure. They split the arrays with the classes of the package,
so the figures follow the code.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle

from mpi_array.comms import get_canonical_dims
from mpi_array.distribution import BlockPartition
from mpi_array.locale import LndarrayProxy

#: The colour of each locale: the first 4 colours of a categorical palette.
LOCALE_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK = "#191919"
SECONDARY_INK = "#666666"
LABEL_INK = "#0b0b0b"
AXIS_GREY = "#c2c2c2"
SURFACE = "#ffffff"
#: Zero is the colour of the page, then a sequential blue ramp, light to dark.
BLUES = \
    LinearSegmentedColormap.from_list(
        "blues",
        [SURFACE, "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    )
#: White under a dark line, so that the line shows on light and on dark elements.
ON_ANY = [patheffects.withStroke(linewidth=2.5, foreground=SURFACE)]
DASHES = (0, (4, 2))


def block_partition(shape, num_locales, halo):
    """
    Returns the block distribution which the package gives an array of :samp:`{shape}`
    on :samp:`{num_locales}` locales.
    """
    dims = get_canonical_dims(num_locales, ndims=len(shape), shape=shape)
    cart_coord_to_cart_rank = {coord: rank for rank, coord in enumerate(np.ndindex(*dims))}
    return BlockPartition(shape, dims, cart_coord_to_cart_rank, halo=halo)


def to_ranges(start, stop):
    """
    Returns a :obj:`range` for each axis, from :samp:`{start}` to :samp:`{stop}`.
    """
    return tuple(range(int(b), int(e)) for b, e in zip(start, stop))


def locale_parts(distribution):
    """
    Returns the rows and the columns of the part of each locale, in globale indices.
    """
    parts = []
    for rank in range(distribution.num_locales):
        extent = distribution.get_extent_for_rank(rank)
        parts.append(to_ranges(extent.start_n, extent.stop_n))
    return parts


def edges(ranges):
    """
    Returns the starts and the stops of :samp:`{ranges}`, sorted.
    """
    return sorted({r.start for r in ranges} | {r.stop for r in ranges})


def holder(parts, i, j):
    """
    Returns the rank of the locale whose part holds the element :samp:`[{i}, {j}]`.
    """
    return [rank for rank, (rows, cols) in enumerate(parts) if i in rows and j in cols][0]


def tint(colour, amount=0.4):
    """
    Returns :samp:`{colour}` mixed with white: :samp:`{amount}` of the colour.
    """
    return tuple(1 - amount * (1 - c) for c in to_rgb(colour))


def setup_axes(ax, shape, xticks, yticks, xlabel, ylabel):
    """
    Draws the rows top down, as NumPy prints them, with the indices on the top and the left.
    """
    ax.set_xlim(-0.15, shape[1] + 0.15)
    ax.set_ylim(shape[0] + 0.15, -0.15)
    ax.set_aspect("equal")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.tick_params(colors=SECONDARY_INK, labelsize=9, length=3, color=AXIS_GREY)
    ax.set_xlabel(xlabel, color=SECONDARY_INK, fontsize=9)
    ax.set_ylabel(ylabel, color=SECONDARY_INK, fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_element(ax, i, j, colour):
    """
    Draws the element :samp:`[{i}, {j}]` as a square, with a gap of 1.5 points around it.
    """
    ax.add_patch(Rectangle((j, i), 1, 1, facecolor=colour, edgecolor=SURFACE, linewidth=1.5))


def draw_outline(ax, rows, cols, **kwargs):
    """
    Draws a rectangle around the elements of :samp:`{rows}` and :samp:`{cols}`.
    """
    ax.add_patch(
        Rectangle((cols.start, rows.start), len(cols), len(rows), fill=False, **kwargs)
    )


def draw_gap(ax, rows, cols):
    """
    Draws a wider gap around the elements of :samp:`{rows}` and :samp:`{cols}`.
    """
    draw_outline(ax, rows, cols, edgecolor=SURFACE, linewidth=4.5)


def draw_dashed(ax, rows, cols):
    """
    Draws a dashed rectangle around the elements of :samp:`{rows}` and :samp:`{cols}`.
    """
    draw_outline(
        ax, rows, cols, edgecolor=INK, linewidth=1.5, linestyle=DASHES, path_effects=ON_ANY
    )


def blocks():
    """
    A :samp:`(12, 18)` array split in blocks between 4 locales, with the globale indices of
    each block. The dashed outline is the locale array of locale 3: its block and its halo.
    """
    distribution = block_partition((12, 18), 4, halo=1)
    parts = locale_parts(distribution)
    fig, ax = plt.subplots(figsize=(5.6, 4.1))
    for rank, (rows, cols) in enumerate(parts):
        for i in rows:
            for j in cols:
                draw_element(ax, i, j, LOCALE_COLOURS[rank])
        draw_gap(ax, rows, cols)
        x, y = (cols.start + cols.stop) / 2, (rows.start + rows.stop) / 2
        ax.text(
            x, y - 0.4, "locale %d" % rank, ha="center", va="center", color=LABEL_INK,
            fontsize=11, fontweight="bold"
        )
        ax.text(
            x, y + 0.5, "[%d:%d, %d:%d]" % (rows.start, rows.stop, cols.start, cols.stop),
            ha="center", va="center", color=LABEL_INK, fontsize=10
        )
    extent = distribution.get_extent_for_rank(3)
    draw_dashed(ax, *to_ranges(extent.start_h, extent.stop_h))
    row_edges, col_edges = (edges(ranges) for ranges in zip(*parts))
    setup_axes(ax, (12, 18), col_edges, row_edges, "axis 1", "axis 0")
    fig.tight_layout()


def locale_tiles():
    """
    The locale array of locale 3 of :func:`blocks`. Its halo holds copies of elements of
    the other locales, in lighter colours. The solid outline is the tile of process 0, and
    the dashed outline adds its halo.
    """
    distribution = block_partition((12, 18), 4, halo=1)
    parts = locale_parts(distribution)
    rank = 3
    extent = distribution.get_extent_for_rank(rank)
    fig, ax = plt.subplots(figsize=(5.6, 4.1))
    # The elements of the locale array, in the colours of the locales which hold them.
    for i, j in np.ndindex(*extent.shape_h):
        holder_rank = holder(parts, extent.start_h[0] + i, extent.start_h[1] + j)
        colour = LOCALE_COLOURS[holder_rank]
        draw_element(ax, i, j, colour if holder_rank == rank else tint(colour))
    # The tiles of the processes of the locale, in locale indices.
    tiles = \
        [
            LndarrayProxy.calculate_intra_partition(
                intra_locale_size=4,
                intra_locale_dims=[0, 0],
                intra_locale_rank=intra_locale_rank,
                extent=extent,
                halo=distribution.halo
            )[1]
            for intra_locale_rank in range(4)
        ]
    for intra_locale_rank, tile in enumerate(tiles):
        rows, cols = (range(int(s.start), int(s.stop)) for s in tile.rank_view_slice_n)
        draw_gap(ax, rows, cols)
        ax.text(
            (cols.start + cols.stop) / 2, (rows.start + rows.stop) / 2,
            "process %d" % intra_locale_rank, ha="center", va="center", color=LABEL_INK,
            fontsize=10
        )
    draw_gap(ax, *(range(int(s.start), int(s.stop)) for s in tiles[0].lndarray_view_slice_n))
    ax.text(
        extent.shape_h[1] - 0.3, 0.5, "halo", ha="right", va="center", color=LABEL_INK,
        fontsize=10
    )
    rows, cols = (range(int(s.start), int(s.stop)) for s in tiles[0].rank_view_slice_n)
    draw_outline(ax, rows, cols, edgecolor=INK, linewidth=2.0)
    draw_dashed(ax, *(range(int(s.start), int(s.stop)) for s in tiles[0].rank_view_slice_h))
    # The globale indices on the axes: the halo is the row and the column before the part.
    shape_h = tuple(int(n) for n in extent.shape_h)
    setup_axes(
        ax, shape_h, [0, 1, shape_h[1]], [0, 1, shape_h[0]],
        "axis 1, globale index", "axis 0, globale index"
    )
    ax.set_xticklabels([extent.start_h[1], extent.start_n[1], extent.stop_h[1]])
    ax.set_yticklabels([extent.start_h[0], extent.start_n[0], extent.stop_h[0]])
    fig.tight_layout()


def axis_sum():
    """
    The array of :func:`blocks` and its sum along axis 0, :samp:`s = a.sum(axis=0)`. Each
    locale holds the sums of the columns of its block, so each row of locales holds a copy
    of :samp:`s`.
    """
    distribution = block_partition((12, 18), 4, halo=0)
    # The distribution of the result: the projection of each block onto axis 1.
    reduced = distribution.reduced((0,))
    parts = locale_parts(distribution)
    first_rows = sorted({rows.start for rows, cols in parts})
    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    for rank, (rows, cols) in enumerate(parts):
        for i in rows:
            for j in cols:
                draw_element(ax, i, j, LOCALE_COLOURS[rank])
        draw_gap(ax, rows, cols)
        ax.text(
            (cols.start + cols.stop) / 2, (rows.start + rows.stop) / 2, "locale %d" % rank,
            ha="center", va="center", color=LABEL_INK, fontsize=11, fontweight="bold"
        )
        # The elements of s on the locale, in the copy of its row of locales.
        extent = reduced.get_extent_for_rank(rank)
        (s_cols,) = to_ranges(extent.start_n, extent.stop_n)
        row = 13 + 2 * first_rows.index(rows.start)
        for j in s_cols:
            draw_element(ax, row, j, LOCALE_COLOURS[rank])
        draw_gap(ax, range(row, row + 1), s_cols)
        ax.text(
            (s_cols.start + s_cols.stop) / 2, row + 0.5,
            "s[%d:%d] on locale %d" % (s_cols.start, s_cols.stop, rank), ha="center",
            va="center", color=LABEL_INK, fontsize=9
        )
    ax.text(
        0, 12.5, "s = a.sum(axis=0), a copy on each row of locales:", ha="left", va="center",
        color=SECONDARY_INK, fontsize=9
    )
    row_edges, col_edges = (edges(ranges) for ranges in zip(*parts))
    setup_axes(ax, (16, 18), col_edges, row_edges, "axis 1", "axis 0")
    # The label of axis 0 at the middle of the array, not of the figure.
    bottom, top = ax.get_ylim()
    ax.yaxis.label.set_y((bottom - 6) / (bottom - top))
    fig.tight_layout()


def mean5(t):
    """Returns the mean of each inner element of t and its 4 neighbours."""
    return (t[1:-1, 1:-1] + t[:-2, 1:-1] + t[2:, 1:-1] + t[1:-1, :-2] + t[1:-1, 2:]) / 5


def smoothing():
    """
    The image of the example, with the borders of 4 locales, and a region of it after the
    10 smoothing steps.
    """
    image = np.zeros((200, 300))
    image[50:150, 100:200] = 1.0
    smoothed = image
    for step in range(10):
        smoothed = mean5(np.pad(smoothed, 1))
    parts = locale_parts(block_partition(image.shape, 4, halo=1))
    # The region where the top edge of the square crosses the border of locales 0 and 1.
    border = parts[1][1].start
    rows, cols = range(50 - 12, 50 + 12), range(border - 12, border + 12)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(6.4, 2.8), width_ratios=[1.5, 1.0])
    ax0.imshow(
        image, cmap=BLUES, vmin=0, vmax=1, interpolation="nearest",
        extent=(0, image.shape[1], image.shape[0], 0)
    )
    for axis, line in ((0, ax0.axhline), (1, ax0.axvline)):
        for border in sorted({p[axis].start for p in parts} - {0}):
            line(border, color=INK, linewidth=1.0, linestyle=DASHES, path_effects=ON_ANY)
    for rank, (r, c) in enumerate(parts):
        is_left, is_top = (c.start == 0), (r.start == 0)
        ax0.text(
            c.start + 6 if is_left else c.stop - 6, r.start + 8 if is_top else r.stop - 8,
            "locale %d" % rank, ha="left" if is_left else "right",
            va="top" if is_top else "bottom", color=INK, fontsize=9
        )
    draw_outline(ax0, rows, cols, edgecolor=INK, linewidth=1.5, path_effects=ON_ANY)
    row_edges, col_edges = (edges(ranges) for ranges in zip(*parts))
    ax0.set_xticks(col_edges)
    ax0.set_yticks(row_edges)
    ax0.set_title("the image, and its 4 locales", loc="left", color=INK, fontsize=10)

    mesh = \
        ax1.pcolormesh(
            np.arange(cols.start, cols.stop + 1), np.arange(rows.start, rows.stop + 1),
            smoothed[rows.start:rows.stop, cols.start:cols.stop], cmap=BLUES, vmin=0, vmax=1,
            edgecolor=SURFACE, linewidth=0.3
        )
    ax1.axvline(border, color=INK, linewidth=1.0, linestyle=DASHES, path_effects=ON_ANY)
    for x in (border - 6, border + 6):
        ax1.text(
            x, rows.start + 1, "locale %d" % holder(parts, rows.start, x), ha="center",
            va="top", color=INK, fontsize=9
        )
    ax1.set_xlim(cols.start, cols.stop)
    ax1.set_ylim(rows.stop, rows.start)
    ax1.set_aspect("equal")
    ax1.set_xticks([border - 10, border, border + 10])
    ax1.set_yticks([40, 50, 60])
    ax1.set_title("after 10 steps, in the box", loc="left", color=INK, fontsize=10)
    cax = ax1.inset_axes([1.06, 0.0, 0.05, 1.0])
    bar = fig.colorbar(mesh, cax=cax, ticks=[0, 0.5, 1])
    bar.outline.set_visible(False)
    for ax in (ax0, ax1, cax):
        ax.tick_params(colors=SECONDARY_INK, labelsize=8, length=3, color=AXIS_GREY)
    for ax in (ax0, ax1):
        for spine in ax.spines.values():
            spine.set_color(AXIS_GREY)
    fig.tight_layout()
