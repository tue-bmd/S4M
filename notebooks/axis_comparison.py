import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from mmdet.structures.mask import BitmapMasks
    from PIL import Image

    from S4M.datasets.transforms.prompt import GetAnatomicalPoles, GetEdgeMask
    from src.ellipse_poles import GetEllipsePoles
    from src.figure_export import save_figure
    from src.polygons import polygon_from_delin, rasterize_polygon

    return (
        BitmapMasks,
        GetAnatomicalPoles,
        GetEdgeMask,
        GetEllipsePoles,
        Image,
        Path,
        json,
        np,
        plt,
        polygon_from_delin,
        rasterize_polygon,
        save_figure,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesion axes: PCA (S4M) vs ellipse fitting (SAHZU)

    - **PCA axes**: the axes S4M derives from the lesion boundary (`GetAnatomicalPoles.get_projection`, run
      through the test pipeline `GetEdgeMask` then `GetAnatomicalPoles`; the axes are deterministic, only the
      points sampled at their ends are random).
    - **Ellipse axes**: the axes of the ellipse (Fitzgibbon) fitted to the lesion boundary, computed on the fly
      by the same pipeline with `GetEllipsePoles` (`src/ellipse_poles.py`) in place of the PCA, not from the
      precomputed ellipsis points.

    Angles are the orientation of the major axis, in degrees counter-clockwise from the horizontal image
    axis, modulo 180 (an axis has no direction).
    """)
    return


@app.cell
def _(
    BitmapMasks,
    GetAnatomicalPoles,
    GetEdgeMask,
    GetEllipsePoles,
    Image,
    Path,
    json,
    np,
    polygon_from_delin,
    rasterize_polygon,
):
    DATASET_DIR = Path(__file__).parents[1] / "datasets" / "sahzu_dataset"
    cases = sorted(p.name.split("_")[0] for p in DATASET_DIR.glob("*_lesion_delin.json"))


    def load_case(case):
        """Image, ground-truth mask and contour of a case."""
        image = np.asarray(
            Image.open(DATASET_DIR / f"{case}_bmode_seg_frame.png").convert("L")
        )
        with open(DATASET_DIR / f"{case}_lesion_delin.json") as f:
            delin = json.load(f)
        mask = rasterize_polygon(polygon_from_delin(delin), *image.shape)
        contour = np.stack([delin["x"], delin["y"]], axis=1).astype(float)
        return image, mask, contour


    def lesion_axes(mask, transform):
        """Center (original pixels) and unit axes (major, minor; rows, (x, y)) of the axes `transform`
        derives from the lesion boundary in S4M's test pipeline."""
        h, w = mask.shape
        scale = 1024 / max(h, w)  # Resize(scale=(1024, 1024), keep_ratio=True)
        results = dict(
            gt_masks=BitmapMasks(mask[None].astype(np.uint8), h, w),
            img=np.zeros((round(h * scale), round(w * scale))),
            scale_factor=(scale, scale),
        )
        results = GetEdgeMask().transform(results)
        results = transform.transform(results)
        return results["pca_centers"][0], results["pca_axes"][0]


    def pca_axes(mask):
        return lesion_axes(mask, GetAnatomicalPoles(w_main=0.6, w_ortho=0.4, test=True))


    def ellipse_axes(mask):
        return lesion_axes(mask, GetEllipsePoles(w_main=0.6, w_ortho=0.4, test=True))


    def angle_deg(direction):
        """Orientation in [0, 180), counter-clockwise from horizontal (image y points down)."""
        return np.degrees(np.arctan2(-direction[1], direction[0])) % 180

    return angle_deg, cases, ellipse_axes, load_case, pca_axes


@app.cell
def _(angle_deg, cases, ellipse_axes, load_case, np, pca_axes):
    angle_pca = np.array([angle_deg(pca_axes(load_case(_c)[1])[1][0]) for _c in cases])
    angle_ellipse = np.array(
        [angle_deg(ellipse_axes(load_case(_c)[1])[1][0]) for _c in cases]
    )
    # paired difference of two axis orientations, wrapped to [-90, 90)
    angle_diff = (angle_ellipse - angle_pca + 90) % 180 - 90
    return angle_diff, angle_ellipse, angle_pca


@app.cell
def _(mo):
    seed = mo.ui.number(0, 1000, value=0, label="Seed (cases shown)")
    n_cases = mo.ui.number(1, 8, value=4, label="Number of cases")
    mo.hstack([seed, n_cases], justify="start")
    return n_cases, seed


@app.cell
def _(
    angle_deg,
    cases,
    ellipse_axes,
    load_case,
    mo,
    n_cases,
    np,
    pca_axes,
    plt,
    save_figure,
    seed,
):
    def _draw_axes(ax, center, axes, contour, color):
        """Major (solid) and minor (dashed) axes through `center`, spanning the contour."""
        for _dir, _ls in zip(axes, ("-", "--")):
            _proj = (contour - center) @ _dir
            _ends = center + np.outer([_proj.min(), _proj.max()], _dir)
            ax.plot(*_ends.T, color=color, lw=2, ls=_ls)
        ax.scatter(*center, c=color, s=30, zorder=4)


    _rng = np.random.default_rng(int(seed.value))
    _shown = [str(c) for c in _rng.choice(cases, int(n_cases.value), replace=False)]
    _titles = ("PCA axes (S4M)", "Ellipse-fitting axes")
    _colors = ("orange", "cyan")

    _fig, _rows = plt.subplots(
        len(_shown), 2, figsize=(7, 3.4 * len(_shown)), squeeze=False
    )
    for _row, _case in zip(_rows, _shown):
        _image, _mask, _contour = load_case(_case)
        _c_pca, _a_pca = pca_axes(_mask)
        _c_ell, _a_ell = ellipse_axes(_mask)
        _lo, _hi = _contour.min(0), _contour.max(0)
        _pad = 0.25 * (_hi - _lo).max()
        for _ax, _center, _axes, _color in zip(
            _row, (_c_pca, _c_ell), (_a_pca, _a_ell), _colors
        ):
            _ax.imshow(_image, cmap="gray")
            _ax.plot(*np.vstack([_contour, _contour[:1]]).T, color="lime", lw=1.2)
            _draw_axes(_ax, _center, _axes, _contour, _color)
            _ax.text(
                0.03,
                0.97,
                f"{angle_deg(_axes[0]):.0f}°",
                transform=_ax.transAxes,
                color=_color,
                ha="left",
                va="top",
                fontsize=11,
                fontweight="bold",
            )
            _ax.set_xlim(_lo[0] - _pad, _hi[0] + _pad)
            _ax.set_ylim(_hi[1] + _pad, _lo[1] - _pad)
            _ax.axis("off")
        _row[0].text(
            -0.02,
            0.5,
            _case,
            transform=_row[0].transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=11,
        )
    for _ax, _title in zip(_rows[0], _titles):
        _ax.set_title(_title, fontsize=12)
    _fig.tight_layout()
    save_figure(_fig, __file__, "axes_side_by_side")
    mo.mpl.interactive(_fig)
    return


@app.cell
def _(angle_diff, angle_ellipse, angle_pca, mo, np, plt, save_figure):
    _fig, (_ax_a, _ax_d) = plt.subplots(1, 2, figsize=(11, 4))

    _bins = np.linspace(0, 180, 19)
    _ax_a.hist(
        angle_pca, _bins, alpha=0.6, color="orange", edgecolor="black", label="PCA (S4M)"
    )
    _ax_a.hist(
        angle_ellipse,
        _bins,
        alpha=0.6,
        color="cyan",
        edgecolor="black",
        label="Ellipse fitting",
    )
    _ax_a.set(
        xlabel="Major-axis angle (°, counter-clockwise from horizontal)",
        ylabel="Number of lesions",
        xticks=np.arange(0, 181, 30),
        title="Distribution of lesion angles",
    )
    _ax_a.legend()

    _ax_d.hist(
        angle_diff, np.arange(-90, 91, 2), color="gray", edgecolor="black", linewidth=0.5
    )
    _ax_d.axvline(0, color="black", lw=0.8)
    _ax_d.set(
        xlabel="Ellipse angle − PCA angle (°)",
        ylabel="Number of lesions",
        title="Paired difference of the two methods",
    )
    _fig.tight_layout()
    save_figure(_fig, __file__, "angle_distributions")

    _abs = np.abs(angle_diff)
    mo.vstack(
        [
            mo.mpl.interactive(_fig),
            mo.md(
                f"{len(angle_diff)} lesions. Signed difference: mean {angle_diff.mean():.1f}°, "
                f"median {np.median(angle_diff):.1f}°. Absolute: median {np.median(_abs):.1f}°, "
                f"95th percentile {np.percentile(_abs, 95):.1f}°, max {_abs.max():.1f}°; "
                f"{(_abs > 10).sum()} lesions differ by more than 10°, "
                f"{(_abs > 45).sum()} by more than 45°."
            ),
        ]
    )
    return


@app.cell
def _(angle_diff, mo, np):
    from scipy.stats import ttest_1samp, wilcoxon

    _d = angle_diff
    _n = len(_d)
    _w = wilcoxon(_d)
    _t = ttest_1samp(_d, 0)
    _boot = np.random.default_rng(0).choice(_d, (10000, _n)).mean(1)
    _lo, _hi = np.percentile(_boot, [2.5, 97.5])
    # matched-pairs rank-biserial correlation (zero differences dropped, as in the test) and Cohen's d_z
    _nz = _d[_d != 0]
    _ranks = np.argsort(np.argsort(np.abs(_nz))) + 1
    _rbc = (_ranks[_nz > 0].sum() - _ranks[_nz < 0].sum()) / _ranks.sum()
    _dz = _d.mean() / _d.std(ddof=1)
    mo.md(
        f"""
    ## Is the paired difference non-zero?

    Difference = ellipse angle - PCA angle, wrapped to [-90, 90), n = {_n} lesions.

    - Mean paired difference: {_d.mean():.2f}° (95% percentile-bootstrap CI {_lo:.2f}° to {_hi:.2f}°, 10000 resamples)
    - Wilcoxon signed-rank test: W = {_w.statistic:.0f}, p = {_w.pvalue:.3g}
    - Paired t-test (for reference): t({_n - 1}) = {_t.statistic:.2f}, p = {_t.pvalue:.3g}
    - Effect size: matched-pairs rank-biserial correlation r = {_rbc:.2f}; Cohen's d_z = {_dz:.2f}
    """
    )
    return


if __name__ == "__main__":
    app.run()
