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

    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    from mmdet.structures.mask import BitmapMasks
    from PIL import Image

    from S4M.datasets.transforms.prompt import (
        GetAnatomicalPoles,
        GetAnatomicalPolesFixedAxis,
        GetEdgeMask,
    )
    from src.ellipse_poles import GetEllipseAxisCrossingPoles, GetEllipsePoles
    from src.figure_export import save_figure
    from src.polygons import polygon_from_delin, rasterize_polygon
    from src.shape_features import fitzgibbon_ellipsoid_fitting

    CASE = "DCM-035"
    DATA = Path(__file__).parents[2] / "datasets" / "sahzu_dataset"
    return (
        BitmapMasks,
        CASE,
        DATA,
        GetAnatomicalPoles,
        GetAnatomicalPolesFixedAxis,
        GetEdgeMask,
        GetEllipseAxisCrossingPoles,
        GetEllipsePoles,
        Image,
        cv2,
        fitzgibbon_ellipsoid_fitting,
        json,
        np,
        plt,
        polygon_from_delin,
        rasterize_polygon,
        save_figure,
    )


@app.cell
def _(mo):
    seed = mo.ui.number(0, 1000, value=0, label="Seed of the sampled points")
    seed
    return (seed,)


@app.cell
def _(CASE, DATA, Image, json, np, polygon_from_delin, rasterize_polygon):
    image = np.array(Image.open(DATA / f"{CASE}_bmode_seg_frame.png").convert("L"))
    with open(DATA / f"{CASE}_lesion_delin.json") as _f:
        delin = json.load(_f)
    gt = rasterize_polygon(polygon_from_delin(delin), *image.shape[:2])
    contour = np.stack([delin["x"], delin["y"]], axis=1).astype(float)
    return contour, gt, image


@app.cell
def _(BitmapMasks, GetEdgeMask, gt, np, seed):
    def run_poles(transform):
        """S4M's test pipeline (GetEdgeMask then `transform`) on the ground truth, as in
        notebooks/prompt_strategies_visualization.py. Returns the sampled points and the
        union of the sampling regions (original pixels), the axes and their center, and the
        boundary pixels the axes were computed from."""
        h, w = gt.shape
        scale = 1024 / max(h, w)  # Resize(scale=(1024, 1024), keep_ratio=True)
        results = dict(
            gt_masks=BitmapMasks(gt[None].astype(np.uint8), h, w),
            img=np.zeros((round(h * scale), round(w * scale))),
            scale_factor=(scale, scale),
        )
        np.random.seed(int(seed.value))
        results = GetEdgeMask().transform(results)
        results = transform.transform(results)
        return dict(
            points=(results["anatomical_pole_pools"][0] - 0.5) / scale,
            regions=np.any(results["anatomical_pole_area"][0], axis=0),
            center=results["pca_centers"][0],
            axes=results["pca_axes"][0],
            boundary=np.column_stack(np.nonzero(results["edge_masks_inner"][0]))[:, ::-1],
        )

    return (run_poles,)


@app.cell
def _(
    GetAnatomicalPoles,
    GetAnatomicalPolesFixedAxis,
    GetEllipsePoles,
    fitzgibbon_ellipsoid_fitting,
    np,
    run_poles,
):
    extreme = run_poles(GetAnatomicalPolesFixedAxis(w_main=1.0, w_ortho=0.0, test=True))
    pca = run_poles(GetAnatomicalPoles(w_main=0.6, w_ortho=0.4, test=True))
    ellipse = run_poles(GetEllipsePoles(w_main=0.6, w_ortho=0.4, test=True))

    # fitted ellipse (Fitzgibbon, on the boundary pixels the poles use), as a closed polyline
    _fit = fitzgibbon_ellipsoid_fitting(*ellipse["boundary"].T)
    _t = np.linspace(0, 2 * np.pi, 200)
    _major, _minor = ellipse["axes"]  # major first (larger spread)
    ellipse["outline"] = (
        np.array([_fit["x"], _fit["d"]])
        + np.outer(np.cos(_t) * _fit["w"] / 2, _major)
        + np.outer(np.sin(_t) * _fit["h"] / 2, _minor)
    )
    return ellipse, extreme, pca


@app.cell
def _(BitmapMasks, GetEdgeMask, GetEllipseAxisCrossingPoles, cv2, gt, np):
    # Sampling regions of the robustness sweep for T = 70 (half-width along the boundary) and
    # N = 20 (kernel side across it), as in notebooks/manuscript/sampling_regions.py: built by S4M's
    # transforms in the 1024 px frame of its test pipeline (the sizes are in these pixels), then
    # mapped back to the original resolution for display.
    _h, _w = gt.shape
    _scale = 1024 / max(_h, _w)
    _gt = cv2.resize(
        gt.astype(np.uint8),
        (round(_w * _scale), round(_h * _scale)),
        interpolation=cv2.INTER_NEAREST,
    )
    _results = dict(
        gt_masks=BitmapMasks(_gt[None], *_gt.shape),
        img=np.zeros(_gt.shape),
        scale_factor=(1.0, 1.0),
    )
    _results = GetEdgeMask(edge_type="outer").transform(_results)
    _results = GetEllipseAxisCrossingPoles(
        edge_key="edge_masks_outer",
        pole_erosion=20,
        lateral_px=70,
        average_pool=False,
        test=True,
    ).transform(_results)
    # union of the four regions, like the other strategies
    sampling = dict(
        regions=cv2.resize(
            np.any(_results["anatomical_pole_area"][0], axis=0).astype(np.uint8),
            (_w, _h),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )
    return (sampling,)


@app.cell
def _(
    contour,
    ellipse,
    extreme,
    gt,
    image,
    np,
    pca,
    plt,
    sampling,
    save_figure,
):
    import matplotlib


    def draw(ax, image, strat=None, arrows=False):
        ax.imshow(image, cmap="gray")
        ax.contour(gt, levels=[0.5], colors="tab:red", linewidths=2)
        if strat is not None:
            overlay = np.zeros((*image.shape, 4))
            overlay[strat["regions"]] = (
                *matplotlib.colors.to_rgb("tab:orange"),
                0.8,
            )  # (1.0, 0.6, 0.0, 0.5)
            ax.imshow(overlay)
            if arrows:
                for d in strat["axes"]:
                    half = np.ptp((contour - strat["center"]) @ d) / 2
                    ax.annotate(
                        "",
                        xy=strat["center"] + 0.8 * half * d,
                        xytext=strat["center"],
                        arrowprops=dict(arrowstyle="-|>", color="steelblue", lw=4),
                        zorder=3,
                    )
            if "outline" in strat:
                ax.plot(*strat["outline"].T, color="tab:purple", ls="--", lw=3, zorder=3)
            # ax.scatter(
            #     *strat["points"].T,
            #     s=90,
            #     c="yellow",
            #     edgecolors="black",
            #     linewidths=0.8,
            #     zorder=4,
            # )
        ax.axis("off")


    _lo, _hi = contour.min(0), contour.max(0)
    _pad = 0.25 * (_hi - _lo).max()
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    draw(axes[0], image, extreme)
    draw(axes[1], image, pca, arrows=True)
    draw(axes[2], image, ellipse, arrows=True)
    draw(axes[3], image, sampling)
    for _ax, _title in zip(
        axes,
        ["Extreme points", "PCA axes", "Ellipse axes", "Sampling regions (70 × 20)"],
    ):
        _ax.set_xlim(_lo[0] - _pad, _hi[0] + _pad)
        _ax.set_ylim(_hi[1] + _pad, _lo[1] - _pad)
        _ax.set_title(_title)
    fig.tight_layout()
    save_figure(fig, __file__, "prompt_sampling_strategies", transparent=True, dpi=500)
    fig
    return


if __name__ == "__main__":
    app.run()
