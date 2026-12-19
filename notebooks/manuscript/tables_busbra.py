import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from pathlib import Path

    from src.manuscript_tables import (
        auc_tests,
        classification,
        classification_table,
        convexity_defects,
        evaluate,
        pathology_test,
        paired_test,
        performance_table,
        busbra_helpers,
        stats_table,
    )

    ROOT_DIR = Path(__file__).parents[2]
    OUT = ROOT_DIR / "outputs"
    WORK_DIR = ROOT_DIR / "work_dir"
    DATASETS = ROOT_DIR / "datasets"
    N_BOOT, SEED = 10000, 0
    CLASSIFIER, N_SPLITS, TEST_FRACTION, CLF_SEED = "logistic", 100, 0.1, 0
    return (
        CLASSIFIER,
        CLF_SEED,
        DATASETS,
        N_BOOT,
        N_SPLITS,
        SEED,
        TEST_FRACTION,
        WORK_DIR,
        busbra_helpers,
        classification,
        classification_table,
        convexity_defects,
        evaluate,
        paired_test,
        pathology_test,
        performance_table,
        stats_table,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Manuscript tables: BUSBRA (fold 1)

    Performance, shape-feature classification and within-dataset tests for BUSBRA fold 1.
    Each table is written to `outputs/tables/table_*_busbra.tex` (only the `tabular`; caption, label
    and note are `%` comments) and shown below as plain text for review. BUSBRA has no pixel size,
    so there is no HD95 in mm. The tests that compare BUSBRA with SAHZU are in
    `tables_dataset_comparison.py`, the SAHZU tables in `tables_sahzu.py`.

    The Holm adjustment of the statistics table is over the comparisons of this table only.
    """)
    return


@app.cell
def _(DATASETS, WORK_DIR, busbra_helpers, evaluate):
    b_case, b_gt = busbra_helpers(DATASETS)


    def _run(path):
        return evaluate(WORK_DIR / "busbra_fold1" / path / "predictions.pkl", b_case, b_gt)


    majmin = _run("majmin/UltraS4M_4pts")
    extreme = _run("extreme/UltraS4M_4pts")
    ellipse = _run("ellipse_axis_crossing/UltraS4M_4pts")
    # 4 + 4 points
    majmin_8 = _run("majmin/UltraS4M_8pts")
    extreme_8 = _run("extreme/UltraS4M_8pts")
    ellipse_furthest_8 = _run("ellipse_axis_crossing/UltraS4M_furthest_corr_8pts")
    ellipse_s4mcorr_8 = _run("ellipse_axis_crossing/UltraS4M_s4m_corr_8pts")
    return (
        b_case,
        b_gt,
        ellipse,
        ellipse_furthest_8,
        ellipse_s4mcorr_8,
        extreme,
        extreme_8,
        majmin,
        majmin_8,
    )


@app.cell
def _(mo):
    def show(table):
        """Write the table to its .tex file and display it with its caption and note."""
        path = table.write()
        return mo.vstack(
            [
                mo.md(f"**{table.caption.replace('\\%', '%').replace('$', '')}**"),
                mo.ui.table(table.display(), selection=None, page_size=50),
                mo.md(
                    f"*{table.note.replace('\\%', '%').replace('$', '')}*"
                    if table.note
                    else ""
                ),
                mo.md(f"Written to `{path}`"),
            ]
        )

    return (show,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Performance
    """)
    return


@app.cell
def _(
    N_BOOT,
    SEED,
    ellipse,
    ellipse_furthest_8,
    extreme,
    majmin,
    majmin_8,
    performance_table,
    show,
):
    performance = performance_table(
        "table_performance_busbra",
        "BUSBRA",
        [
            ("S4M major/minor", majmin, 4.0),
            ("extreme", extreme, 4.0),
            ("ellipse", ellipse, 4.0),
            ("S4M major/minor + 4 refinement points", majmin_8, 8.0),
            ("ellipse + 4 refinement points (furthest)", ellipse_furthest_8, 8.0),
        ],
        N_BOOT,
        SEED,
        note=(
            "BUSBRA fold 1. Refinement points of the S4M major/minor rows are sampled by S4M's click "
            "simulator from the error between the prediction and the ground truth (random, one run); "
            "the ellipse row uses the furthest points on the ground-truth boundary."
        ),
    )
    show(performance)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Shape-feature classification
    """)
    return


@app.cell
def _(CLASSIFIER, CLF_SEED, DATASETS, N_SPLITS, TEST_FRACTION, classification):
    clf = classification(DATASETS, "BUSBRA", CLASSIFIER, N_SPLITS, TEST_FRACTION, CLF_SEED)
    return (clf,)


@app.cell
def _(
    CLASSIFIER,
    N_BOOT,
    N_SPLITS,
    SEED,
    TEST_FRACTION,
    classification_table,
    clf,
    show,
):
    classification_busbra = classification_table(
        "table_classification_busbra",
        "BUSBRA",
        clf,
        N_BOOT,
        SEED,
        CLASSIFIER,
        N_SPLITS,
        TEST_FRACTION,
    )
    show(classification_busbra)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Statistical tests (within BUSBRA)
    """)
    return


@app.cell
def _(
    DATASETS,
    N_BOOT,
    SEED,
    WORK_DIR,
    b_case,
    b_gt,
    convexity_defects,
    ellipse,
    ellipse_s4mcorr_8,
    extreme,
    extreme_8,
    majmin,
    majmin_8,
    paired_test,
    pathology_test,
    show,
    stats_table,
):
    _kw = dict(seed=SEED, n_boot=N_BOOT)
    _gt_csv = "busbra_gt_shape_features.csv"
    _convexity = convexity_defects(
        WORK_DIR / "busbra_fold1/ellipse_axis_crossing/UltraS4M_4pts/predictions.pkl",
        b_case,
        b_gt,
    )
    _rows = [
        # ellipse vs PCA (S4M major/minor) and vs extreme points, 4 and 4 + 4 (S4M-sampled) points
        paired_test(
            "Ellipse vs PCA, 4 points (BUSBRA)",
            ellipse.dice,
            majmin.dice,
            "two-sided",
            **_kw,
        ),
        paired_test(
            "Ellipse vs extreme, 4 points (BUSBRA)",
            ellipse.dice,
            extreme.dice,
            "two-sided",
            **_kw,
        ),
        paired_test(
            "Ellipse vs PCA, 4 + 4 refinement points (BUSBRA)",
            ellipse_s4mcorr_8.dice,
            majmin_8.dice,
            "two-sided",
            **_kw,
        ),
        paired_test(
            "Ellipse vs extreme, 4 + 4 refinement points (BUSBRA)",
            ellipse_s4mcorr_8.dice,
            extreme_8.dice,
            "two-sided",
            **_kw,
        ),
        pathology_test(
            "Malignant vs benign, Dice, 4 ellipse points (BUSBRA)",
            ellipse.dice,
            DATASETS,
            _gt_csv,
            **_kw,
        ),
        pathology_test(
            "Malignant vs benign, convexity defect of the ground truth (BUSBRA)",
            _convexity,
            DATASETS,
            _gt_csv,
            **_kw,
        ),
        paired_test(
            "HD95, S4M points + 4 refinement points vs 4 points (BUSBRA)",
            majmin_8.hd95,
            majmin.hd95,
            "less",
            unit="px",
            **_kw,
        ),
    ]
    show(
        stats_table(
            "table_stats_busbra",
            "BUSBRA",
            _rows,
            note="The ellipse rows with 4 + 4 points use S4M's click simulator for the refinement points, like the PCA and extreme rows.",
        )
    )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
