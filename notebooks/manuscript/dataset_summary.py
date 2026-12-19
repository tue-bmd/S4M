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
    import re
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    ROOT_DIR = Path(__file__).parents[2]
    sys.path.insert(0, str(ROOT_DIR / "scripts"))
    from scripts.create_sahzu_features_dataset import load_labels  # noqa: E402

    from src.figure_export import save_figure  # noqa: E402

    return ROOT_DIR, json, load_labels, np, pd, plt, re, save_figure


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dataset summary: BUSBRA, BUSBRA fold 1, SAHZU

    Prevalence of malignant lesions and the count of each BI-RADS category and histology.

    - **BUSBRA**: all 1875 images of `bus_data.csv` (one row per image; a patient can have a left and a
      right image, see the `Case` column). **BUSBRA fold 1**: the 376 images of the held-out fold 1 of
      `5-fold-cv.csv`, the test set of the fold 1 runs.
    - **SAHZU**: the 179 cases segmented (`annotation_coco_bmode.json`), one row per case, with the labels of
      the patient digests. Cases without a label in the digest are counted as *unlabelled* and left out of the
      prevalence and of the BI-RADS and histology tables. Histology names are standardised by `scripts/create_sahzu_features_dataset.py`.
    """)
    return


@app.cell
def _(ROOT_DIR, json, load_labels, pd, re):
    _datasets = ROOT_DIR / "datasets"
    _bus = pd.read_csv(_datasets / "BUSBRA" / "bus_data.csv")
    _folds = pd.read_csv(_datasets / "BUSBRA" / "5-fold-cv.csv")
    _bus = _bus.merge(_folds[["ID", "kFold"]], on="ID", how="left")
    _bus["BIRADS"] = _bus["BIRADS"].astype(str)

    with open(_datasets / "sahzu_dataset" / "annotation_coco_bmode.json") as _f:
        _cases = [
            re.search(r"(AVI|DCM)-\d{3}", im["file_name"]).group(0)
            for im in json.load(_f)["images"]
        ]
    _labels = load_labels(_datasets / "sahzu_dataset").reindex(_cases)
    _labels.index.name = "ID"
    _sahzu = _labels.reset_index()

    cols = ["ID", "BIRADS", "Pathology", "Histology"]
    tables = {
        "BUSBRA": _bus[cols],
        "BUSBRA fold 1": _bus.loc[_bus.kFold == 1, cols],
        "SAHZU": _sahzu[cols],
    }


    # one row per patient: pathology and histology agree between the left and right image; the one
    # disagreeing BI-RADS pair is resolved to the higher category
    def _per_patient(df):
        return df.sort_values("BIRADS").groupby("Case").tail(1).sort_index()[cols]


    tables_all = {
        "BUSBRA": tables["BUSBRA"],
        "BUSBRA (patients)": _per_patient(_bus),
        "BUSBRA fold 1": tables["BUSBRA fold 1"],
        "BUSBRA fold 1 (patients)": _per_patient(_bus[_bus.kFold == 1]),
        "SAHZU": tables["SAHZU"],
    }
    patients = {
        "BUSBRA": _bus["Case"].nunique(),
        "BUSBRA fold 1": _bus.loc[_bus.kFold == 1, "Case"].nunique(),
        "SAHZU": len(_sahzu),
    }
    return patients, tables, tables_all


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Prevalence of malignant lesions

    95% Wilson confidence interval of the proportion (labelled cases only).
    """)
    return


@app.cell
def _(np, patients, pd, tables):
    def wilson(k, n, z=1.96):
        p = k / n
        centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        return centre - half, centre + half


    _rows = []
    for _name, _df in tables.items():
        _labelled = _df["Pathology"].notna()
        _n, _k = int(_labelled.sum()), int((_df["Pathology"] == "malignant").sum())
        _lo, _hi = wilson(_k, _n)
        _rows.append(
            {
                "dataset": _name,
                "rows": len(_df),
                "patients": patients[_name],
                "unlabelled": int((~_labelled).sum()),
                "benign": _n - _k,
                "malignant": _k,
                "malignant %": f"{100 * _k / _n:.1f} [{100 * _lo:.1f}, {100 * _hi:.1f}]",
            }
        )
    prevalence = pd.DataFrame(_rows)
    prevalence
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## BI-RADS categories

    Count per category and its split into benign / malignant (`malignant %` = share of malignant lesions in
    the category).
    """)
    return


@app.cell
def _(pd, tables):
    def count_table(df, column, order=None):
        df = df[
            df["Pathology"].notna()
        ]  # unlabelled cases are only reported in the prevalence table
        t = pd.crosstab(df[column].fillna("missing"), df["Pathology"].fillna("unlabelled"))
        for c in ("benign", "malignant"):
            if c not in t:
                t[c] = 0
        t["n"] = t.sum(axis=1)
        known = t["benign"] + t["malignant"]
        t["malignant %"] = (100 * t["malignant"] / known.where(known > 0)).round(1)
        t = t.reindex(order) if order is not None else t.sort_values("n", ascending=False)
        return (
            t.drop(columns="unlabelled", errors="ignore")
            .reset_index()
            .rename(columns={column if column in t.index.names else t.index.name: column})
        )


    _birads_order = sorted(
        {
            b
            for df in tables.values()
            for b in df.loc[df["Pathology"].notna(), "BIRADS"].fillna("missing")
        }
    )
    birads_tables = {
        name: count_table(
            df,
            "BIRADS",
            [
                b
                for b in _birads_order
                if b in set(df.loc[df["Pathology"].notna(), "BIRADS"].fillna("missing"))
            ],
        )
        for name, df in tables.items()
    }
    return birads_tables, count_table


@app.cell
def _(birads_tables, mo):
    mo.vstack(
        [
            mo.vstack([mo.md(f"**{n}**"), mo.ui.table(t, selection=None)])
            for n, t in birads_tables.items()
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### BI-RADS distribution: BUSBRA vs SAHZU

    Chi-square test of homogeneity on the 2 x K table of BI-RADS categories (labelled cases only). BUSBRA is
    taken **per patient** (one image per patient, the higher BI-RADS if the sides differ), since left and
    right images of a patient are not independent. BUSBRA has no 4A/4B/4C subdivision, so SAHZU's
    `4A`, `4B` and `4C` are merged into `4` for the test (differences *within* category 4 cannot be seen).
    Some categories are sparse, so the p-value comes from a permutation of the dataset labels (the
    chi-square statistic is the test statistic) instead of the asymptotic chi-square distribution.
    Effect size: Cramér's V.
    """)
    return


@app.cell
def _(np, pd, tables_all):
    from scipy.stats import chi2_contingency

    _a = tables_all["BUSBRA (patients)"]
    _b = tables_all["SAHZU"]
    _a = _a.loc[_a["Pathology"].notna(), "BIRADS"].astype(str)
    _b = (
        _b.loc[_b["Pathology"].notna(), "BIRADS"]
        .astype(str)
        .str.replace(r"^4[ABC]$", "4", regex=True)
    )
    birads_test_table = pd.crosstab(
        pd.concat([_a, _b], ignore_index=True),
        np.repeat(["BUSBRA (patients)", "SAHZU"], [len(_a), len(_b)]),
    )[["BUSBRA (patients)", "SAHZU"]]


    def _chi2(counts):
        counts = counts[:, counts.sum(axis=0) > 0]
        expected = counts.sum(axis=1, keepdims=True) * counts.sum(axis=0) / counts.sum()
        return ((counts - expected) ** 2 / expected).sum()


    _cats = pd.factorize(pd.concat([_a, _b], ignore_index=True))[0]
    _k = _cats.max() + 1
    _group = np.repeat([0, 1], [len(_a), len(_b)])


    def _table(group):
        return np.bincount(group * _k + _cats, minlength=2 * _k).reshape(2, _k)


    _observed = _chi2(_table(_group))
    _rng = np.random.default_rng(0)
    _n_perm = 10_000
    _perm = np.array([_chi2(_table(_rng.permutation(_group))) for _ in range(_n_perm)])
    birads_p_perm = (1 + (_perm >= _observed - 1e-12).sum()) / (_n_perm + 1)
    _chi2_stat, birads_p_asym, _dof, _exp = chi2_contingency(birads_test_table.T.to_numpy())
    birads_chi2 = _chi2_stat
    birads_dof = _dof
    birads_cramers_v = float(
        np.sqrt(_chi2_stat / len(_group))
    )  # 2 groups: min(r-1, c-1) = 1
    birads_min_expected = float(_exp.min())
    return (
        birads_chi2,
        birads_cramers_v,
        birads_dof,
        birads_min_expected,
        birads_p_asym,
        birads_p_perm,
        birads_test_table,
    )


@app.cell
def _(
    birads_chi2,
    birads_cramers_v,
    birads_dof,
    birads_min_expected,
    birads_p_asym,
    birads_p_perm,
    birads_test_table,
    mo,
):
    mo.vstack(
        [
            mo.ui.table(birads_test_table.reset_index(names="BIRADS"), selection=None),
            mo.md(
                f"$\\chi^2({birads_dof}) = {birads_chi2:.1f}$, permutation $p = {birads_p_perm:.4f}$ "
                f"(10 000 permutations; asymptotic $p = {birads_p_asym:.2g}$), "
                f"Cramér's $V = {birads_cramers_v:.2f}$. Smallest expected count: {birads_min_expected:.1f}."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Combined cohort table (LaTeX)

    Benign / malignant and BI-RADS counts of the three datasets in one table, `n (% of labelled cases)`,
    exported to `outputs/tables/table_cohorts.tex` (only the `tabular`; needs booktabs).
    """)
    return


@app.cell
def _(ROOT_DIR, count_table, mo, pd, tables_all):
    _birads = {n: count_table(d, "BIRADS") for n, d in tables_all.items()}
    _names = list(tables_all)
    _totals = {n: int(tables_all[n]["Pathology"].notna().sum()) for n in _names}


    def _fmt(k, n):
        return f"{k} ({100 * k / n:.1f})"


    _rows = [
        (
            "Pathology",
            "Benign",
            [
                _fmt(int((tables_all[n]["Pathology"] == "benign").sum()), _totals[n])
                for n in _names
            ],
        )
    ]
    _rows.append(
        (
            "",
            "Malignant",
            [
                _fmt(int((tables_all[n]["Pathology"] == "malignant").sum()), _totals[n])
                for n in _names
            ],
        )
    )
    _categories = sorted({b for t in _birads.values() for b in t["BIRADS"]})
    for _i, _b in enumerate(_categories):
        _cells = []
        for n in _names:
            _t = _birads[n].set_index("BIRADS")
            _cells.append(
                _fmt(int(_t.loc[_b, "n"]), _totals[n]) if _b in _t.index else "0 (0.0)"
            )
        _rows.append(("BI-RADS" if _i == 0 else "", _b, _cells))
    _rows.append(("", "Labelled cases", [str(_totals[n]) for n in _names]))

    cohort_table = pd.DataFrame(
        [[g, c, *v] for g, c, v in _rows], columns=["group", "category", *_names]
    )
    _body = cohort_table.to_latex(index=False, header=False, escape=True).splitlines()
    # to_latex gives toprule / midrule / bottomrule around the (empty) header; rebuild it
    _data = [line for line in _body if not line.startswith("\\")]
    _header = " & & " + " & ".join(_names) + r" \\"
    _out = [
        "% Caption: Pathology and BI-RADS category of the lesions in BUSBRA, the held-out fold 1 of BUSBRA",
        "%   and SAHZU. Counts $n$ (percentage of the labelled cases).",
        "% Label: tab:cohorts",
        "% Note: BUSBRA counts are images (a patient can have a left and a right image); (patients) columns keep",
        "%   one image per patient (the higher BI-RADS if the two sides differ); SAHZU counts are cases.",
        "%   Cases without a pathology label are left out.",
        r"\begin{tabular}{ll" + "r" * len(_names) + "}",
        r"\toprule",
        _header,
        r"\midrule",
    ]
    for _line in _data:
        if _line.startswith("BI-RADS &"):
            _out.append(r"\midrule")
        if _line.startswith(" & Labelled"):
            _out.append(r"\midrule")
        _out.append(_line)
    _out += [r"\bottomrule", r"\end{tabular}", ""]
    _path = ROOT_DIR / "outputs" / "tables" / "table_cohorts.tex"
    _path.parent.mkdir(parents=True, exist_ok=True)
    _path.write_text("\n".join(_out))
    mo.vstack(
        [
            mo.md(f"Written to `{_path.relative_to(ROOT_DIR)}`"),
            mo.ui.table(cohort_table, selection=None),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Histology
    """)
    return


@app.cell
def _(count_table, tables):
    histology_tables = {name: count_table(df, "Histology") for name, df in tables.items()}
    return (histology_tables,)


@app.cell
def _(histology_tables, mo):
    mo.vstack(
        [
            mo.vstack(
                [
                    mo.md(f"**{n}** ({len(t)} classes)"),
                    mo.ui.table(t, selection=None, page_size=40),
                ]
            )
            for n, t in histology_tables.items()
        ]
    )
    return


@app.cell
def _(mo):
    other_threshold = mo.ui.number(
        start=0,
        stop=50,
        step=1,
        value=2,
        label="Histologies with at most this many cases go to *Other*",
    )
    other_threshold
    return (other_threshold,)


@app.cell
def _(ROOT_DIR, mo, other_threshold, tables):
    def _tex(s):
        return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


    _thr = int(other_threshold.value)
    _paths = []
    for _name, _df in tables.items():
        _df = _df[_df["Pathology"].notna()]
        _n = len(_df)
        _body, _other_names = [], {}
        for _group in ("malignant", "benign"):
            _counts = (
                _df.loc[_df["Pathology"] == _group, "Histology"]
                .fillna("missing")
                .value_counts()
            )
            _counts = _counts.sort_values(ascending=False, kind="stable")
            _kept, _other = _counts[_counts > _thr], _counts[_counts <= _thr]
            _rows = [(h, int(k)) for h, k in _kept.items()]
            if len(_other):
                _rows.append(("Other", int(_other.sum())))
                _other_names[_group] = [f"{h} ({k})" for h, k in _other.items()]
            _body.append(
                rf"\multicolumn{{3}}{{l}}{{\textit{{{_group.capitalize()}}} ($n = {int(_counts.sum())}$)}} \\"
            )
            _body += [rf"\quad {_tex(h)} & {k} & {100 * k / _n:.1f} \\" for h, k in _rows]
            if _group == "malignant":
                _body.append(r"\midrule")
        _others = (
            "; ".join(
                f"{g}: " + ", ".join(_tex(x) for x in v) for g, v in _other_names.items()
            )
            or "none"
        )
        _out = [
            f"% Caption: Histology of the lesions in {_name} ({_n} labelled cases), malignant then benign, in",
            f"%   descending order of count. Histologies with at most {_thr} cases are grouped in Other;",
            f"%   Other contains (count in parentheses) -- {_others}.",
            f"% Label: tab:histology_{_name.lower().replace(' ', '_')}",
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"Histology & $n$ & \% of cases \\",
            r"\midrule",
            *_body,
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
        _path = (
            ROOT_DIR
            / "outputs"
            / "tables"
            / f"table_histology_{_name.lower().replace(' ', '_')}.tex"
        )
        _path.write_text("\n".join(_out))
        _paths.append(str(_path.relative_to(ROOT_DIR)))
    mo.md("Written:\n\n" + "\n".join(f"- `{p}`" for p in _paths))
    return


@app.cell
def _(ROOT_DIR, mo, pd, tables_all):
    def _tex(s):
        return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


    _names = list(tables_all)
    _totals = {n: int(tables_all[n]["Pathology"].notna().sum()) for n in _names}
    _body = []
    for _group in ("malignant", "benign"):
        _cols = {}
        for _n in _names:
            _d = tables_all[_n]
            _cols[_n] = (
                _d.loc[_d["Pathology"] == _group, "Histology"]
                .fillna("missing")
                .value_counts()
            )
        # outer join on the histology name; a dataset without it gets NaN -> N/A
        _joined = pd.concat(_cols, axis=1, join="outer")
        _joined = _joined.loc[
            _joined.fillna(0).sum(axis=1).sort_values(ascending=False, kind="stable").index
        ]
        _body.append(
            r"\multicolumn{"
            + str(len(_names) + 1)
            + r"}{l}{\textit{"
            + _group.capitalize()
            + r"}} \\"
        )
        for _h, _r in _joined.iterrows():
            _cells = [
                "N/A"
                if _r[_n] != _r[_n]
                else f"{int(_r[_n])} ({100 * _r[_n] / _totals[_n]:.1f})"
                for _n in _names
            ]
            _body.append(rf"\quad {_tex(_h)} & " + " & ".join(_cells) + r" \\")
        if _group == "malignant":
            _body.append(r"\midrule")
    _out = [
        "% Caption: Histology of the lesions in BUSBRA, the held-out fold 1 of BUSBRA and SAHZU (BUSBRA also with",
        "%   one image per patient), malignant then benign, in descending order of the total count. Counts $n$ (percentage of the labelled cases of the",
        "%   dataset). N/A: the histology is not present in the dataset.",
        "% Label: tab:histology_all",
        r"\begin{tabular}{l" + "r" * len(_names) + "}",
        r"\toprule",
        "Histology & " + " & ".join(_names) + r" \\",
        r"\midrule",
        *_body,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    _path = ROOT_DIR / "outputs" / "tables" / "table_histology_all.tex"
    _path.write_text("\n".join(_out))
    mo.md(f"Written `{_path.relative_to(ROOT_DIR)}`")
    return


@app.cell
def _(histology_tables, mo, plt, save_figure, tables):
    _fig, _axes = plt.subplots(1, 3, figsize=(15, 6.5))
    for _ax, (_name, _t) in zip(_axes, histology_tables.items()):
        _t = _t.sort_values("n")
        _ax.barh(_t["Histology"], _t["benign"], color="C0", label="benign")
        _ax.barh(
            _t["Histology"],
            _t["malignant"],
            left=_t["benign"],
            color="C3",
            label="malignant",
        )
        _ax.set_title(f"{_name} (n = {int(tables[_name]['Pathology'].notna().sum())})")
        _ax.set_xlabel("count")
        _ax.tick_params(axis="y", labelsize=8)
    _axes[0].legend(loc="lower right")
    _fig.tight_layout()
    save_figure(_fig, __file__, "histology_counts")
    mo.mpl.interactive(_fig)
    return


@app.cell
def _(birads_tables, mo, plt, save_figure, tables):
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for _ax, (_name, _t) in zip(_axes, birads_tables.items()):
        _ax.bar(_t["BIRADS"], _t["benign"], color="C0", label="benign")
        _ax.bar(
            _t["BIRADS"],
            _t["malignant"],
            bottom=_t["benign"],
            color="C3",
            label="malignant",
        )
        _ax.set_title(f"{_name} (n = {int(tables[_name]['Pathology'].notna().sum())})")
        _ax.set_xlabel("BI-RADS")
        _ax.set_ylabel("count")
    _axes[0].legend()
    _fig.tight_layout()
    save_figure(_fig, __file__, "birads_counts")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Notes

    - BUSBRA has several images per patient (left/right), so its image-level counts are not patient-level counts
      (see the `patients` column).
    - SAHZU histology is the free-text `diagnostic` of the digest, merged by a hand-written mapping; a few
      labels there look questionable (e.g. `granuloma` and `phyllodes tumor` as malignant, `Without P`).
    """)
    return


if __name__ == "__main__":
    app.run()
