"""
Verified environment: Python 3.10, numpy 2.2.5, pandas 2.3.3, scipy 1.15.3,
scikit-learn 1.6.1, statsmodels 0.14.6, xgboost 3.0.5, matplotlib 3.10.7.
"""

from dataclasses import dataclass, replace
from itertools import product
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.optimize import linprog
from scipy.stats import false_discovery_control
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from xgboost import DMatrix, XGBClassifier



def clr_percent(abundance_pct, pseudocount=0.005):
    """Apply the pseudocount to all reference genera before selecting any panel."""
    if not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError("The pseudocount must be positive, in percentage points.")
    if abundance_pct.index.has_duplicates or abundance_pct.columns.has_duplicates:
        raise ValueError("Patient and genus labels must be unique.")
    pct = abundance_pct.rename(columns=lambda c: c.removeprefix("genus__")).sort_index(axis=1)
    if pct.columns.has_duplicates or pct.shape[1] < 2:
        raise ValueError("Supply distinct reference genera.")
    values = np.ascontiguousarray(pct.to_numpy(dtype=float))
    if not np.isfinite(values).all() or (values < 0).any() or (values > 100).any():
        raise ValueError("Expected complete, nonnegative abundances in percentage points.")
    log_abundance = np.log(values + pseudocount)
    return pd.DataFrame(log_abundance - log_abundance.mean(axis=1, keepdims=True),
                        index=pct.index, columns=pct.columns)


def clinical_design(clinical):
    data = clinical.loc[:, ["age", "bmi", "sex", "smoking"]].astype(float)
    if (not np.isfinite(data.to_numpy()).all() or not data.sex.isin([1, 2]).all()
            or not data.smoking.isin([0, 1, 2]).all()):
        raise ValueError("Check complete-case eligibility and the clinical source codes.")
    return pd.DataFrame(dict(age=data.age, bmi=data.bmi, sex_female=data.sex.eq(2),
                             smoking_current=data.smoking.eq(1),
                             smoking_former=data.smoking.eq(2)), index=data.index).astype(float)


def scaled_design(display, train):
    """Center/scale continuous clinical variables and genus CLRs on training rows."""
    continuous = ["age", "bmi", *display.columns[5:]]
    fit = display.iloc[train][continuous]
    scaled = display.copy()
    scaled[continuous] = (display[continuous] - fit.mean()) / fit.std(ddof=0).replace(0, 1)
    return scaled


def screen_genera(clinical, clr, outcome):
    """All arguments here contain discovery patients only. The CLR coefficients sum to zero."""
    if not clinical.index.equals(clr.index) or not clinical.index.equals(outcome.index):
        raise ValueError("Misaligned discovery inputs.")
    basis = helmert(clr.shape[1]).T
    design = np.column_stack((np.ones(len(outcome)), clinical, clr @ basis))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("The joint screening design is rank deficient.")
    signed = (2 * outcome.to_numpy()[:, None] - 1) * design
    signed /= np.max(np.abs(signed), axis=0)
    test = linprog(-signed.mean(axis=0), A_ub=-signed, b_ub=np.zeros(len(signed)),
                   bounds=(-1, 1), method="highs-ipm")
    if not test.success or -test.fun > 1e-7:
        raise ValueError("Unable to estimate a finite unpenalized screening model.")
    fit = sm.GLM(outcome.to_numpy(), design, family=sm.families.Binomial()).fit(maxiter=200, tol=1e-12)
    contrasts = np.column_stack((np.zeros((len(basis), 1 + clinical.shape[1])), basis))
    wald = fit.t_test(contrasts)
    if not fit.converged or not np.isfinite(wald.pvalue).all():
        raise ValueError("The screening model did not yield finite Wald tests.")
    return pd.DataFrame({"beta": wald.effect, "p": wald.pvalue,
                         "q": false_discovery_control(wald.pvalue)}, index=clr.columns)



@dataclass(frozen=True)
class Tree:
    depth: int
    bins: int
    child: float
    gamma: float
    alpha: float
    l2: float
    rows: float
    cols: float
    monotone: bool = False


CLINICAL_TREE = Tree(2, 64, 4, 1.5, 0.25, 8, 0.85, 1.0)
COMBINED_TREE = Tree(2, 8, 2, 0, 0, 2, 0.9, 0.25, True)


def tree_grid(combined):
    if not combined:
        return [replace(CLINICAL_TREE, gamma=g, child=w, cols=c)
                for c, g, w in product((0.8, 0.6, 1.0), (0.2, 0.5, 1.0, 1.5), (4, 5.5, 7.5))]
    reference = Tree(2, 64, 7.5, 1.5, 0.25, 8, 0.85, 0.60)
    shapes = [(1, 8), (1, 32), (2, 8), (2, 32), (3, 16)]
    profiles = [(2, 0, 0, 2, 0.90, 0.25), (6, 0, 0.10, 8, 0.85, 0.60),
                (12, 0.5, 0.50, 20, 0.85, 1.0)]
    return [reference] + [Tree(*shape, *profile, sign)
                          for shape, profile, sign in product(shapes, profiles, (False, True))]


def fit_model(train, y, tree=None, random_state=None):
    """tree=None gives ordinary unpenalized logistic regression."""
    logistic = LogisticRegression(penalty=None, solver="lbfgs", max_iter=3000, tol=1e-4,
                                  random_state=random_state)
    if tree is None:
        return logistic.fit(train, y)
    options = {}
    if train.shape[1] > 5:
        clinical_positions = list(range(5))
        paths = [clinical_positions + [j] for j in range(5, train.shape[1])]
        options["interaction_constraints"] = json.dumps(paths)
        if tree.monotone:
            coefficients = logistic.fit(train, y).coef_[0][5:]
            options["monotone_constraints"] = tuple([0] * 5 + np.sign(coefficients).astype(int).tolist())
    model = XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                          n_estimators=1080, learning_rate=0.005, max_depth=tree.depth,
                          max_bin=tree.bins, min_child_weight=tree.child, gamma=tree.gamma,
                          reg_alpha=tree.alpha, reg_lambda=tree.l2, subsample=tree.rows,
                          colsample_bytree=tree.cols, scale_pos_weight=1, random_state=random_state,
                          n_jobs=1, **options)
    return model.fit(train, y)


def select_and_predict(display, outcome, discovery_rows, test_rows, candidates, folds, random_state=None):
    """Use discovery CV to select a setting and a cutoff, then score the holdout once."""
    observed = outcome.iloc[discovery_rows].to_numpy()
    probabilities = np.empty((len(observed), len(candidates)))
    scores = np.empty((folds, len(candidates)))
    cv = StratifiedKFold(folds, shuffle=True, random_state=random_state)
    for fold, (train, valid) in enumerate(cv.split(discovery_rows, observed)):
        scaled = scaled_design(display, discovery_rows[train])
        for j, setting in enumerate(candidates):
            model = fit_model(scaled.iloc[discovery_rows[train]], observed[train], setting)
            p = model.predict_proba(scaled.iloc[discovery_rows[valid]])[:, 1]
            probabilities[valid, j] = p
            scores[fold, j] = roc_auc_score(observed[valid], p)
    means = scores.mean(axis=0)
    best = np.flatnonzero(means >= means.max() - 1e-12)[0]
    fpr, tpr, cutoffs = roc_curve(observed, probabilities[:, best], drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= 0.30 + 1e-12)
    threshold = cutoffs[eligible[tpr[eligible].argmax()]]
    scaled = scaled_design(display, discovery_rows)
    model = fit_model(scaled.iloc[discovery_rows], observed, candidates[best])
    prediction = model.predict_proba(scaled.iloc[test_rows])[:, 1].astype(float)
    return prediction, threshold, candidates[best]


def performance(y, p, threshold):
    call = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, call, labels=[0, 1]).ravel()
    return dict(AUROC=roc_auc_score(y, p), AP=average_precision_score(y, p),
                Brier=brier_score_loss(y, p), accuracy=accuracy_score(y, call),
                recall=tp/(tp+fn), specificity=tn/(tn+fp), PPV=tp/(tp+fp) if tp+fp else np.nan,
                threshold=threshold)


def crossfit_shap(display, y, assignments, tree):
    """Average signed contributions across repeats per patient before ranking by magnitude."""
    fold_table = assignments.pivot(index="sample_id", columns="repeat", values="fold")
    if set(fold_table.index) != set(display.index):
        raise ValueError("SHAP fold assignments must cover exactly the analysis patients.")
    fold_table = fold_table.loc[display.index]
    if (fold_table.shape[1] != 10 or fold_table.isna().any().any()
            or not fold_table.nunique().eq(5).all()):
        raise ValueError("Expected one validation fold per patient in each of ten five-fold repeats.")
    n, d = display.shape
    contributions = np.zeros((n, d))
    interactions = np.zeros((n, d, d))
    for repeat in fold_table:
        labels = fold_table[repeat].to_numpy()
        for fold in np.unique(labels):
            train, valid = np.flatnonzero(labels != fold), np.flatnonzero(labels == fold)
            scaled = scaled_design(display, train)
            booster = fit_model(scaled.iloc[train], y.iloc[train], tree).get_booster()
            data = DMatrix(scaled.iloc[valid], nthread=1)
            phi = booster.predict(data, pred_contribs=True)
            matrix = booster.predict(data, pred_interactions=True)
            np.testing.assert_allclose(matrix.sum(axis=2), phi, atol=2e-5, rtol=0)
            contributions[valid] += phi[:, :-1]
            offdiag = matrix[:, :-1, :-1] + matrix[:, :-1, :-1].transpose(0, 2, 1)
            offdiag[:, np.arange(d), np.arange(d)] = 0
            interactions[valid] += offdiag
    return contributions / len(fold_table.columns), interactions / len(fold_table.columns)



def plot_roc(y, probability, random_state=None):
    """Held-out combined model; pointwise 95% interval from 10,000 patient bootstraps."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    rng = np.random.default_rng(random_state)
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order]) != 0), len(p) - 1]
    grid = np.linspace(0, 1, 201)
    curves = []
    while len(curves) < 10000:
        weights = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=10000-len(curves))
        for sample in weights[:, order]:
            pos = np.cumsum(sample * y[order])[ends]
            neg = np.cumsum(sample * (1 - y[order]))[ends]
            if pos[-1] and neg[-1]:
                curves.append(np.interp(grid, np.r_[0, neg / neg[-1]], np.r_[0, pos / pos[-1]]))
    lower, upper = np.quantile(curves, [0.025, 0.975], axis=0)
    fig, ax = plt.subplots(figsize=(4.8, 4.8), layout="constrained")
    ax.fill_between(grid, lower, upper, color="#C7E2F1", alpha=.8,
                    label="95% pointwise bootstrap interval")
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    ax.plot(fpr, tpr, color="#0072B2", lw=2.1, label=f"XGBoost (AUROC = {roc_auc_score(y,p):.3f})")
    ax.plot([0, 1], [0, 1], color="#777777", ls=":", label="Chance")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate",
           aspect="equal")
    ax.legend(loc="lower right", frameon=False, fontsize=7.7)
    return fig


def taxon_label(name, narrow=False):
    space = "\n" if narrow else " "
    if name == "TM7_phylum_sp._oral_clone_DR034":
        return "TM7 oral clone" + space + "DR034"
    if name.endswith("_unidentified"):
        return "Unidentified" + space + r"$\mathit{" + name.split("_")[0] + "}$"
    if name.startswith("GCA"):
        return name.replace("_", "-")
    parts = name.split("_", 1)
    formal = r"$\mathit{" + parts[0] + "}$"
    suffix = parts[1].replace("UCG_", "UCG-").replace("_", " ") if len(parts) == 2 else ""
    return formal + (space + suffix if suffix else "")


def scatter_panel(fig, slot, letter, genus, display, values, partner=None):
    x = display[genus].to_numpy()
    if partner is None:
        grid = slot.subgridspec(2, 1, height_ratios=(1, .12), hspace=.025)
        ax = fig.add_subplot(grid[0])
        hist = fig.add_subplot(grid[1], sharex=ax)
        ax.scatter(x, values, s=11, alpha=.49, linewidths=0, color=plt.get_cmap("cool")(.5))
        hist.hist(x, bins=24, color="#BDBDBD", alpha=.78)
        hist.set(yticks=[], xlabel="Genus CLR value")
        hist.spines["left"].set_visible(False)
        ax.tick_params(labelbottom=False)
        title = taxon_label(genus)
        ax.set_ylabel("SHAP value (log-odds)")
    else:
        grid = slot.subgridspec(1, 2, width_ratios=(1, .024), wspace=.025)
        ax = fig.add_subplot(grid[0])
        dots = ax.scatter(x, values, c=display[partner], cmap="cool", s=12, alpha=.49, linewidths=0)
        cb = fig.colorbar(dots, cax=fig.add_subplot(grid[1]))
        cb.set_label("Age (years)" if partner == "age" else "BMI (kg/m²)")
        cb.locator = MaxNLocator(4)
        cb.update_ticks()
        cb.outline.set_visible(False)
        counts, edges = np.histogram(x, bins=20)
        ax.bar(edges[:-1], .105 * counts / counts.max(), width=np.diff(edges), align="edge",
               color="#DDDDDD", transform=ax.get_xaxis_transform(), zorder=0)
        title = ("Age" if partner == "age" else "BMI") + " × " + taxon_label(genus)
        ax.set(xlabel=taxon_label(genus) + " CLR value", ylabel="SHAP interaction effect (log-odds)")
    # Aggregate repeated CLR values for LOWESS, keeping every patient in the scatter.
    measured = pd.DataFrame({"x": x, "value": values}).groupby("x", as_index=False).value.median()
    if len(measured) >= 3:
        curve = lowess(measured.value, measured.x, frac=.30 if partner else .28, it=1)
        left, right = np.quantile(x, [.05, .95])
        center = curve[(curve[:, 0] >= left) & (curve[:, 0] <= right)]
        ax.plot(center[:, 0], center[:, 1], color="#E69F00", lw=2.3)
    ax.axhline(0, color="#8c8c8c", ls=":", lw=.9, zorder=0)
    ax.set_title(f"({letter})  {title}", loc="left", fontweight="bold", pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def plot_explanations(display, shap_values, interaction_values):
    """Figure 6: top eight genera. Figure 7: top two age/BMI–genus pairs."""
    genera = display.columns[5:]
    importance = pd.Series(np.abs(shap_values[:, 5:]).mean(axis=0), index=genera,
                           name="mean_abs_shap").sort_values(ascending=False, kind="stable")
    if len(importance) < 8:
        raise ValueError("Figure 6 requires at least eight selected genera.")
    top = importance.index[:8]
    first = plt.figure(figsize=(10.8, 6.7), layout="constrained")
    grid = first.add_gridspec(2, 3, width_ratios=(.82, 1.16, 1.16), wspace=.16, hspace=.16)
    bars = first.add_subplot(grid[:, 0])
    vals = importance.loc[top[::-1]]
    bars.barh(range(8), vals, color="#2B83BA", height=.7)
    bars.set_yticks(range(8), [taxon_label(g, narrow=True) for g in vals.index], fontsize=7.2)
    for pos, val in enumerate(vals):
        bars.text(val + vals.max() * .025, pos, f"{val:.3f}", va="center", fontsize=6.8)
    bars.set(xlim=(0, vals.max() * 1.23), xlabel="Mean |SHAP value|")
    bars.set_title("(A)  Microbial feature importance", loc="left", fontweight="bold")
    bars.xaxis.set_major_locator(MaxNLocator(4))
    bars.grid(axis="x", lw=.5, alpha=.5)
    bars.set_axisbelow(True)
    second = plt.figure(figsize=(7.6, 5.8), layout="constrained")
    lower = second.add_gridspec(2, 2, wspace=.15, hspace=.14)
    panels = [(first, grid[r, c]) for r in range(2) for c in (1, 2)]
    panels.extend((second, lower[r, c]) for r in range(2) for c in range(2))
    for name, letter, (fig, slot) in zip(top, "BCDEFGHI", panels):
        scatter_panel(fig, slot, letter, name, display, shap_values[:, display.columns.get_loc(name)])

    pairs = []
    for partner, name in product(("age", "bmi"), genera):
        i, j = display.columns.get_loc(partner), display.columns.get_loc(name)
        pairs.append((partner, name, np.abs(interaction_values[:, i, j]).mean()))
    ranked = pd.DataFrame(pairs, columns=["partner", "genus", "mean_abs_interaction"]).sort_values(
        ["mean_abs_interaction", "partner", "genus"], ascending=[False, True, True], ignore_index=True)
    third = plt.figure(figsize=(7.4, 4), layout="constrained")
    grid = third.add_gridspec(1, 2, wspace=.1)
    for k, row in enumerate(ranked.head(2).itertuples()):
        i, j = display.columns.get_loc(row.partner), display.columns.get_loc(row.genus)
        scatter_panel(third, grid[k], "AB"[k], row.genus, display, interaction_values[:, i, j], row.partner)
    return {"figure6_A-E": first, "figure6_F-I": second, "figure7_interactions": third}, importance, ranked


def run_methods(clinical, abundance_pct, ocular, discovery, shap_folds, *, retune=False):
    """Run with prepared, indexed inputs and return results and open figure objects."""
    index = clinical.index
    if index.has_duplicates or not all(index.equals(x.index) for x in (abundance_pct, ocular, discovery)):
        raise ValueError("All four inputs must have identical ordered, unique patient indices.")
    if (not pd.api.types.is_bool_dtype(discovery) or discovery.isna().any()
            or not ocular.isin([0, 1]).all()):
        raise ValueError("Expected a boolean discovery mask and complete binary outcomes.")
    if abundance_pct.shape[1] != 106:
        raise ValueError("Supply the complete 106-genus reference before screening.")
    train = np.flatnonzero(discovery.to_numpy(dtype=bool))
    test = np.flatnonzero(~discovery.to_numpy(dtype=bool))
    y = ocular.astype(int)
    if y.iloc[train].value_counts().reindex([0, 1], fill_value=0).min() < 10 or y.iloc[test].nunique() != 2:
        raise ValueError("Insufficient records in one class for the specified evaluation.")
    clinical = clinical_design(clinical)
    clr = clr_percent(abundance_pct)
    tests = screen_genera(scaled_design(clinical, train).iloc[train], clr.iloc[train], y.iloc[train])
    panel = sorted(tests.index[tests.p < .05])
    combined = pd.concat([clinical, clr[panel]], axis=1, verify_integrity=True)
    predictions = pd.DataFrame({"ocular": y.iloc[test]})
    metrics, settings = {}, {}
    for arm, predictors in [("clinical", clinical), ("combined", combined)]:
        for algorithm in ("logistic", "xgboost"):
            key = f"{algorithm}_{arm}"
            joint_tree = algorithm == "xgboost" and arm == "combined"
            candidates = [None]
            if algorithm == "xgboost":
                candidates = tree_grid(arm == "combined") if retune else [
                    COMBINED_TREE if arm == "combined" else CLINICAL_TREE]
            p, cutoff, settings[key] = select_and_predict(
                predictors, y, train, test, candidates, 4 if joint_tree else 10)
            predictions[key] = p
            metrics[key] = performance(y.iloc[test], p, cutoff)
    shap_values, interactions = crossfit_shap(combined, y, shap_folds, settings["xgboost_combined"])
    style = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
             "axes.spines.top": False, "axes.spines.right": False, "font.size": 8,
             "axes.titlesize": 9, "pdf.fonttype": 42}
    with plt.rc_context(style):
        figures, importance, pairs = plot_explanations(combined, shap_values, interactions)
        figures["figure5_roc"] = plot_roc(y.iloc[test], predictions["xgboost_combined"])
    return {"screening": tests, "panel": panel, "settings": settings, "predictions": predictions,
            "metrics": pd.DataFrame(metrics).T, "importance": importance, "pairs": pairs,
            "figures": figures}
