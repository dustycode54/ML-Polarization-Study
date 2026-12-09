"""Model comparison (step 10.7): the metrics from ``outputs/metrics.json``
plus out-of-fold ROC and precision-recall curves and the report figures."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import SERIES_COLORS, figure_path, load_metrics, page_header

page_header(
    "Model Comparison",
    "Nine classifiers and two baselines predict each county's winner from structural features. "
    "Cross-validation keeps all five elections of a county in the same fold, so no model is scored on a county it trained on.",
)

m = load_metrics()
models = m["models"]
final = m["final_model"]
GRID = "rgba(128,128,128,0.2)"

st.success(f"**Final model: {m['final_model_label']}.** Rule: {m['final_model_rule']}.", icon="✅")

KINDS = {
    "Nested CV (honest)": "nested_cv",
    "Grid-search CV (optimistic)": "grid_cv",
    "Pooled out-of-fold": "oof",
    "Temporal holdout (train 2008–2020, test 2024)": "temporal_holdout",
}
kind_label = st.segmented_control("Scores", list(KINDS), default="Nested CV (honest)", required=True)
kind = KINDS[kind_label]
st.caption(m["score_kinds"][kind].capitalize() + ".")

METRICS = {"pr_auc_d": "PR-AUC (D) ★", "roc_auc": "ROC-AUC", "balanced_accuracy": "Balanced accuracy",
           "accuracy": "Accuracy", "f1": "F1 (R)", "recall_d": "Recall (D)"}
rows = []
for key, mod in models.items():
    scores = mod.get(kind) or {}
    row = {"Model": mod["label"] + ("  (final)" if key == final else ""), "Type": "Baseline" if mod["baseline"] else "Model"}
    for metric, label in METRICS.items():
        v = scores.get(metric)
        if isinstance(v, dict):  # CV: mean ± std
            row[label] = v["mean"]
            if metric == "pr_auc_d":
                row["± std"] = v["std"]
        else:
            row[label] = v
    gap = m["capacity"]["overfit_gaps"].get(key)
    row["Train − CV gap"] = gap["gap"] if gap else None
    rows.append(row)
table = pd.DataFrame(rows).dropna(axis=1, how="all").sort_values(METRICS["pr_auc_d"], ascending=False)
num = {c: st.column_config.NumberColumn(format="%.3f") for c in table.columns if c not in ("Model", "Type")}
st.dataframe(table, hide_index=True, column_config=num, height=35 * (len(table) + 1) + 3)
st.caption("★ Headline metric: PR-AUC with Democratic wins as the positive class. D wins are the 19% minority "
           "(64 of 335 county-years), and PR-AUC for R sits near 0.99 for any reasonable model. "
           "Train − CV gap is PR-AUC(D) on the training folds minus on the held-out fold: bigger means more overfitting.")

# --- Curves -----------------------------------------------------------------
st.subheader("Out-of-fold ROC and precision-recall curves")
choices = {mod["label"]: key for key, mod in models.items()}
default = [models[k]["label"] for k in (final, "xgboost", "forest", "majority") if k in models]
picked = st.multiselect("Models (up to 4)", list(choices), default=default, max_selections=4)
# Colors are assigned in selection order (at most 4), so two picked models never share a hue.
color = {label: SERIES_COLORS[i] for i, label in enumerate(picked)}

c1, c2 = st.columns(2, gap="large")
roc, pr = go.Figure(), go.Figure()
roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#999999", width=1),
                         showlegend=False, hoverinfo="skip"))
for label in picked:
    mod = models[choices[label]]
    curves = mod["curves_oof"]
    roc.add_trace(go.Scatter(x=curves["roc"]["fpr"], y=curves["roc"]["tpr"], name=label, mode="lines",
                             line=dict(width=2, color=color[label], shape="hv"),
                             hovertemplate=f"{label}<br>FPR %{{x:.2f}}, TPR %{{y:.2f}}<extra></extra>"))
    pr.add_trace(go.Scatter(x=curves["pr_d"]["recall"], y=curves["pr_d"]["precision"], name=label, mode="lines",
                            line=dict(width=2, color=color[label], shape="hv"),
                            hovertemplate=f"{label}<br>recall %{{x:.2f}}, precision %{{y:.2f}}<extra></extra>"))
prevalence = m["n_d"] / m["n_rows"]
pr.add_hline(y=prevalence, line_dash="dot", line_color="#999999",
             annotation_text=f"chance ({prevalence:.2f})", annotation_position="bottom right")
for fig, title, xt, yt in ((roc, "ROC (positive = R)", "False positive rate", "True positive rate"),
                           (pr, "Precision-recall for D wins", "Recall (D)", "Precision (D)")):
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=420, margin=dict(l=10, r=10, t=50, b=40),
                      legend=dict(orientation="h", y=-0.2, x=0),
                      xaxis=dict(title=xt, range=[0, 1], gridcolor=GRID, zeroline=False),
                      yaxis=dict(title=yt, range=[0, 1.02], gridcolor=GRID, zeroline=False))
c1.plotly_chart(roc)
c2.plotly_chart(pr)

# --- Confusion matrix -------------------------------------------------------
a, b = st.columns([2, 3], gap="large")
with a:
    cm = models[final]["confusion_matrix_oof"]
    labels = cm["labels"]
    st.markdown(f"**{m['final_model_label']}: out-of-fold confusion matrix** (335 county-years)")
    st.dataframe(
        pd.DataFrame(cm["matrix"], index=[f"Actual {l}" for l in labels], columns=[f"Predicted {l}" for l in labels]),
    )
    (dd, dr), (rd, rr) = cm["matrix"]
    st.caption(f"It finds {dd} of {dd + dr} Democratic wins. Most errors ({rd}) are Republican wins predicted D: "
               "counties whose demographics look Democratic but that vote Republican (see the outlier analysis).")
with b:
    params = models[final]["best_params"]
    st.markdown("**Why logistic regression?**")
    st.markdown(
        f"- Tuned hyperparameters: `{params}`.\n"
        "- Among the Phase 5 models, soft voting has the best nested PR-AUC(D) (0.83); logistic regression (0.82) is "
        "within one standard error and the most interpretable, so the rule picks it.\n"
        "- It is also the most stable: best mean over 10 fold seeds (0.91) and the smallest train − CV gap of the Phase 5 models.\n"
        "- The SVMs (Phase 6) score a little higher on these folds but were compared, not eligible. The LR-on-5-PCs "
        "baseline tops this one seed but drops to 0.85 averaged over seeds.\n"
        "- Its SHAP values are exact, which the What-If page uses to explain predictions live.\n"
    )

with st.expander("Report figures"):
    for name, cap in [("clf_comparison.png", "Nested-CV comparison"), ("clf_roc_pr.png", "ROC and PR curves"),
                      ("clf_confusion_matrices.png", "Confusion matrices"), ("clf_capacity_curves.png", "Validation curves (capacity)"),
                      ("clf_shap_summary_final.png", "SHAP summary, final model"), ("clf_logreg_coefficients.png", "LR coefficients")]:
        st.image(str(figure_path(name)), caption=cap)

