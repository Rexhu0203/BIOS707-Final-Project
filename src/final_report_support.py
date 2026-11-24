"""Read and display saved final-project artifacts. No estimation or file writes."""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
from html.parser import HTMLParser
from pathlib import Path

from IPython.display import HTML, display


class _StoredTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.value = [], [], []
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.value, self.in_cell = [], True

    def handle_data(self, text):
        if self.in_cell:
            self.value.append(text)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.row.append("".join(self.value).strip())
            self.in_cell = False
        elif tag == "tr":
            self.rows.append(self.row)


def load_saved_results(root: Path) -> dict:
    """Load final saved values and audit their consistency without running analysis."""
    root = Path(root)
    sources = {}

    def read(path):
        data = (root / path).read_bytes()
        sources[path] = hashlib.sha256(data).hexdigest()
        return data

    def read_csv(path):
        return list(csv.DictReader(io.StringIO(read(path).decode("utf-8-sig"))))

    names = ["cohort_summary", "test_metrics", "bootstrap_test_metrics", "bootstrap_model_differences",
             "cross_validation_results", "forest_endpoint_comparison", "forest_permutation_importance",
             "logistic_coefficients", "split_manifest", "test_predictions"]
    saved = {n: read_csv(f"reports/modeling/{n}.csv") for n in names}
    cohorts = {e: read_csv(f"data/processed/{e}_analysis.csv") for e in ("primary", "sensitivity")}
    # Reuse the read-only arithmetic/membership audit from the results-review utility.
    from src.build_results_review import verify_saved_inputs
    partitions = verify_saved_inputs(cohorts, saved["test_predictions"], saved["split_manifest"],
                                    saved["test_metrics"], saved["bootstrap_test_metrics"])
    nb2 = json.loads(read("notebooks/02_data_preparation.ipynb"))
    parser = _StoredTable()
    parser.feed("".join(nb2["cells"][9]["outputs"][0]["data"]["text/html"]))
    headers = parser.rows[0]
    missingness = {r[0]: dict(zip(headers[1:], r[1:])) for r in parser.rows[1:]}
    assert len(missingness) == 41
    for feature, values in missingness.items():
        for endpoint, field in [("primary", "primary_missing_n"), ("sensitivity", "eligible_missing_n")]:
            assert sum(r[feature] == "" for r in cohorts[endpoint]) == int(values[field])
    cohort_rows = []
    for r in saved["cohort_summary"]:
        e = r["endpoint"]
        train = next(p for p in partitions if p["Endpoint"] == e and p["Partition"] == "train")
        test = next(p for p in partitions if p["Endpoint"] == e and p["Partition"] == "test")
        cohort_rows.append(["Primary: survivor LOS >14 days" if e == "primary" else "Sensitivity: death or LOS >14 days",
                            f'{int(r["stays"]):,}', f'{int(r["events"]):,} ({float(r["event_percent"]):.1f}%)',
                            f'{train["Stays"]:,} ({train["Events"]:,})', f'{test["Stays"]:,} ({test["Events"]:,})'])
    tables = {"cohort": {
        "columns": ["Analysis", "Total stays", "Events (%)", "Training stays (events)", "Test stays (events)"],
        "rows": cohort_rows,
        "caption": "Table 1. Final cohorts and fixed train/test partitions. Events follow the outcome definition for each analysis. Source: cohort_summary.csv, split_manifest.csv, and processed outcomes."}}

    def ci(row, metric):
        return f'{float(row[metric]):.4f} ({float(row[metric+"_ci_lower"]):.4f}, {float(row[metric+"_ci_upper"]):.4f})'

    selected = ["TroponinI", "Cholesterol", "TroponinT", "RespRate", "Albumin", "Height", "MechVent", "Weight", "Urine", "Age"]
    for key, features, caption in [
        ("missingness", selected, "Table 2. Selected final-cohort predictor missingness before imputation. Values are the original saved Notebook 02 counts and percentages, not the earlier Notebook 01 availability estimates."),
        ("all_missingness", list(missingness), "Table A1. Complete final-cohort missingness from Notebook 02, cell 9. Percentages retain the saved two-decimal precision.")]:
        tables[key] = {"columns": ["Predictor", "Primary missing n (%)", "Sensitivity missing n (%)"],
                       "rows": [[f, f'{int(missingness[f]["primary_missing_n"]):,} ({missingness[f]["primary_missing_percent"]}%)',
                                 f'{int(missingness[f]["eligible_missing_n"]):,} ({missingness[f]["eligible_missing_percent"]}%)'] for f in features],
                       "caption": caption}
    for endpoint, table_number, pair_number in [("primary", 3, 4), ("sensitivity", 5, 6)]:
        tables[endpoint + "_metrics"] = {
            "columns": ["Model", "Test AUROC (95% CI)", "Test Brier score (95% CI)"],
            "rows": [[r["model"], ci(r, "AUROC"), ci(r, "Brier")] for r in saved["bootstrap_test_metrics"] if r["endpoint"] == endpoint],
            "caption": f"Table {table_number}. {endpoint.capitalize()} held-out performance with 95% percentile bootstrap confidence intervals. Higher AUROC and lower Brier score are favorable. Source: bootstrap_test_metrics.csv."}
        tables[endpoint + "_pairs"] = {
            "columns": ["Model A versus model B", "AUROC difference (95% CI)", "Brier improvement (95% CI)"],
            "rows": [[r["model_A"] + " versus " + r["model_B"], ci(r, "AUROC_difference"), ci(r, "Brier_improvement")]
                     for r in saved["bootstrap_model_differences"] if r["endpoint"] == endpoint],
            "caption": f"Table {pair_number}. {endpoint.capitalize()} paired comparisons. AUROC difference = A minus B; Brier improvement = B minus A. Positive values favor A. Intervals condition on fitted models, the split, and class counts. Source: bootstrap_model_differences.csv."}
    tables["calibration"] = {
        "columns": ["Outcome", "Model", "Joint intercept", "Slope", "Calibration-in-the-large"],
        "rows": [[r["endpoint"].capitalize(), r["model"], *[f'{float(r[c]):.4f}' for c in
                  ("calibration_intercept", "calibration_slope", "calibration_in_large")]]
                 for r in saved["test_metrics"] if r["model"] != "Training prevalence reference"],
        "caption": "Table 7. Saved test-set calibration diagnostics. Ideal joint intercept and slope are 0 and 1; ideal calibration-in-the-large is 0. Confidence intervals were not computed. Source: test_metrics.csv."}
    ranking = {r["feature"]: r for r in saved["forest_endpoint_comparison"]}
    leaders = ["GCS", "ICUType", "Albumin", "Urine", "MechVent", "BUN", "HR"]
    tables["importance"] = {
        "columns": ["Predictor", "Primary AUROC decrease", "Primary rank", "Composite AUROC decrease", "Composite rank"],
        "rows": [[f, f'{float(ranking[f]["primary"]):.4f}', str(int(float(ranking[f]["primary_rank"]))),
                  f'{float(ranking[f]["sensitivity"]):.4f}', str(int(float(ranking[f]["sensitivity_rank"])))] for f in leaders],
        "caption": "Table 8. Selected original forest permutation-importance results for the survivor LOS and death-or-LOS composite outcomes. Rank 1 is the largest mean AUROC decrease. These are different populations and endpoints. Source: forest_endpoint_comparison.csv."}
    import ast
    cv_rows = []
    for r in saved["cross_validation_results"]:
        if r["rank_test_score"] != "1":
            continue
        params = ast.literal_eval(r["params"])
        if r["model"] == "Baseline logistic":
            setting = "Fixed: Age, Gender, ICUType"
        elif r["model"] == "Ridge logistic":
            setting = f'C = {params["model__C"]:g}'
        else:
            depth = params["model__max_depth"]
            setting = f'Depth = {"unlimited" if depth is None else depth}; minimum leaf = {params["model__min_samples_leaf"]}'
        cv_rows.append([r["endpoint"].capitalize(), r["model"], setting,
                        f'{float(r["mean_test_score"]):.4f}', f'{float(r["std_test_score"]):.4f}'])
    tables["cv"] = {"columns": ["Outcome", "Model", "Selected specification", "Mean CV AUROC", "Fold SD"], "rows": cv_rows,
                    "caption": "Table A2. Selected settings and training-CV AUROC. Fold SD is not a confidence interval. These scores were used for selection and are not independent performance estimates. Source: cross_validation_results.csv."}
    figures = {}
    for endpoint in ("primary", "sensitivity"):
        for kind in ("evaluation", "importance"):
            name = endpoint + "_" + kind
            figures[name] = read(f"figures/modeling/{name}.png")
    nb1 = json.loads(read("notebooks/01_data_exploration.ipynb"))
    outputs = [o["data"]["image/png"] for o in nb1["cells"][15]["outputs"] if "image/png" in o.get("data", {})]
    figures["historical_los"] = base64.b64decode("".join(outputs[0]))
    for path in ["notebooks/03_modeling_and_evaluation.ipynb", "707-proposal.md", "README.md", "pixi.toml", "pixi.lock",
                 "output/final_results_review.html", "output/review_sources/official_project_requirements.html",
                 "output/final_report_sources/course_index_main.html", "reports/presentation/presentation_content.json"]:
        read(path)
    return {"tables": tables, "figures": figures, "sources": sources, "saved": saved}


def show_table(results: dict, name: str) -> None:
    data = results["tables"][name]
    headers = "".join(f'<th scope="col">{html.escape(c)}</th>' for c in data["columns"])
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in data["rows"])
    display(HTML(f'<div class="report-table"><table data-result-table="{html.escape(name)}"><caption>{html.escape(data["caption"])}</caption>'
                 f'<thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>'))


def show_figure(results: dict, name: str, caption: str) -> None:
    image = results["figures"][name]
    assert image.startswith(b"\x89PNG\r\n\x1a\n")
    uri = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    display(HTML(f'<figure data-result-figure="{html.escape(name)}"><img src="{uri}" alt="{html.escape(caption)}">'
                 f'<figcaption>{html.escape(caption)}</figcaption></figure>'))
