"""Assemble an offline results review from saved artifacts; never execute notebooks.

Run from any directory with Python 3.12+, or use `pixi run results-review`.
Uses only the standard library. Writes only output/final_results_review.html.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "output/final_results_review.html"
COURSE_URL = "https://steverozen.github.io/biostat707_2026/project_ideas.html"
SOURCES: dict[str, str] = {}


def read_bytes(relative: str) -> bytes:
    data = (ROOT / relative).read_bytes()
    SOURCES[relative] = hashlib.sha256(data).hexdigest()
    return data


def read_text(relative: str) -> str:
    return read_bytes(relative).decode("utf-8-sig")


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def load_csv(name: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(read_text(name))))


def notebook(name: str) -> dict:
    return json.loads(read_text(f"notebooks/{name}.ipynb"))


def mime_text(value: str | list[str]) -> str:
    return "".join(value) if isinstance(value, list) else value


def saved_table(nb: dict, cell: int, output: int, caption: str) -> str:
    # Use original stored table HTML, retaining its precision and missing entries.
    data = nb["cells"][cell]["outputs"][output]["data"]
    content = mime_text(data["text/html"])
    assert "<table" in content
    return f'<p class="source">{esc(caption)}</p><div class="table-wrap">{content}</div>'


def table(rows: list[dict], caption: str, digits: int | None = 4) -> str:
    assert rows, caption
    columns = list(rows[0])

    def format_value(value: object) -> str:
        if value is None or value == "":
            return '<span class="muted">Not available</span>'
        if digits is not None and isinstance(value, float):
            return esc(f"{value:.{digits}f}")
        return esc(value)

    head = "".join(f'<th scope="col">{esc(c)}</th>' for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{format_value(r[c])}</td>" for c in columns) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table><caption>{esc(caption)}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def figure(data: bytes, caption: str, alt: str) -> str:
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), caption
    return ('<figure><a href="data:image/png;base64,' + base64.b64encode(data).decode("ascii") +
            '" target="_blank" rel="noopener"><img loading="lazy" src="data:image/png;base64,' +
            base64.b64encode(data).decode("ascii") + f'" alt="{esc(alt)}"></a><figcaption>{esc(caption)}</figcaption></figure>')


def file_figure(path: str, caption: str) -> str:
    return figure(read_bytes(path), caption + " Source: " + path, caption)


def csv_details(name: str, caption: str) -> str:
    path = f"reports/modeling/{name}.csv"
    text = read_text(path)
    rows = list(csv.DictReader(io.StringIO(text)))
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return (f'<details><summary>{esc(caption)} ({len(rows)} rows; original values)</summary>' +
            f'<p><a download="{esc(name)}.csv" href="data:text/csv;base64,{encoded}">Download original CSV</a></p>' +
            table(rows, path, digits=None) + '</details>')


def section(identifier: str, title: str, content: str) -> str:
    return f'<section id="{identifier}"><h2>{esc(title)}</h2>{content}</section>'


def verify_saved_inputs(cohorts, predictions, manifest, metrics, intervals) -> list[dict]:
    """Audit joins/counts and saved metric agreement; no model or diagnostic fits."""
    summaries = []
    for endpoint, target, expected_n, expected_events in [
        ("primary", "prolonged_stay", 3385, 1025),
        ("sensitivity", "composite_outcome", 3939, 1579),
    ]:
        cohort = cohorts[endpoint]
        by_id = {r["RecordID"]: r for r in cohort}
        assert len(by_id) == len(cohort) == expected_n
        assert "138477" not in by_id
        assert sum(int(r[target]) for r in cohort) == expected_events
        assignments = [r for r in manifest if r["endpoint"] == endpoint]
        assert len(assignments) == len(cohort)
        assert len({r["RecordID"] for r in assignments}) == len(cohort)
        assert {r["RecordID"] for r in assignments} == set(by_id)
        train = [r for r in assignments if r["partition"] == "train"]
        test = [r for r in assignments if r["partition"] == "test"]
        assert len(train) + len(test) == len(cohort)
        assert {r["validation_fold"] for r in train} == {f"{f}.0" for f in range(1, 6)}
        assert all(r["validation_fold"] == "" for r in test)
        saved = [r for r in predictions if r["endpoint"] == endpoint]
        assert len(saved) == len(test)
        assert len({r["RecordID"] for r in saved}) == len(saved)
        assert {r["RecordID"] for r in saved} == {r["RecordID"] for r in test}
        assert all(r["observed"] == by_id[r["RecordID"]][target] for r in saved)
        for row in [r for r in metrics if r["endpoint"] == endpoint]:
            assert int(row["test_n"]) == len(test)
            assert int(row["test_events"]) == sum(int(r["observed"]) for r in saved)
            brier = sum((float(r[row["model"]]) - int(r["observed"]))**2 for r in saved) / len(saved)
            assert math.isclose(brier, float(row["test_Brier"]), abs_tol=1e-12)
            # Mann-Whitney form of AUROC with average ranks for tied probabilities.
            ordered = sorted((float(r[row["model"]]), int(r["observed"])) for r in saved)
            rank_sum, start = 0.0, 0
            while start < len(ordered):
                end = start + 1
                while end < len(ordered) and ordered[end][0] == ordered[start][0]:
                    end += 1
                rank_sum += ((start + 1 + end) / 2) * sum(y for _, y in ordered[start:end])
                start = end
            positive = sum(y for _, y in ordered)
            auc = (rank_sum - positive * (positive + 1) / 2) / (positive * (len(ordered) - positive))
            assert math.isclose(auc, float(row["test_AUROC"]), abs_tol=1e-12)
            if row["model"] != "Training prevalence reference":
                interval = next(r for r in intervals if r["endpoint"] == endpoint and r["model"] == row["model"])
                for original, saved_name in [("test_AUROC", "AUROC"), ("test_Brier", "Brier")]:
                    assert math.isclose(float(row[original]), float(interval[saved_name]), abs_tol=1e-12)
        for name, partition in [("train", train), ("test", test)]:
            summaries.append({"Endpoint": endpoint, "Partition": name, "Stays": len(partition),
                              "Events": sum(int(by_id[r["RecordID"]][target]) for r in partition)})
    return summaries


def main() -> None:
    nb1 = notebook("01_data_exploration")
    nb2 = notebook("02_data_preparation")
    nb3 = notebook("03_modeling_and_evaluation")
    for path in ["README.md", "707-proposal.md", "src/download_data.py", "pixi.toml", "pixi.lock",
                 "output/review_sources/official_project_requirements.html"]:
        read_text(path)
    # Read the locally available outcomes for provenance; saved notebook outputs supply EDA.
    read_bytes("data/raw/Outcomes-a.txt")
    cohorts = {e: load_csv(f"data/processed/{e}_analysis.csv") for e in ["primary", "sensitivity"]}
    metrics = load_csv("reports/modeling/test_metrics.csv")
    intervals = load_csv("reports/modeling/bootstrap_test_metrics.csv")
    predictions = load_csv("reports/modeling/test_predictions.csv")
    manifest = load_csv("reports/modeling/split_manifest.csv")
    split_summary = verify_saved_inputs(cohorts, predictions, manifest, metrics, intervals)
    sections = []

    sections.append(section("status", "Review status", """
<div class="notice"><strong>Results inventory for review — not the final written report.</strong>
Saved tables and images are embedded without changing their computed values. No notebooks were executed and no models,
bootstrap intervals, calibration fits, or feature importances were refitted. Metric arithmetic and cohort/split membership
were checked against saved predictions. Displayed summaries use four decimal places; expandable CSV tables retain original precision.</div>
<ul><li><strong>Available:</strong> EDA, cleaned cohorts, training-fold preprocessing, all three model comparisons, held-out
AUROC/Brier scores and bootstrap intervals, ROC/calibration curves, calibration diagnostics, and predictor importance for both outcomes.</li>
<li><strong>Missing topic-specific comparison:</strong> prolonged-LOS versus mortality-only predictor rankings. The saved comparison uses the composite endpoint.</li>
<li><strong>Documentation issues:</strong> historical cohort counts and troponin-name error must be reconciled when preparing the written report.</li></ul>
"""))

    cohort_summary = load_csv("reports/modeling/cohort_summary.csv")
    sections.append(section("dataset", "Dataset, cohorts, and outcomes", """
<p>PhysioNet/Computing in Cardiology Challenge 2012, version 1.0.0, <strong>Set A only</strong>:
4,000 ICU-stay files and 4,000 unique outcome records, with no duplicate or unmatched identifiers in the saved checks.
The source describes adult ICU stays lasting at least 48 hours; local records include ages 15–17, retained and flagged in preparation.
These are stays, not confirmed unique people.</p>
<p><strong>Flow:</strong> 4,000 → exclude 60 missing LOS → 3,940 → exclude RecordID 138477 (recorded LOS 1 day,
inconsistent with the 48-hour prediction point; no corrected value) → <strong>3,939 eligible stays</strong>.
Restricting to hospital survivors yields <strong>3,385 primary stays</strong>. Proposal and Notebook 01 counts
(3,940 / 3,386) precede the timing exclusion; the excluded survivor was a non-event, so event counts are unchanged.</p>
<p><strong>Primary:</strong> hospital LOS strictly &gt;14 days among eventual hospital survivors.
<strong>Sensitivity:</strong> in-hospital death <em>or</em> hospital LOS &gt;14 days among all eligible stays.
Exactly 14 days is non-prolonged; death still makes the composite positive.</p>
<p>Prediction occurs at 48 hours after ICU admission. Recorded LOS extends from ICU admission to the end of hospitalization,
including time after ICU discharge. It is not total time since hospital admission, ICU duration, or remaining LOS after prediction.</p>
""" + table(cohort_summary, "Original modeled-cohort summary (reports/modeling/cohort_summary.csv)", None) + """
<p>The eligible population includes 554 hospital deaths (the excluded one-day stay was a survivor).
The composite's 1,579 events comprise 1,025 survivor prolonged stays plus 554 deaths. It combines distinct clinical outcomes.
The primary population is selected using future survival, which is unknown at the prediction point.</p>
<p class="source">Sources: proposal; Notebooks 01–03; README; cohort_summary.csv; processed datasets.</p>
"""))

    eda = """
<p>Existing EDA covers identifier/outcome quality, LOS distribution, outcome balance, LOS by death status, raw-value quality,
and predictor missingness. The following original EDA outputs use <strong>pre-timing-review populations</strong>
(3,940 eligible / 3,386 survivors). They are preserved historical outputs.</p>
"""
    for cell, output, title in [(7, 0, "Identifier quality"), (7, 1, "Outcome-table missingness"),
                                (9, 0, "LOS summary before timing review"), (9, 1, "Deaths among all 4,000 source records")]:
        eda += saved_table(nb1, cell, output, f"Notebook 01, cell {cell}, output {output}: {title}")
    captions = ["LOS distribution: 3,940 valid-LOS records before timing exclusion",
                "Primary event balance: 3,386 survivors before timing exclusion",
                "LOS by death status: 3,940 eligible stays before timing exclusion"]
    images = [o["data"]["image/png"] for o in nb1["cells"][15]["outputs"] if "image/png" in o.get("data", {})]
    assert len(images) == 3
    for image, title in zip(images, captions):
        eda += figure(base64.b64decode(mime_text(image)), title + ". Original embedded figure from Notebook 01, cell 15.", title)
    eda += """<h3>Corrected engineered-predictor missingness</h3>
<div class="notice"><strong>Documented correction:</strong> Notebook 01 searched for TropI/TropT, but source files use
TroponinI/TroponinT. Its 100%-missing troponin claim and corresponding historical missingness plot are incorrect.
Notebook 02 corrected the names; both troponins enter modeling. Use the table below for the final cohorts.</div>
<p>Missingness is per stay and engineered predictor, before imputation. Admission weight requires a valid 00:00 record;
later weight is not substituted. The 80% marker is descriptive and does not select features.</p>"""
    eda += saved_table(nb2, 9, 0, "Notebook 02, cell 9: final-cohort missingness; original rounded table")
    # Verify the saved corrected missing counts using the prepared cohorts, without changing outputs.
    for name, expected in [("TroponinI", 3239), ("TroponinT", 2705), ("Cholesterol", 3126)]:
        assert sum(r[name] == "" for r in cohorts["primary"]) == expected
    eda += """<p>No saved comprehensive cohort-characteristics table or predictor-distribution/relationship panels were found.
These could broaden the EDA; the linked course page does not prescribe a specific Table 1 or panel set.</p>"""
    sections.append(section("eda", "Exploration and missingness", eda))

    sections.append(section("workflow", "Processing, missing-data handling, and leakage review", """
<p>The downloader retrieves the original Set A archive/outcomes. Notebook 01 inspects them; Notebook 02 cleans values,
applies the documented timing exclusion, and creates one row per stay with 41 predictors. It does not impute or split data.
Notebook 03 splits data, fits preprocessing and models within training folds, refits selected settings on training data,
and evaluates saved held-out probabilities.</p>
<p><strong>Fixed feature rules:</strong> admission Age, Gender, ICUType, Height, and Weight use 00:00 records.
Other numeric first-48-hour measurements use medians; urine uses the sum of recorded amounts with an all-missing series
remaining missing; ventilation uses any valid recorded use, with absent records remaining missing.
The window is inclusive 00:00–48:00. Irregular observations are not time weighted or interpolated.</p>
<p>Negative/source −1, nonnumeric, and infinite values become missing. Category/bounded-scale rules cover Gender,
ICUType, MechVent, GCS, FiO2, pH, SaO2, and HCT; zero height/weight is invalid. Other unusual positive readings are retained.
Saved time checks found zero malformed/out-of-window rows. Preparation retained 3,744 repeated stay/parameter/timestamp rows;
zero exact duplicate predictor rows were found. Recorded urine sum is not a verified complete 48-hour volume.</p>
<p><strong>Learned preprocessing:</strong> each pipeline drops predictors entirely missing in its fitting sample,
median-imputes numeric predictors, fills categorical missing values with an unknown category, and one-hot encodes
Gender/ICUType/MechVent with a reference level. Numeric predictors are standardized for logistic models;
forest numeric predictors are unscaled. All learned steps fit inside cross-validation and then on training data only.</p>
<p><strong>Leakage safeguards found in code:</strong> outcome/identifier blacklist and predictor whitelist;
no outcome fields (including SAPS-I/SOFA), RecordID, or measurements after 48 hours enter predictors;
disjoint stay-level train/test partitions; shared training folds; fold-local imputation/scaling/encoding;
training-only grid search and prevalence reference. Test permutation importance is descriptive and not used to retune.</p>
<p><strong>Limits:</strong> future-survival cohort selection remains a design restriction, distinct from preprocessing leakage.
No person identifier is supplied, so repeated admissions across partitions cannot be ruled out.
Absence of a late measurement does not establish discharge/death timing for other stays.</p>
""" + saved_table(nb2, 5, 0, "Notebook 02, cell 5: saved raw-value/cleaning audit (all source measurements)") +
    saved_table(nb2, 5, 1, "Notebook 02, cell 5: saved clinical plausibility flags; flagged values retained")))

    validation = """
<p>Each endpoint has a separate outcome-stratified 80%/20% stay-level split with seed 707.
Within training data, shuffled five-fold stratified CV (seed 707) uses the same folds across models.
Settings maximize mean validation AUROC; selected pipelines are refitted on all training stays.
The saved manifest records every assignment. The table below is an exact count/join of that manifest and saved outcomes.</p>
""" + table(split_summary, "Verified train/test counts from split_manifest.csv and processed cohorts", None)
    fold_rows = []
    for e in cohorts:
        by_id = {r["RecordID"]: r for r in cohorts[e]}
        target = "prolonged_stay" if e == "primary" else "composite_outcome"
        for f in range(1, 6):
            group = [r for r in manifest if r["endpoint"] == e and r["validation_fold"] == f"{f}.0"]
            fold_rows.append({"Endpoint": e, "Validation fold": f, "Validation stays": len(group),
                              "Validation events": sum(int(by_id[r["RecordID"]][target]) for r in group)})
    validation += '<details><summary>Audit of training validation-fold counts</summary>' + table(fold_rows, "Counts from saved assignments; no new split", None) + '</details>'
    validation += """<h3>Models and selected settings</h3>
<p>Baseline: unpenalized logistic regression with Age, recorded sex (Gender), and ICUType; no tuning.
Ridge: L2 logistic regression with all 41 candidate predictors; C ∈ {0.01, 0.1, 1, 10, 100}.
Forest: all 41 candidate predictors, 200 trees; maximum depth ∈ {5, 10, unlimited} and minimum leaf size ∈ {5, 15}.
No class weights, oversampling, or test-driven tuning are documented. No predictors were entirely missing in the final training refits.</p>"""
    cv = load_csv("reports/modeling/cross_validation_results.csv")
    winners = [{"Endpoint": r["endpoint"], "Model": r["model"], "Selected parameters": r["params"],
                "Mean CV AUROC": float(r["mean_test_score"]), "CV SD": float(r["std_test_score"])}
               for r in cv if r["rank_test_score"] == "1"]
    validation += table(winners, "Original selected CV results; SD across folds is not a confidence interval")
    validation += csv_details("cross_validation_results", "All tuning candidates")
    sections.append(section("validation", "Validation design and model comparison", validation))

    performance = """<p>The following values come directly from the saved paired-bootstrap tables.
Higher AUROC and lower Brier score are favorable. Confidence intervals use 2,000 outcome-stratified percentile bootstrap
resamples, seed 707 restarted for each endpoint, with class counts fixed and shared resample indices across models.
Intervals condition on the fitted models and split; they omit model-development and external-validation uncertainty.
Comparisons are descriptive, without multiplicity adjustment.</p>"""
    performance_rows = []
    for r in intervals:
        performance_rows.append({"Endpoint": r["endpoint"], "Model": r["model"], "Test n": r["test_n"], "Events": r["test_events"],
                                 **{name + " (95% CI)": f'{float(r[name]):.4f} ({float(r[name+"_ci_lower"]):.4f}, {float(r[name+"_ci_upper"]):.4f})'
                                    for name in ["AUROC", "Brier"]}})
    performance += table(performance_rows, "Original held-out AUROC and Brier scores with 95% CIs")
    reference = [{"Endpoint": r["endpoint"], "Model": r["model"], "AUROC": float(r["test_AUROC"]),
                  "Brier": float(r["test_Brier"]), "95% CI": "Not computed for reference"}
                 for r in metrics if r["model"] == "Training prevalence reference"]
    performance += table(reference, "Original constant training-prevalence reference")
    differences = load_csv("reports/modeling/bootstrap_model_differences.csv")
    paired = [{"Endpoint": r["endpoint"], "A": r["model_A"], "B": r["model_B"],
               **{m + " (95% CI)": f'{float(r[m]):.4f} ({float(r[m+"_ci_lower"]):.4f}, {float(r[m+"_ci_upper"]):.4f})'
                  for m in ["AUROC_difference", "Brier_improvement"]}} for r in differences]
    performance += table(paired, "Original paired model differences: AUROC(A) − AUROC(B); Brier(B) − Brier(A)")
    performance += """<p>Positive differences favor A. The paired intervals use within-resample differences, not subtraction of marginal
CI limits. As already documented in Notebook 03, forest versus ridge has a primary AUROC interval above zero,
while the primary Brier and both sensitivity difference intervals include zero. These conditional comparisons do not establish general superiority.</p>"""
    performance += csv_details("bootstrap_test_metrics", "Full-precision bootstrap metrics")
    performance += csv_details("bootstrap_model_differences", "Full-precision paired differences")
    sections.append(section("performance", "Held-out performance and uncertainty", performance))

    calibration = """<p>Original three-panel figures contain ROC curves, calibration curves, and predicted-probability distributions.
Calibration uses up to ten equal-frequency bins; repeated probabilities can reduce the bin count.</p>"""
    for endpoint in cohorts:
        calibration += file_figure(f"figures/modeling/{endpoint}_evaluation.png", f"{endpoint.capitalize()} held-out ROC, calibration, and prediction distributions")
    rows = [{"Endpoint": r["endpoint"], "Model": r["model"], "Joint intercept": float(r["calibration_intercept"]),
             "Calibration slope": float(r["calibration_slope"]), "Calibration-in-the-large": float(r["calibration_in_large"])}
            for r in metrics if r["model"] != "Training prevalence reference"]
    calibration += table(rows, "Original saved calibration estimates; no confidence intervals were computed")
    calibration += """<p>The joint diagnostic fits logit(P(Y=1)) = intercept + slope × logit(predicted probability);
ideal intercept/slope are 0/1. Calibration-in-the-large separately fixes the slope at 1.
Probabilities are clipped to [10⁻⁶, 1−10⁻⁶] only to compute finite diagnostic logits.
These test-set fits diagnose calibration; they do not change saved predictions or serve as deployed recalibration.</p>
<p>Notebook 03 documents forest slopes above 1 (1.7561 primary; 1.3038 sensitivity), consistent with probabilities compressed
on the log-odds scale. Ridge slopes are 0.8666 and 0.9166. Slope proximity alone does not establish complete calibration.
Calibration uncertainty bands/intercept-slope CIs are absent; the linked course page requires calibration but does not specifically mandate those intervals.</p>"""
    calibration += csv_details("test_metrics", "Full-precision discrimination and calibration metrics")
    sections.append(section("calibration", "ROC curves and calibration", calibration))

    importance = """<p>Each original figure pairs the largest ridge coefficients with random-forest permutation importance.
Forest importance is the held-out AUROC decrease after permuting each original predictor before encoding:
ten repetitions, seed 707. Error bars are permutation SDs, <strong>not sampling confidence intervals</strong>.
Importance was not used for test-driven feature selection or retuning.</p>"""
    for endpoint in cohorts:
        importance += file_figure(f"figures/modeling/{endpoint}_importance.png", f"{endpoint.capitalize()} ridge coefficients and forest permutation importance")
    importance += """<p>Numeric logistic coefficients describe one training SD after imputation; categorical contrasts use their reference levels.
Their magnitudes are not all on comparable scales. Correlation and informative missingness affect predictive rankings;
importance does not establish causality.</p>
<h3>Available endpoint ranking comparison</h3>
<div class="notice"><strong>Scope gap:</strong> forest_endpoint_comparison.csv compares survivor-only prolonged LOS with
death-or-prolonged-LOS. No mortality-only fitted model, importance table, or LOS-versus-mortality ranking comparison was found.
The composite includes LOS events and changes both outcome and population; it cannot be labeled a mortality comparison.</div>"""
    comparison = load_csv("reports/modeling/forest_endpoint_comparison.csv")
    top = sorted(comparison, key=lambda r: float(r["primary_rank"]))[:15]
    importance += table([{k: (v if k == "feature" else float(v)) for k, v in r.items()} for r in top],
                        "Original endpoint comparison: top 15 by primary rank; all 41 available below")
    importance += csv_details("forest_endpoint_comparison", "Complete existing endpoint comparison")
    importance += csv_details("forest_permutation_importance", "Complete permutation importance")
    importance += csv_details("logistic_coefficients", "Complete logistic coefficients")
    sections.append(section("importance", "Predictor importance and mortality-comparison gap", importance))

    sections.append(section("limitations", "Documented limitations and unresolved issues", """
<p>These points summarize existing proposal/notebook/README documentation. Additional audit observations are explicitly labeled.</p>
<ul><li><strong>Competing death:</strong> early death can shorten LOS. Excluding deaths changes the estimand to eventual survivors;
the sensitivity composite incorporates deaths but combines clinically different events. Neither analysis is a time-to-event
competing-risks model. The linked topic permits exclusion/composite definitions; a competing-risks fit is not specifically required.</li>
<li><strong>Selection and use at 48 hours:</strong> eventual survival is unavailable at prediction time. The survivor model is not validated
for unselected ICU admissions. Populations and endpoints differ between analyses, so cross-endpoint AUROCs do not measure gains on one task.</li>
<li><strong>Source quality:</strong> the one-day LOS inconsistency is excluded without invented replacement. Ages 15–17, heights from
1.8 to 431.8 cm, and other unusual values remain flagged and retained. No validated clinical correction or additional outlier sensitivity analysis is saved.</li>
<li><strong>Missingness/measurement process:</strong> sparse, irregular recordings may reflect care. Median imputation does not resolve
informative missingness. High missingness remains for troponin I, cholesterol, troponin T, and respiratory rate; no missing-data-strategy comparison was performed.</li>
<li><strong>Repeat admissions:</strong> unique stay identifiers do not guarantee different people across folds or train/test partitions.</li>
<li><strong>Internal validation:</strong> Set A and one split only; no external or temporal validation. Calibration diagnostics and
rankings have limited precision; bootstrap intervals condition on fitted models and fixed class counts.</li>
<li><strong>Clinical interpretation:</strong> associations are not causal. Correlated measurements can share or mask permutation importance.
Recorded urine sums and observation-weighted medians do not correct irregular measurement coverage.</li>
<li><strong>Encoding warnings:</strong> Notebook 03 documents rare validation categories absent from fitting folds, handled as all-zero
contrasts. Saved documentation reports no failed fits/convergence errors. This review does not rerun fits to verify convergence.</li>
<li><strong>Audit observation:</strong> observed MechVent values are only 1 in the saved raw audit; absent records remain missing.
Its encoded association can therefore reflect documentation/measurement presence as well as ventilation.</li>
<li><strong>Audit observation:</strong> the saved baseline coefficient for Gender_unknown is −19.0653 in the primary model.
This extreme rare-category estimate warrants caution about coefficient stability; separation has not been formally diagnosed.</li>
<li><strong>Historical documentation:</strong> proposal/Notebook 01 counts and the troponin absence claim are superseded by Notebook 02;
Notebook 02's closing “future work” sentence is superseded by executed Notebook 03. Existing documents remain unchanged.</li></ul>
"""))

    checklist = [
        {"Item": "Exploratory analysis", "Status": "Completed; limited breadth", "Evidence / remaining work": "Notebooks 01–02: outcome distributions, missingness, quality checks. Broad predictor-distribution and cohort-characteristics summaries are absent."},
        {"Item": "Missing-data handling", "Status": "Completed", "Evidence / remaining work": "Fold-local numeric medians, categorical unknown values, empty-column handling. Informative missingness remains a documented limitation."},
        {"Item": "Validation avoiding leakage", "Status": "Implemented with unresolved independence limit", "Evidence / remaining work": "48-hour predictor whitelist, stay-level split, fold-local learned preprocessing and training-only search. Repeated people cannot be identified."},
        {"Item": "Regularized and tree-based models; baseline", "Status": "Completed", "Evidence / remaining work": "Ridge logistic and random forest compared with demographic logistic baseline; saved CV and test tables."},
        {"Item": "Discrimination and calibration", "Status": "Completed", "Evidence / remaining work": "Both outcomes: AUROC/Brier, ROC/calibration plots, intercept/slope and calibration-in-the-large. Calibration CIs absent (not explicitly mandated on linked page)."},
        {"Item": "Death-aware LOS definition; effect of choice", "Status": "Completed analysis; written explanation still needed", "Evidence / remaining work": "Survivor-only LOS and all-eligible death-or-LOS models; saved performance and ranking changes. Acknowledge selection and population changes."},
        {"Item": "LOS versus death variable-importance rankings", "Status": "Missing", "Evidence / remaining work": "Current ranking comparison is LOS versus composite. No mortality-only importance artifact found; no new model created in this review."},
        {"Item": "Clear limitations", "Status": "Documented; final report pending", "Evidence / remaining work": "Proposal, preparation and modeling discuss selection, data quality, missingness, dependence and transportability."},
        {"Item": "Public data, reproducible access, attribution", "Status": "Present in repository; final-report inclusion pending", "Evidence / remaining work": "Downloader, source/license/citations in README and proposal. Include attribution in the eventual report."},
        {"Item": "Proposal/repository/contribution submissions", "Status": "Partly observable locally", "Evidence / remaining work": "707-proposal.md is present. Canvas submission, collaborator permissions and individual contribution submission were not verified."},
        {"Item": "Written-report format and separate rubric", "Status": "Not established by linked page", "Evidence / remaining work": "The supplied ideas page establishes core workflow/topic expectations, not a full report-format rubric. Check any separate course submission instructions."},
    ]
    sections.append(section("requirements", "Completeness against the official course page", f"""
<p>Checked against <a href="{COURSE_URL}">BIOSTAT 707 Final Project Ideas</a>, retrieved November 23, 2026;
the page shows publication November 20, 2026, 19:02. A local main-content snapshot is retained at
<code>output/review_sources/official_project_requirements.html</code>. This checklist separates observed artifacts from missing analysis
and submission details that cannot be established from local files.</p>
""" + table(checklist, "Course workflow/topic checklist and repository evidence", None) + """
<p>Optional extensions such as external validation, alternative imputation strategies, calibration intervals, and formal competing-risks models
are not presented as explicit requirements of this linked page. The final written report and personal interpretations/reflections are intentionally pending user review.</p>
"""))

    # Source citations are retained as repository attribution, not freshly validated bibliographic claims.
    reproducibility = """
<p><strong>Generate this review:</strong> <code>pixi run --locked results-review</code> from the repository root.
The task runs <code>python src/build_results_review.py</code>, uses only Python's standard library, and writes this HTML only.
It does not install packages, download data, execute notebook cells, or regenerate analysis outputs.
All required saved artifacts and the requirements snapshot must already exist; missing inputs cause an error.</p>
<p>Existing Windows interpreter fallback: <code>.\\.pixi\\envs\\default\\python.exe src/build_results_review.py</code>.
The manifest covers win-64, linux-64, and osx-arm64 with Python 3.12. README records successful prior Windows installation/bootstrap execution;
Linux/macOS were resolved only. No new full-model execution was performed here.</p>
<p>All report tables, plot bytes, CSS, and aggregate CSV downloads are embedded. No network is needed to read the report.
External citations are optional links. Individual saved predictions and split IDs are used for verification, not embedded as patient-level tables.</p>
<h3>Repository data attribution</h3>
<p>Data source: <a href="https://physionet.org/content/challenge-2012/1.0.0/">PhysioNet Challenge 2012 v1.0.0</a>, Set A;
Open Data Commons Attribution License v1.0 (ODC-BY), as documented in the proposal/README.
Requested citations recorded in README: Silva I, Moody G, Scott DJ, Celi LA, Mark RG (2012),
<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC3965265/">Predicting in-hospital mortality of patients in ICU</a>,
Computing in Cardiology 39:245–248; and Pollard T et al. (2026),
<a href="https://doi.org/10.1038/s44360-026-00096-z">PhysioNet as a global platform for biomedical research</a>,
Nature Health 1:792–795. These references reproduce existing repository attribution.</p>
<h3>Verification performed by this generator</h3>
<p>Cohort counts/events, identifier uniqueness, timing exclusion, complete train/test partition membership,
test labels, fold labels, probability finiteness/range, saved test AUROC/Brier arithmetic, bootstrap point-estimate agreement,
and selected corrected missingness counts are checked without fitting. Source hashes are checked again before writing.</p>
<h3>Files used</h3><p>The inventory below records SHA-256 digests for every content source read by this generator.
Notebook cells are numbered from zero. Exported modeling figures are used directly; exploration images/tables come from saved notebook outputs.
Presentation materials were inspected for context and supply no statistical results to this report.</p>
"""
    # Explicit validation before writing: reject nonfinite or out-of-range saved probabilities.
    for r in predictions:
        for name in ["Baseline logistic", "Ridge logistic", "Random forest", "Training prevalence reference"]:
            p = float(r[name])
            assert math.isfinite(p) and 0 <= p <= 1
    read_bytes("src/build_results_review.py")
    provenance = [{"File": path, "SHA-256": digest} for path, digest in sorted(SOURCES.items())]
    reproducibility += '<details><summary>Source inventory and content hashes</summary>' + table(provenance, "Inputs used for this build", None) + '</details>'
    sections.append(section("reproduce", "Reproduction, attribution, and source inventory", reproducibility))

    titles = [("status", "Status"), ("dataset", "Cohorts"), ("eda", "EDA"), ("workflow", "Workflow"),
              ("validation", "Validation"), ("performance", "Metrics & CIs"), ("calibration", "ROC & calibration"),
              ("importance", "Importance"), ("limitations", "Limitations"), ("requirements", "Requirements"), ("reproduce", "Sources")]
    navigation = "".join(f'<a href="#{i}">{esc(t)}</a>' for i, t in titles)
    document = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>BIOSTAT 707 — Final results review</title>
<style>
:root{color-scheme:light;--ink:#172b3a;--blue:#175b80;--line:#d7e1e8}
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:var(--ink);font:16px/1.6 system-ui,Segoe UI,sans-serif}
header{background:#17394c;color:white;padding:42px max(24px,calc((100% - 1200px)/2))}
h1{font-size:clamp(1.7rem,4vw,2.5rem);line-height:1.2;max-width:1000px;margin:8px 0 18px}.eyebrow{letter-spacing:.12em;font-size:.8rem;text-transform:uppercase}
header p{max-width:1000px;color:#e0edf5}nav{display:flex;flex-wrap:wrap;gap:8px 20px;background:white;border-bottom:1px solid var(--line);padding:16px 24px}
nav a{font-size:.9rem}main{max-width:1250px;margin:24px auto;padding:0 20px}section{background:white;padding:24px 30px;margin:0 0 24px;border:1px solid var(--line);border-radius:10px;scroll-margin-top:16px}
h2{font-size:1.5rem;line-height:1.3;color:#184c69;margin:0 0 18px}h3{font-size:1.1rem;margin-top:26px}a{color:var(--blue);overflow-wrap:anywhere}
.notice{background:#fff8e8;border-left:4px solid #b97a18;padding:16px 20px;margin:18px 0}.source,.muted,figcaption{color:#536675;font-size:.88rem}
.table-wrap{overflow-x:auto;margin:16px 0 24px}table{border-collapse:collapse;width:100%;font-size:.88rem;text-align:left}caption{text-align:left;font-weight:650;margin-bottom:10px;color:#31566b}
th,td{padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}thead{background:#eaf1f5}tbody tr:nth-child(even){background:#f6f9fb}
table.dataframe{min-width:550px}table.dataframe th{text-align:left}figure{margin:24px 0}img{display:block;width:100%;height:auto;border:1px solid #e5ebef}figcaption{margin-top:10px}
details{margin:18px 0;border:1px solid var(--line);border-radius:6px;padding:12px 16px}summary{cursor:pointer;font-weight:600}code{background:#edf2f5;border-radius:3px;padding:2px 5px;overflow-wrap:anywhere}li{margin:10px 0}
footer{max-width:1200px;margin:20px auto 45px;padding:0 24px;font-size:.9rem;color:#536675}
@media(max-width:650px){section{padding:20px 16px}main{padding:0 10px}th,td{padding:8px}}
@media print{body{background:white;font-size:10pt}nav{display:none}section{border:0;padding:12px 0;break-inside:auto}header{background:white;color:#172b3a;padding:10px}header p{color:#172b3a}figure{break-inside:avoid}.table-wrap{overflow:visible}details{display:block}details>summary{display:none}details>*{display:block}a{color:inherit;text-decoration:none}}
</style></head><body><header><div class="eyebrow">BIOSTAT 707 · Saved analysis review</div>
<h1>Predicting Prolonged Hospital Length of Stay Using ICU Patient Data</h1>
<p>Ruiyang Hu · Results and completeness audit · Official requirements checked November 23, 2026</p>
</header><nav aria-label="Report sections">""" + navigation + "</nav><main>" + "".join(sections) + "</main><footer>Self-contained review of existing artifacts. Final report writing and personal reflections remain for the author.</footer></body></html>"
    for path, digest in SOURCES.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, f"Input changed during build: {path}"
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(document, encoding="utf-8")
    print(f"Wrote {DESTINATION.relative_to(ROOT)} ({DESTINATION.stat().st_size:,} bytes)")
    print(f"Verified {len(SOURCES)} source files; saved analysis outputs were read only.")


if __name__ == "__main__":
    main()
