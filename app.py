import os
import json
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, Response
from analysis_engine import (load_data, normalize_columns, validate_csv,
                             REQUIRED_COLUMNS,
                             clean_data, explore_data,
                             analyze_performance, visualize_data,
                             visualize_data_plotly,
                             generate_insights, get_summary,
                             cluster_students, visualize_clusters,
                             train_predictor, predict_marks, predict_grade,
                             predict_performance_category,
                             generate_correlation_heatmap,
                             generate_feature_importance,
                             get_data_quality_report,
                             generate_key_insights,
                             get_available_features,
                             get_cluster_interpretation,
                             get_chart_columns)
app = Flask(__name__)
app.secret_key = "student-performance-secret-key"
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
DEFAULT_CSV = "student_data.csv"
DATA_CACHE = {}

def run_analysis(csv_path):
    df = load_data(csv_path)
    df, norm_report = normalize_columns(df)
    if not norm_report["all_found"]:
        missing = ", ".join(norm_report["missing"])
        raise ValueError(
            f"Required columns missing after auto-mapping.\n"
            f"Expected one of: {', '.join(REQUIRED_COLUMNS)}\n"
            f"Missing: {missing}\n"
            f"Found in file: {', '.join(norm_report['unknown']) if norm_report['unknown'] else 'none'}"
        )
    df, cleaning_report = clean_data(df)
    cleaning_report["column_mapping"] = norm_report.get("mapped", {})
    exploration = explore_data(df)
    analysis = analyze_performance(df)
    charts = visualize_data(df)
    features = get_available_features(df)
    has_assignment = "Assignment_Score" in features
    has_internal = "Internal_Marks" in features
    clusters = cluster_students(df)
    cluster_chart = visualize_clusters(df)
    charts.append(cluster_chart)
    heatmap_chart = generate_correlation_heatmap(df)
    charts.append(heatmap_chart) if heatmap_chart not in charts else None
    charts_plotly = visualize_data_plotly(df)
    DATA_CACHE["charts_plotly"] = charts_plotly
    predictor_model, predictor_features, predictor_metrics = train_predictor(df)
    DATA_CACHE["predictor_model"] = predictor_model
    DATA_CACHE["predictor_features"] = predictor_features
    DATA_CACHE["predictor_metrics"] = predictor_metrics
    insights = generate_insights(
        df, analysis["corr_attendance"], analysis["corr_study"], analysis["corr_assignment"],
        assign_available=analysis.get("assign_available", False)
    )
    summary = get_summary(df, has_assignment=has_assignment, has_internal=has_internal)
    dataset = df.to_dict(orient="records")
    feature_importance = generate_feature_importance(df)
    data_quality = get_data_quality_report(df, cleaning_report)
    key_insights = generate_key_insights(df, analysis, predictor_metrics, clusters)
    cluster_interpretations = get_cluster_interpretation(clusters)
    chart_columns = get_chart_columns(df)
    DATA_CACHE["cleaning"] = cleaning_report
    DATA_CACHE["exploration"] = exploration
    DATA_CACHE["analysis"] = analysis
    DATA_CACHE["charts"] = charts
    DATA_CACHE["insights"] = insights
    DATA_CACHE["summary"] = summary
    DATA_CACHE["dataset"] = dataset
    DATA_CACHE["clusters"] = clusters
    DATA_CACHE["feature_importance"] = feature_importance
    DATA_CACHE["data_quality"] = data_quality
    DATA_CACHE["has_assignment"] = has_assignment
    DATA_CACHE["has_internal"] = has_internal
    DATA_CACHE["key_insights"] = key_insights
    DATA_CACHE["cluster_interpretations"] = cluster_interpretations
    DATA_CACHE["chart_columns"] = chart_columns

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if not file:
        flash("No file selected. Please choose a CSV file.", "warning")
        return redirect(url_for("index"))
    if not file.filename.endswith(".csv"):
        flash(f"Invalid file type: '{file.filename}'. Please upload a .csv file.", "warning")
        return redirect(url_for("index"))
    path = os.path.join(app.config["UPLOAD_FOLDER"], "uploaded.csv")
    file.save(path)
    try:
        import pandas as pd
        try:
            df = pd.read_csv(path)
        except Exception as e:
            flash(f"Cannot read CSV file. Is it a valid CSV? ({str(e)})", "danger")
            return redirect(url_for("index"))
        col_report = validate_csv(df)
        if not col_report["all_found"]:
            msg = (
                f"Column mismatch! Expected columns like: "
                f"{', '.join(REQUIRED_COLUMNS)}. "
                f"Your file has: {', '.join(df.columns)}. "
                f"Missing: {', '.join(col_report['missing'])}."
            )
            if col_report["unknown"]:
                msg += f" Unrecognized columns: {', '.join(col_report['unknown'])}."
            msg += " Try renaming your columns to match the expected names."
            flash(msg, "danger")
            return redirect(url_for("index"))
        run_analysis(path)
        flash("Dataset uploaded and analyzed successfully!", "success")
        return redirect(url_for("dashboard"))
    except Exception as e:
        flash(f"Error processing file: {str(e)}", "danger")
        return redirect(url_for("index"))

@app.route("/dashboard")
def dashboard():
    if not DATA_CACHE:
        run_analysis(DEFAULT_CSV)
    return render_template(
        "dashboard.html",
        cleaning=DATA_CACHE["cleaning"],
        exploration=DATA_CACHE["exploration"],
        analysis=DATA_CACHE["analysis"],
        charts=DATA_CACHE["charts"],
        charts_plotly=DATA_CACHE.get("charts_plotly", []),
        insights=DATA_CACHE["insights"],
        summary=DATA_CACHE["summary"],
        dataset=DATA_CACHE["dataset"],
        clusters=DATA_CACHE["clusters"],
        data_quality=DATA_CACHE.get("data_quality", {}),
        feature_importance=DATA_CACHE.get("feature_importance", []),
        predictor_metrics=DATA_CACHE.get("predictor_metrics", {}),
        has_assignment=DATA_CACHE.get("has_assignment", False),
        has_internal=DATA_CACHE.get("has_internal", False),
        key_insights=DATA_CACHE.get("key_insights", []),
        cluster_interpretations=DATA_CACHE.get("cluster_interpretations", []),
        chart_columns=DATA_CACHE.get("chart_columns", {"numeric": [], "categorical": []})
    )

@app.route("/features")
def features():
    return render_template("features.html")

@app.route("/simulator")
def simulator():
    if not DATA_CACHE:
        run_analysis(DEFAULT_CSV)
    return render_template(
        "simulator.html",
        predictor_metrics=DATA_CACHE.get("predictor_metrics", {})
    )

@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "predictor_model" not in DATA_CACHE:
        run_analysis(DEFAULT_CSV)
    data = request.get_json()
    pred = predict_marks(
        DATA_CACHE["predictor_model"],
        DATA_CACHE["predictor_features"],
        float(data.get("attendance", 75)),
        float(data.get("study", 5)),
        float(data.get("assignment", 0)),
        float(data.get("internal", 0)),
    )
    grade = predict_grade(pred)
    category, recommendation = predict_performance_category(pred)
    return jsonify({
        "predicted_marks": pred,
        "grade": grade,
        "category": category,
        "recommendation": recommendation
    })

@app.route("/download_csv")
def download_csv():
    if "dataset" not in DATA_CACHE:
        run_analysis(DEFAULT_CSV)
    df = pd.DataFrame(DATA_CACHE["dataset"])
    csv_data = df.to_csv(index=False)
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=student_data_analysis.csv"}
    )

@app.route("/download_summary")
def download_summary():
    if "summary" not in DATA_CACHE:
        run_analysis(DEFAULT_CSV)
    summary = DATA_CACHE["summary"]
    predictor_metrics = DATA_CACHE.get("predictor_metrics", {})
    clusters = DATA_CACHE.get("clusters", {})
    insights = DATA_CACHE.get("insights", {})
    from datetime import datetime
    import csv, io
    output = io.StringIO()
    writer = csv.writer(output)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    writer.writerow(["Student Performance Analysis - Summary Report"])
    writer.writerow(["Generated", now])
    writer.writerow([])
    writer.writerow(["=== DASHBOARD SUMMARY ==="])
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Total Students", summary.get("total", "")])
    writer.writerow(["Pass Count", summary.get("pass_count", "")])
    writer.writerow(["Pass Percentage", f'{summary.get("pass_pct", "")}%'])
    writer.writerow(["Fail Count", summary.get("fail_count", "")])
    writer.writerow(["Fail Percentage", f'{summary.get("fail_pct", "")}%'])
    writer.writerow(["Average Marks", summary.get("avg_marks", "")])
    writer.writerow(["Median Marks", summary.get("median_marks", "")])
    writer.writerow(["Std Deviation", summary.get("std_marks", "")])
    writer.writerow(["Highest Marks", summary.get("highest_marks", "")])
    writer.writerow(["Lowest Marks", summary.get("lowest_marks", "")])
    writer.writerow(["Average Attendance", f'{summary.get("avg_attendance", "")}%'])
    writer.writerow(["Average Study Hours", summary.get("avg_study", "")])
    if predictor_metrics:
        writer.writerow([])
        writer.writerow(["=== MODEL EVALUATION METRICS ==="])
        writer.writerow(["R-Squared", predictor_metrics.get("r2", "")])
        writer.writerow(["MAE", predictor_metrics.get("mae", "")])
        writer.writerow(["RMSE", predictor_metrics.get("rmse", "")])
    if clusters and clusters.get("summary"):
        writer.writerow([])
        writer.writerow(["=== CLUSTER ANALYSIS ==="])
        writer.writerow(["Cluster", "Count", "Avg Attendance", "Avg Marks"])
        for c in clusters["summary"]:
            writer.writerow([c.get("Cluster_Label", ""), c.get("count", 0),
                           c.get("avg_attendance", ""), c.get("avg_final", "")])
    if insights and insights.get("observations"):
        writer.writerow([])
        writer.writerow(["=== KEY INSIGHTS ==="])
        for obs in insights["observations"]:
            writer.writerow([obs])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=summary_report.csv"}
    )

if __name__ == "__main__":
    app.run(debug=True, port=3000)
