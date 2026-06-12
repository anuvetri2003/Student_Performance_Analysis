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
                             train_predictor, predict_marks, predict_grade)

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

    clusters = cluster_students(df)
    cluster_chart = visualize_clusters(df)
    charts.append(cluster_chart)

    charts_plotly = visualize_data_plotly(df)
    DATA_CACHE["charts_plotly"] = charts_plotly

    predictor_model, predictor_features, predictor_metrics = train_predictor(df)
    DATA_CACHE["predictor_model"] = predictor_model
    DATA_CACHE["predictor_features"] = predictor_features
    DATA_CACHE["predictor_metrics"] = predictor_metrics

    insights = generate_insights(
        df, analysis["corr_attendance"], analysis["corr_study"], analysis["corr_assignment"]
    )
    summary = get_summary(df)
    dataset = df.to_dict(orient="records")

    DATA_CACHE["cleaning"] = cleaning_report
    DATA_CACHE["exploration"] = exploration
    DATA_CACHE["analysis"] = analysis
    DATA_CACHE["charts"] = charts
    DATA_CACHE["insights"] = insights
    DATA_CACHE["summary"] = summary
    DATA_CACHE["dataset"] = dataset
    DATA_CACHE["clusters"] = clusters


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
                f"Column mismatch! Expected at least: "
                f"{', '.join(REQUIRED_COLUMNS)}. "
                f"Your file has: {', '.join(df.columns)}. "
                f"Missing required: {', '.join(col_report['missing_required'])}."
            )
            if col_report["unknown"]:
                known = [c for c in df.columns if c not in col_report['unknown']]
                msg += f" Recognized: {', '.join(known)}."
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
        predictor_metrics=DATA_CACHE.get("predictor_metrics", {}),
    )


@app.route("/simulator")
def simulator():
    return render_template("simulator.html", predictor_metrics=DATA_CACHE.get("predictor_metrics", {}))


@app.route("/features")
def features():
    return render_template("features.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "predictor_model" not in DATA_CACHE:
        run_analysis(DEFAULT_CSV)
    data = request.get_json()
    pred = predict_marks(
        DATA_CACHE["predictor_model"],
        DATA_CACHE["predictor_features"],
        float(data["attendance"]),
        float(data["study"]),
        float(data["assignment"]),
        float(data["internal"]),
    )
    return jsonify({
        "predicted_marks": pred,
        "grade": predict_grade(pred)
    })


@app.route("/download/csv")
def download_csv():
    import io
    if "dataset" not in DATA_CACHE:
        run_analysis(DEFAULT_CSV)
    df = pd.DataFrame(DATA_CACHE["dataset"])
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=analysis_report.csv"}
    )


@app.route("/download/summary")
def download_summary():
    import io
    if "summary" not in DATA_CACHE:
        run_analysis(DEFAULT_CSV)
    s = DATA_CACHE["summary"]
    lines = [
        "STUDENT PERFORMANCE ANALYSIS - SUMMARY REPORT",
        "=" * 50,
        f"Total Students: {s['total']}",
        f"Pass: {s['pass_count']} ({s['pass_pct']}%)",
        f"Fail: {s['fail_count']} ({s['fail_pct']}%)",
        f"Average Marks: {s['avg_marks']}",
        f"Median Marks: {s['median_marks']}",
        f"Highest Marks: {s['highest_marks']}",
        f"Lowest Marks: {s['lowest_marks']}",
        f"Std Deviation: {s['std_marks']}",
        f"Avg Attendance: {s['avg_attendance']}%",
        f"Avg Study Hours: {s['avg_study']}/day",
    ]
    buf = io.StringIO()
    buf.write("\n".join(lines))
    buf.seek(0)
    return Response(
        buf.getvalue(),
        mimetype="text/plain",
        headers={"Content-disposition": "attachment; filename=summary_report.txt"}
    )


if __name__ == "__main__":
    app.run(debug=True, port=3000)
