import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
STATIC_OUTPUT = os.path.join("static", "charts")
os.makedirs(STATIC_OUTPUT, exist_ok=True)

def load_data(path):
    df = pd.read_csv(path)
    return df

COLUMN_ALIASES = {
    "Student_ID": ["student id", "student_id", "sid", "studentid", "id", "roll no", "rollno",
                    "roll_number", "roll", "rollno.", "student number", "student_number"],
    "Student_Name": ["student name", "student_name", "sname", "studentname", "name", "student"],
    "Attendance_Percentage": ["attendance percentage", "attendance_percentage", "attendance", "attendance%",
                               "att %", "att%", "attendence", "attendence_percentage",
                               "attendance percent", "attendance_%"],
    "Study_Hours_Per_Day": ["study hours per day", "study_hours_per_day", "study hours", "study_hours",
                             "study hrs", "studytime", "study time", "studytime", "hours studied",
                             "hrs studied", "daily study hours", "daily_study_hours",
                             "study_hours", "study hours/day", "studying hours"],
    "Assignment_Score": ["assignment score", "assignment_score", "assignment", "assignment%",
                          "assignment marks", "assignment_marks", "assign score", "assign",
                          "assignment_score_", "assignments"],
    "Internal_Marks": ["internal marks", "internal_marks", "internal", "internal assessment",
                        "ia marks", "ia", "internal_assessment", "internal mark", "internal_mark"],
    "Final_Marks": ["final marks", "final_marks", "final", "marks", "total marks", "total_marks",
                     "total", "score", "final score", "final_score", "total score", "total_score",
                     "final exam score", "final_exam_score", "exam score", "exam_score",
                     "final grade", "semester score", "semester_score"],
    "Result": ["result", "grade", "status", "final result", "final_result", "pass fail", "pass/fail",
               "outcome", "passed"]
}

REQUIRED_COLUMNS = [
    "Attendance_Percentage", "Study_Hours_Per_Day", "Final_Marks"
]

OPTIONAL_COLUMNS = [
    "Student_ID", "Student_Name", "Assignment_Score", "Internal_Marks", "Result"
]

def _normalize(name):
    return re.sub(r"[^a-z0-9]", "", name.strip().lower())

def normalize_columns(df):
    mapping = {}
    unknown = []
    expected_norm = {_normalize(col): col for col in COLUMN_ALIASES}
    alias_norm = {}
    for std_name, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            alias_norm[_normalize(a)] = std_name
    for col in df.columns:
        key = _normalize(col)
        if key in expected_norm:
            mapping[col] = expected_norm[key]
        elif key in alias_norm:
            mapping[col] = alias_norm[key]
        else:
            unknown.append(col)
    renamed = df.rename(columns=mapping)
    found_cols = [mapping.get(c, c) for c in df.columns]
    missing_req = [c for c in REQUIRED_COLUMNS if c not in renamed.columns]
    missing_opt = [c for c in OPTIONAL_COLUMNS if c not in renamed.columns]
    synthesized = set()
    if not missing_req:
        for col in missing_opt:
            if col == "Result":
                renamed["Result"] = renamed["Final_Marks"].apply(lambda x: "Pass" if x >= 40 else "Fail")
                synthesized.add("Result")
            elif col == "Student_ID":
                renamed["Student_ID"] = [f"S{i+1:03d}" for i in range(len(renamed))]
                synthesized.add("Student_ID")
            elif col == "Student_Name":
                renamed["Student_Name"] = [f"Student {i+1}" for i in range(len(renamed))]
                synthesized.add("Student_Name")
    report = {
        "mapped": {col: mapping[col] for col in mapping},
        "unknown": unknown,
        "missing_required": missing_req,
        "missing_optional": missing_opt,
        "all_found": len(missing_req) == 0,
        "synthesized": synthesized
    }
    return renamed, report

def validate_csv(df):
    _, report = normalize_columns(df)
    return report

def clean_data(df):
    result = {}
    result["initial_records"] = df.shape[0]
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    result["missing"] = missing.to_dict() if not missing.empty else {}
    before = df.shape[0]
    df.drop_duplicates(inplace=True)
    after = df.shape[0]
    result["duplicates_removed"] = before - after
    df.dropna(inplace=True)
    num_cols = ["Attendance_Percentage", "Study_Hours_Per_Day", "Final_Marks"]
    if "Assignment_Score" in df.columns:
        num_cols.append("Assignment_Score")
    if "Internal_Marks" in df.columns:
        num_cols.append("Internal_Marks")
    for col in num_cols:
        if col in df.columns:
            df = df[pd.to_numeric(df[col], errors="coerce").notna()]
            df[col] = pd.to_numeric(df[col])
    df = df[df["Attendance_Percentage"].between(0, 100)]
    df = df[df["Study_Hours_Per_Day"].between(0, 24)]
    if "Assignment_Score" in df.columns:
        df = df[df["Assignment_Score"].between(0, 100)]
    if "Internal_Marks" in df.columns:
        df = df[df["Internal_Marks"].between(0, 50)]
    df = df[df["Final_Marks"].between(0, 100)]
    df.reset_index(drop=True, inplace=True)
    result["records_after_clean"] = df.shape[0]
    return df, result

def explore_data(df):
    return {
        "head": df.head().to_dict(orient="records"),
        "tail": df.tail().to_dict(orient="records"),
        "columns": [{"name": col, "dtype": str(df[col].dtype)} for col in df.columns],
        "info": f"{df.shape[0]} rows x {df.shape[1]} columns",
        "describe": df.describe().to_dict()
    }

def analyze_performance(df):
    corr_att = round(df["Attendance_Percentage"].corr(df["Final_Marks"]), 3)
    corr_study = round(df["Study_Hours_Per_Day"].corr(df["Final_Marks"]), 3)
    has_assign_col = "Assignment_Score" in df.columns and df["Assignment_Score"].nunique() > 1
    has_internal_col = "Internal_Marks" in df.columns and df["Internal_Marks"].nunique() > 1
    if has_assign_col:
        corr_assign = round(df["Assignment_Score"].corr(df["Final_Marks"]), 3)
    else:
        corr_assign = None
    high_att = round(df[df["Attendance_Percentage"] >= 80]["Final_Marks"].mean(), 2)
    low_att = round(df[df["Attendance_Percentage"] < 80]["Final_Marks"].mean(), 2)
    high_study = round(df[df["Study_Hours_Per_Day"] >= 5]["Final_Marks"].mean(), 2)
    low_study = round(df[df["Study_Hours_Per_Day"] < 5]["Final_Marks"].mean(), 2)
    if has_assign_col:
        high_assign = round(df[df["Assignment_Score"] >= 75]["Final_Marks"].mean(), 2)
        low_assign = round(df[df["Assignment_Score"] < 75]["Final_Marks"].mean(), 2)
    else:
        high_assign = None
        low_assign = None
    top5 = df.nlargest(5, "Final_Marks")[["Student_ID", "Student_Name", "Final_Marks"]].to_dict(orient="records")
    bot5 = df.nsmallest(5, "Final_Marks")[["Student_ID", "Student_Name", "Final_Marks"]].to_dict(orient="records")
    return {
        "corr_attendance": corr_att,
        "corr_study": corr_study,
        "corr_assignment": corr_assign,
        "high_att": high_att,
        "low_att": low_att,
        "high_study": high_study,
        "low_study": low_study,
        "high_assign": high_assign,
        "low_assign": low_assign,
        "top5": top5,
        "bottom5": bot5,
        "assign_available": has_assign_col,
        "internal_available": has_internal_col
    }

def visualize_data(df):
    charts = []
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    top20 = df.nlargest(20, "Final_Marks")
    bars = ax1.bar(top20["Student_Name"], top20["Final_Marks"], color="steelblue", edgecolor="navy")
    for bar, val in zip(bars, top20["Final_Marks"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, str(val),
                 ha="center", va="bottom", fontsize=8)
    ax1.set_title("Top 20 Students by Total Score", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Student Name")
    ax1.set_ylabel("Final Marks")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    path = os.path.join(STATIC_OUTPUT, "bar_chart_marks_comparison.png")
    fig1.savefig(path, dpi=150)
    plt.close(fig1)
    charts.append("bar_chart_marks_comparison.png")
    pass_count = df[df["Result"] == "Pass"].shape[0]
    fail_count = df[df["Result"] == "Fail"].shape[0]
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    colors = ["#4CAF50", "#FF5722"]
    ax2.pie([pass_count, fail_count], labels=["Pass", "Fail"], autopct="%1.1f%%",
            colors=colors, startangle=90, explode=(0.05, 0.05),
            shadow=True, textprops={"fontsize": 13, "fontweight": "bold"})
    ax2.set_title("Student Pass/Fail Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(STATIC_OUTPUT, "pie_chart_pass_fail.png")
    fig2.savefig(path, dpi=150)
    plt.close(fig2)
    charts.append("pie_chart_pass_fail.png")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sc1 = ax3.scatter(df["Study_Hours_Per_Day"], df["Final_Marks"],
                      c=df["Attendance_Percentage"], cmap="viridis", alpha=0.7, s=80,
                      edgecolors="black", linewidth=0.5)
    cbar = plt.colorbar(sc1, ax=ax3)
    cbar.set_label("Attendance %")
    slope, intercept = np.polyfit(df["Study_Hours_Per_Day"], df["Final_Marks"], 1)
    x_vals = np.linspace(df["Study_Hours_Per_Day"].min(), df["Study_Hours_Per_Day"].max(), 100)
    ax3.plot(x_vals, slope * x_vals + intercept, color="red", linestyle="--", linewidth=2,
             label=f"Trend (y={slope:.2f}x+{intercept:.2f})")
    ax3.set_title("Relationship Between Study Hours and Final Marks", fontsize=14, fontweight="bold")
    ax3.set_xlabel("Study Hours Per Day")
    ax3.set_ylabel("Final Marks")
    ax3.legend()
    plt.tight_layout()
    path = os.path.join(STATIC_OUTPUT, "scatter_study_hours_vs_marks.png")
    fig3.savefig(path, dpi=150)
    plt.close(fig3)
    charts.append("scatter_study_hours_vs_marks.png")
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    sc2 = ax4.scatter(df["Attendance_Percentage"], df["Final_Marks"],
                      c=df["Study_Hours_Per_Day"], cmap="plasma", alpha=0.7, s=80,
                      edgecolors="black", linewidth=0.5)
    cbar2 = plt.colorbar(sc2, ax=ax4)
    cbar2.set_label("Study Hours/Day")
    slope2, intercept2 = np.polyfit(df["Attendance_Percentage"], df["Final_Marks"], 1)
    x_vals2 = np.linspace(df["Attendance_Percentage"].min(), df["Attendance_Percentage"].max(), 100)
    ax4.plot(x_vals2, slope2 * x_vals2 + intercept2, color="red", linestyle="--", linewidth=2,
             label=f"Trend (y={slope2:.2f}x+{intercept2:.2f})")
    ax4.set_title("Relationship Between Attendance and Final Marks", fontsize=14, fontweight="bold")
    ax4.set_xlabel("Attendance Percentage")
    ax4.set_ylabel("Final Marks")
    ax4.legend()
    plt.tight_layout()
    path = os.path.join(STATIC_OUTPUT, "scatter_attendance_vs_marks.png")
    fig4.savefig(path, dpi=150)
    plt.close(fig4)
    charts.append("scatter_attendance_vs_marks.png")
    fig5, axes5 = plt.subplots(1, 2, figsize=(14, 5))
    axes5[0].hist(df["Final_Marks"], bins=15, color="steelblue", edgecolor="black", alpha=0.7)
    axes5[0].axvline(df["Final_Marks"].mean(), color="red", linestyle="--", linewidth=2,
                     label=f"Mean = {df['Final_Marks'].mean():.1f}")
    axes5[0].set_title("Distribution of Student Marks", fontsize=13, fontweight="bold")
    axes5[0].set_xlabel("Final Marks")
    axes5[0].set_ylabel("Frequency")
    axes5[0].legend()
    axes5[1].hist(df["Attendance_Percentage"], bins=15, color="orange", edgecolor="black", alpha=0.7)
    axes5[1].axvline(df["Attendance_Percentage"].mean(), color="red", linestyle="--", linewidth=2,
                     label=f"Mean = {df['Attendance_Percentage'].mean():.1f}")
    axes5[1].set_title("Distribution of Student Attendance", fontsize=13, fontweight="bold")
    axes5[1].set_xlabel("Attendance Percentage")
    axes5[1].set_ylabel("Frequency")
    axes5[1].legend()
    plt.tight_layout()
    path = os.path.join(STATIC_OUTPUT, "histogram_distributions.png")
    fig5.savefig(path, dpi=150)
    plt.close(fig5)
    charts.append("histogram_distributions.png")
    return charts

def get_available_features(df):
    features = ["Attendance_Percentage", "Study_Hours_Per_Day"]
    if "Assignment_Score" in df.columns and df["Assignment_Score"].nunique() > 1:
        features.append("Assignment_Score")
    if "Internal_Marks" in df.columns and df["Internal_Marks"].nunique() > 1:
        features.append("Internal_Marks")
    return features

def generate_insights(df, corr_att, corr_study, corr_assign, assign_available=False):
    observations = []
    corrs = {"attendance": abs(corr_att), "study hours": abs(corr_study)}
    if assign_available and corr_assign is not None and not np.isnan(corr_assign):
        corrs["assignment score"] = abs(corr_assign)
    top_factor = max(corrs, key=corrs.get)
    top_val = corrs[top_factor]
    if top_val > 0.5:
        observations.append(f"{top_factor.title()} is the strongest factor affecting final marks "
                            f"(correlation: {top_val:.2f}).")
    else:
        parts = [f"Attendance ({abs(corr_att):.2f})", f"Study ({abs(corr_study):.2f})"]
        if assign_available and corr_assign is not None:
            parts.append(f"Assignment ({abs(corr_assign):.2f})")
        observations.append(f"No single factor shows strong dominance. " + ", ".join(parts) + ".")
    att_gap = float(df[df["Attendance_Percentage"] >= 80]["Final_Marks"].mean()) - \
              float(df[df["Attendance_Percentage"] < 80]["Final_Marks"].mean())
    if att_gap > 20:
        observations.append(f"Students with 80%+ attendance score {att_gap:.1f} marks higher on average "
                            f"than those below 80% attendance.")
    elif att_gap > 10:
        observations.append(f"Attendance matters: {att_gap:.1f} marks gap between high and low attendance groups.")
    else:
        observations.append(f"Attendance impact is modest ({att_gap:.1f} marks gap between groups).")
    study_gap = float(df[df["Study_Hours_Per_Day"] >= 5]["Final_Marks"].mean()) - \
                float(df[df["Study_Hours_Per_Day"] < 5]["Final_Marks"].mean())
    if study_gap > 15:
        observations.append(f"Students studying 5+ hours/day score {study_gap:.1f} marks higher than those "
                            f"studying less.")
    elif study_gap > 5:
        observations.append(f"Study time shows moderate effect: {study_gap:.1f} marks gap.")
    else:
        observations.append(f"Study hours alone may not be the deciding factor ({study_gap:.1f} marks gap).")
    if assign_available and "Assignment_Score" in df.columns and df["Assignment_Score"].nunique() > 1:
        assign_gap = float(df[df["Assignment_Score"] >= 75]["Final_Marks"].mean()) - \
                     float(df[df["Assignment_Score"] < 75]["Final_Marks"].mean())
        if assign_gap > 20:
            observations.append(f"Strong assignment performers score {assign_gap:.1f} marks higher "
                                f"than others.")
        elif assign_gap > 5:
            observations.append(f"Assignment scores show {assign_gap:.1f} marks gap between high and low performers.")
        else:
            observations.append(f"Assignment impact appears limited ({assign_gap:.1f} marks gap).")
    pass_pct = (df["Result"] == "Pass").mean() * 100
    if pass_pct >= 75:
        observations.append(f"Overall pass rate is high at {pass_pct:.0f}% \u2014 most students are performing well.")
    elif pass_pct >= 50:
        observations.append(f"Pass rate is {pass_pct:.0f}% \u2014 about half the students need attention.")
    else:
        observations.append(f"Pass rate is only {pass_pct:.0f}% \u2014 significant intervention may be required.")
    mean_study = df["Study_Hours_Per_Day"].mean()
    high_study = df[df["Study_Hours_Per_Day"] > 4]["Final_Marks"].mean()
    low_study = df[df["Study_Hours_Per_Day"] <= 4]["Final_Marks"].mean()
    observations.append(f"Students studying more than 4 hours/day score {high_study:.1f} vs {low_study:.1f} for those studying less.")
    if "Cluster_Label" in df.columns:
        cluster_counts = df["Cluster_Label"].value_counts()
        if "High Performers" in cluster_counts.index:
            observations.append(f"Cluster with top-performing students contains {int(cluster_counts['High Performers'])} students.")
    at_risk_students = df[(df["Attendance_Percentage"] < 60) | (df["Final_Marks"] < 40)]
    risk_count = len(at_risk_students)
    if risk_count > 0:
        observations.append(f"{risk_count} student(s) require academic support based on low attendance or marks.")
    low_att_risk = df[df["Attendance_Percentage"] < 60]
    if len(low_att_risk) > 0:
        avg_low_att_marks = low_att_risk["Final_Marks"].mean()
        observations.append(f"Students with attendance below 60% show average marks of {avg_low_att_marks:.1f}, indicating lower performance.")
    at_risk = df[(df["Attendance_Percentage"] < 60) | (df["Study_Hours_Per_Day"] < 3)].copy()
    risk_cols = ["Student_ID", "Student_Name", "Attendance_Percentage",
                 "Study_Hours_Per_Day", "Final_Marks"]
    at_risk_list = at_risk[risk_cols].to_dict(orient="records")
    return {
        "observations": observations,
        "at_risk": at_risk_list,
        "at_risk_count": len(at_risk_list)
    }

def get_summary(df, has_assignment=True, has_internal=True):
    pass_count = df[df["Result"] == "Pass"].shape[0]
    fail_count = df[df["Result"] == "Fail"].shape[0]
    total = df.shape[0]
    avg_assignment_val = None
    avg_internal_val = None
    if has_assignment and "Assignment_Score" in df.columns:
        avg_assignment_val = round(float(df["Assignment_Score"].mean()), 1)
    if has_internal and "Internal_Marks" in df.columns:
        avg_internal_val = round(float(df["Internal_Marks"].mean()), 1)
    result = {
        "total": total,
        "pass_count": int(pass_count),
        "pass_pct": round((pass_count / total) * 100, 1) if total else 0,
        "fail_count": int(fail_count),
        "fail_pct": round((fail_count / total) * 100, 1) if total else 0,
        "avg_marks": round(float(df["Final_Marks"].mean()), 2),
        "median_marks": round(float(df["Final_Marks"].median()), 2),
        "std_marks": round(float(df["Final_Marks"].std()), 2),
        "highest_marks": round(float(df["Final_Marks"].max()), 2),
        "lowest_marks": round(float(df["Final_Marks"].min()), 2),
        "avg_attendance": round(float(df["Attendance_Percentage"].mean()), 1),
        "avg_study": round(float(df["Study_Hours_Per_Day"].mean()), 2),
        "avg_assignment": avg_assignment_val,
        "avg_internal": avg_internal_val
    }
    return result

def cluster_students(df):
    features = get_available_features(df)
    X = df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)
    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    center_ranks = np.argsort(centers.mean(axis=1))[::-1]
    label_map = {
        center_ranks[0]: "High Performers",
        center_ranks[1]: "Medium Performers",
        center_ranks[2]: "Low Performers"
    }
    df["Cluster_Label"] = df["Cluster"].map(label_map)
    agg_dict = {
        "count": ("Student_ID", "count"),
        "avg_attendance": ("Attendance_Percentage", "mean"),
        "avg_study": ("Study_Hours_Per_Day", "mean"),
        "avg_final": ("Final_Marks", "mean")
    }
    if "Assignment_Score" in features:
        agg_dict["avg_assignment"] = ("Assignment_Score", "mean")
    if "Internal_Marks" in features:
        agg_dict["avg_internal"] = ("Internal_Marks", "mean")
    cluster_summary = df.groupby("Cluster_Label").agg(**agg_dict).round(2).reset_index()
    cluster_cols = ["Student_ID", "Student_Name", "Cluster_Label",
                    "Attendance_Percentage", "Study_Hours_Per_Day", "Final_Marks"]
    if "Assignment_Score" in features:
        cluster_cols.insert(-1, "Assignment_Score")
    if "Internal_Marks" in features:
        cluster_cols.insert(-1, "Internal_Marks")
    cluster_data = df[cluster_cols].to_dict(orient="records")
    return {
        "summary": cluster_summary.to_dict(orient="records"),
        "students": cluster_data
    }

def visualize_data_plotly(df):
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    import json
    charts_plotly = []
    top20 = df.nlargest(20, "Final_Marks")
    fig1 = px.bar(top20, x="Student_Name", y="Final_Marks",
                   title="Top 20 Students by Total Score",
                   text="Final_Marks", color="Final_Marks",
                   color_continuous_scale="blues")
    fig1.update_traces(textposition="outside")
    fig1.update_layout(xaxis_tickangle=-45, height=400)
    charts_plotly.append(json.loads(pio.to_json(fig1)))
    pass_c = int(df[df["Result"] == "Pass"].shape[0])
    fail_c = int(df[df["Result"] == "Fail"].shape[0])
    fig2 = go.Figure(data=[go.Pie(labels=["Pass", "Fail"], values=[pass_c, fail_c],
                                    marker_colors=["#4CAF50", "#FF5722"],
                                    textinfo="label+percent", pull=[0.05, 0.05])])
    fig2.update_layout(title="Student Pass/Fail Distribution", height=400, showlegend=False)
    charts_plotly.append(json.loads(pio.to_json(fig2)))
    fig3 = px.scatter(df, x="Study_Hours_Per_Day", y="Final_Marks",
                       color="Attendance_Percentage", color_continuous_scale="viridis",
                       title="Relationship Between Study Hours and Final Marks",
                       labels={"Study_Hours_Per_Day": "Study Hours Per Day",
                               "Final_Marks": "Final Marks"},
                       height=400)
    charts_plotly.append(json.loads(pio.to_json(fig3)))
    fig4 = px.scatter(df, x="Attendance_Percentage", y="Final_Marks",
                       color="Study_Hours_Per_Day", color_continuous_scale="plasma",
                       title="Relationship Between Attendance and Final Marks",
                       labels={"Attendance_Percentage": "Attendance Percentage",
                               "Final_Marks": "Final Marks"},
                       height=400)
    charts_plotly.append(json.loads(pio.to_json(fig4)))
    fig5 = px.histogram(df, x="Final_Marks", nbins=15, title="Distribution of Student Marks",
                         marginal="box", height=350, color_discrete_sequence=["steelblue"])
    fig5.add_vline(x=float(df["Final_Marks"].mean()), line_dash="dash",
                   line_color="red", annotation_text=f"Mean={df['Final_Marks'].mean():.1f}")
    charts_plotly.append(json.loads(pio.to_json(fig5)))
    fig6 = px.histogram(df, x="Attendance_Percentage", nbins=15,
                         title="Distribution of Student Attendance",
                         marginal="box", height=350, color_discrete_sequence=["orange"])
    fig6.add_vline(x=float(df["Attendance_Percentage"].mean()), line_dash="dash",
                   line_color="red", annotation_text=f"Mean={df['Attendance_Percentage'].mean():.1f}")
    charts_plotly.append(json.loads(pio.to_json(fig6)))
    if "Cluster_Label" in df.columns:
        features = get_available_features(df)
        fig7 = px.scatter(df, x="Attendance_Percentage", y="Final_Marks",
                           color="Cluster_Label",                         title="Student Performance Clusters",
                           color_discrete_map={"High Performers": "#2ecc71",
                                               "Medium Performers": "#f39c12",
                                               "Low Performers": "#e74c3c"},
                           hover_data=["Student_Name", "Study_Hours_Per_Day"] + features,
                           height=450)
        centroids = df.groupby("Cluster_Label")[["Attendance_Percentage", "Final_Marks"]].mean().reset_index()
        fig7.add_trace(go.Scatter(x=centroids["Attendance_Percentage"], y=centroids["Final_Marks"],
                                    mode="markers", marker=dict(symbol="star", size=20, color="black"),
                                    name="Centroids"))
        charts_plotly.append(json.loads(pio.to_json(fig7)))
    return charts_plotly

def train_predictor(df):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    features = get_available_features(df)
    X = df[features].values
    y = df["Final_Marks"].values
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    r2 = round(r2_score(y, preds), 3)
    rmse = round(float(np.sqrt(mean_squared_error(y, preds))), 2)
    mae = round(float(mean_absolute_error(y, preds)), 2)
    coeffs = dict(zip(features, [round(c, 4) for c in model.coef_]))
    metrics = {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "coefficients": coeffs,
        "intercept": round(float(model.intercept_), 4),
        "features": features
    }
    return model, features, metrics

def predict_marks(model, features, attendance, study, assignment=0, internal=0):
    import numpy as np
    input_dict = {
        "Attendance_Percentage": attendance,
        "Study_Hours_Per_Day": study
    }
    if "Assignment_Score" in features:
        input_dict["Assignment_Score"] = assignment
    if "Internal_Marks" in features:
        input_dict["Internal_Marks"] = internal
    inp = np.array([[input_dict[f] for f in features]])
    pred = model.predict(inp)[0]
    return round(max(0, min(100, pred)), 1)

def predict_grade(marks):
    if marks >= 90: return "A+"
    if marks >= 80: return "A"
    if marks >= 70: return "B+"
    if marks >= 60: return "B"
    if marks >= 50: return "C"
    if marks >= 40: return "D"
    return "F"

def predict_performance_category(marks):
    if marks >= 81:
        return "Excellent", "Maintain current study habits."
    elif marks >= 61:
        return "Good", "Consistent effort is working well."
    elif marks >= 41:
        return "Average", "Consider increasing study hours."
    else:
        return "Poor", "Academic support is strongly recommended."

def get_risk_level(attendance, marks):
    if attendance < 60 and marks < 40:
        return "High Risk"
    elif attendance < 60 or marks < 40:
        return "Medium Risk"
    return "Low Risk"

def generate_correlation_heatmap(df):
    corr_cols = ["Attendance_Percentage", "Study_Hours_Per_Day", "Final_Marks"]
    if "Assignment_Score" in df.columns and df["Assignment_Score"].nunique() > 1:
        corr_cols.insert(-1, "Assignment_Score")
    if "Internal_Marks" in df.columns and df["Internal_Marks"].nunique() > 1:
        corr_cols.insert(-1, "Internal_Marks")
    if len(corr_cols) < 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "Not enough varied features for correlation heatmap",
                ha="center", va="center", fontsize=14, color="gray")
        ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(STATIC_OUTPUT, "correlation_heatmap.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return "correlation_heatmap.png"
    corr_matrix = df[corr_cols].corr().round(3)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                fmt=".3f", ax=ax)
    ax.set_title("Correlation Heatmap - Student Performance Factors", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(STATIC_OUTPUT, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return "correlation_heatmap.png"

def generate_feature_importance(df):
    corr_cols = ["Attendance_Percentage", "Study_Hours_Per_Day"]
    if "Assignment_Score" in df.columns and df["Assignment_Score"].nunique() > 1:
        corr_cols.append("Assignment_Score")
    if "Internal_Marks" in df.columns and df["Internal_Marks"].nunique() > 1:
        corr_cols.append("Internal_Marks")
    if not corr_cols:
        return []
    abs_corrs = {col: abs(round(df[col].corr(df["Final_Marks"]), 3)) for col in corr_cols}
    total = sum(abs_corrs.values()) or 1
    result = [{"factor": col.replace("_", " ").title(),
               "correlation": abs_corrs[col],
               "impact_pct": round((abs_corrs[col] / total) * 100, 1)}
              for col in corr_cols]
    result.sort(key=lambda x: x["impact_pct"], reverse=True)
    return result

def get_data_quality_report(df, cleaning):
    total_missing = sum(cleaning.get("missing", {}).values()) if cleaning.get("missing") else 0
    return {
        "total_records": cleaning.get("initial_records", df.shape[0]),
        "clean_records": df.shape[0],
        "missing_values": total_missing,
        "duplicate_records": cleaning.get("duplicates_removed", 0)
    }

def visualize_clusters(df):
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = {"High Performers": "#2ecc71", "Medium Performers": "#f39c12", "Low Performers": "#e74c3c"}
    for label in ["High Performers", "Medium Performers", "Low Performers"]:
        subset = df[df["Cluster_Label"] == label]
        ax.scatter(subset["Attendance_Percentage"], subset["Final_Marks"],
                   c=colors[label], label=label, s=100, edgecolors="black",
                   linewidth=0.5, alpha=0.8)
    centroids = df.groupby("Cluster_Label")[["Attendance_Percentage", "Final_Marks"]].mean()
    for label, row in centroids.iterrows():
        ax.scatter(row["Attendance_Percentage"], row["Final_Marks"],
                   c=colors[label], s=250, edgecolors="black", linewidth=2,
                   marker="*", zorder=5)
    ax.set_title("Student Performance Clusters (Attendance vs Final Marks)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Attendance Percentage")
    ax.set_ylabel("Final Marks")
    ax.legend(fontsize=11)
    plt.tight_layout()
    path = os.path.join(STATIC_OUTPUT, "cluster_scatter.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return "cluster_scatter.png"

def generate_key_insights(df, analysis, predictor_metrics, clusters):
    insights = []
    corr_att = analysis["corr_attendance"]
    corr_study = analysis["corr_study"]
    insights.append({
        "icon": "\U0001F4CA",
        "title": "Attendance Correlation",
        "text": f"Attendance vs Final Marks correlation is {corr_att}. "
                f"{'Strong positive relationship.' if abs(corr_att) > 0.5 else 'Moderate relationship.'}"
    })
    insights.append({
        "icon": "\U0001F4D6",
        "title": "Study Hours Correlation",
        "text": f"Study Hours vs Final Marks correlation is {corr_study}. "
                f"{'Strong positive relationship.' if abs(corr_study) > 0.5 else 'Moderate relationship.'}"
    })
    pass_pct = (df["Result"] == "Pass").mean() * 100
    insights.append({
        "icon": "\u2705",
        "title": "Pass Rate",
        "text": f"{pass_pct:.0f}% of students passed (scored 40+). "
                f"{'Strong overall performance.' if pass_pct >= 75 else 'Room for improvement.'}"
    })
    avg_marks = df["Final_Marks"].mean()
    insights.append({
        "icon": "\U0001F3C6",
        "title": "Average Performance",
        "text": f"Mean final marks: {avg_marks:.1f}. "
                f"Median: {df['Final_Marks'].median():.1f}. "
                f"Std Dev: {df['Final_Marks'].std():.1f}."
    })
    att_gap = float(df[df["Attendance_Percentage"] >= 80]["Final_Marks"].mean()) - \
              float(df[df["Attendance_Percentage"] < 80]["Final_Marks"].mean())
    insights.append({
        "icon": "\U0001F3EB",
        "title": "Attendance Impact",
        "text": f"{'Significant' if abs(att_gap) > 15 else 'Moderate'} gap of {att_gap:.1f} marks "
                f"between high (\u226580%) and low (<80%) attendance groups."
    })
    if predictor_metrics:
        insights.append({
            "icon": "\U0001F4C8",
            "title": "Model Accuracy",
            "text": f"R\u00b2 Score: {predictor_metrics['r2']}, "
                    f"MAE: {predictor_metrics['mae']}, "
                    f"RMSE: {predictor_metrics['rmse']}."
        })
    if clusters and clusters.get("summary"):
        total = sum(c["count"] for c in clusters["summary"])
        high_count = next((c["count"] for c in clusters["summary"] if "High" in c.get("Cluster_Label", "")), 0)
        low_count = next((c["count"] for c in clusters["summary"] if "Low" in c.get("Cluster_Label", "")), 0)
        high_pct = round(high_count / total * 100, 1) if total else 0
        low_pct = round(low_count / total * 100, 1) if total else 0
        insights.append({
            "icon": "\U0001F9D0",
            "title": "Cluster Distribution",
            "text": f"{high_pct}% high performers, {low_pct}% low performers across {total} students."
        })
    at_risk = df[(df["Attendance_Percentage"] < 60) | (df["Final_Marks"] < 40)]
    if len(at_risk) > 0:
        insights.append({
            "icon": "\u26A0\uFE0F",
            "title": "At-Risk Students",
            "text": f"{len(at_risk)} student(s) identified needing academic support "
                    f"(attendance <60% or marks <40)."
        })
    return insights

def get_cluster_interpretation(clusters):
    interpretations = []
    for c in clusters.get("summary", []):
        label = c.get("Cluster_Label", "")
        count = c.get("count", 0)
        avg_att = c.get("avg_attendance", 0)
        avg_final = c.get("avg_final", 0)
        if "High" in label:
            interpretations.append({
                "label": label,
                "desc": f"Students with high attendance ({avg_att}%) and high marks ({avg_final}). Consistent performers."
            })
        elif "Medium" in label:
            interpretations.append({
                "label": label,
                "desc": f"Students with average performance (marks: {avg_final}). Can improve with more effort."
            })
        else:
            interpretations.append({
                "label": label,
                "desc": f"Students needing academic improvement (attendance: {avg_att}%, marks: {avg_final}). Require support."
            })
    return interpretations

def get_chart_columns(df):
    numeric = ["Attendance_Percentage", "Study_Hours_Per_Day", "Final_Marks"]
    if "Assignment_Score" in df.columns and df["Assignment_Score"].nunique() > 1:
        numeric.append("Assignment_Score")
    if "Internal_Marks" in df.columns and df["Internal_Marks"].nunique() > 1:
        numeric.append("Internal_Marks")
    categorical = ["Result"]
    if "Cluster_Label" in df.columns:
        categorical.append("Cluster_Label")
    return {"numeric": numeric, "categorical": categorical}
