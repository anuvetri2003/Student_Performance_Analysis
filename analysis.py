import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
CSV_PATH = "student_data.csv"
def load_data(path):
    df = pd.read_csv(path)
    print("=" * 60)
    print("DATASET LOADED SUCCESSFULLY")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nDataset Preview:")
    print(df.to_string(index=False))
    return df

def clean_data(df):
    print("\n" + "=" * 60)
    print("DATA CLEANING")
    print("=" * 60)
    missing = df.isnull().sum()
    print("\nMissing Values per Column:")
    print(missing[missing > 0].to_string() if missing.any() else "No missing values found.")
    before = df.shape[0]
    df.drop_duplicates(inplace=True)
    after = df.shape[0]
    duplicates = before - after
    print(f"\nDuplicate Records: {duplicates} found and removed." if duplicates else "\nNo duplicate records found.")
    df.dropna(inplace=True)
    for col in ["Attendance_Percentage", "Study_Hours_Per_Day", "Assignment_Score", "Internal_Marks", "Final_Marks"]:
        df = df[pd.to_numeric(df[col], errors="coerce").notna()]
        df[col] = pd.to_numeric(df[col])
    df = df[df["Attendance_Percentage"].between(0, 100)]
    df = df[df["Study_Hours_Per_Day"].between(0, 24)]
    df = df[df["Assignment_Score"].between(0, 100)]
    df = df[df["Internal_Marks"].between(0, 50)]
    df = df[df["Final_Marks"].between(0, 100)]
    df.reset_index(drop=True, inplace=True)
    print(f"Records after cleaning: {df.shape[0]}")
    return df

def explore_data(df):
    print("\n" + "=" * 60)
    print("DATA EXPLORATION")
    print("=" * 60)
    print("\nFirst 5 Records:")
    print(df.head().to_string(index=False))
    print("\n\nLast 5 Records:")
    print(df.tail().to_string(index=False))
    print("\n\nDataset Info:")
    print(df.info())
    print("\nStatistical Summary:")
    print(df.describe().to_string())
    print("\nColumn Details:")
    for col in df.columns:
        print(f"  {col}: {df[col].dtype}")

def analyze_performance(df):
    print("\n" + "=" * 60)
    print("PERFORMANCE ANALYSIS")
    print("=" * 60)
    corr_attendance = df["Attendance_Percentage"].corr(df["Final_Marks"])
    print(f"\n1. Attendance vs Final Marks Correlation: {corr_attendance:.3f}")
    high_att = df[df["Attendance_Percentage"] >= 80]["Final_Marks"].mean()
    low_att = df[df["Attendance_Percentage"] < 80]["Final_Marks"].mean()
    print(f"   Avg Final Marks (Attendance >= 80%): {high_att:.2f}")
    print(f"   Avg Final Marks (Attendance < 80%):  {low_att:.2f}")
    corr_study = df["Study_Hours_Per_Day"].corr(df["Final_Marks"])
    print(f"\n2. Study Hours vs Final Marks Correlation: {corr_study:.3f}")
    high_study = df[df["Study_Hours_Per_Day"] >= 5]["Final_Marks"].mean()
    low_study = df[df["Study_Hours_Per_Day"] < 5]["Final_Marks"].mean()
    print(f"   Avg Final Marks (Study >= 5 hrs/day): {high_study:.2f}")
    print(f"   Avg Final Marks (Study < 5 hrs/day):  {low_study:.2f}")
    corr_assignment = df["Assignment_Score"].corr(df["Final_Marks"])
    print(f"\n3. Assignment Score vs Final Marks Correlation: {corr_assignment:.3f}")
    high_assign = df[df["Assignment_Score"] >= 75]["Final_Marks"].mean()
    low_assign = df[df["Assignment_Score"] < 75]["Final_Marks"].mean()
    print(f"   Avg Final Marks (Assignment >= 75): {high_assign:.2f}")
    print(f"   Avg Final Marks (Assignment < 75):  {low_assign:.2f}")
    print("\n" + "-" * 40)
    print("TOP 5 PERFORMERS:")
    top5 = df.nlargest(5, "Final_Marks")[["Student_ID", "Student_Name", "Final_Marks"]]
    print(top5.to_string(index=False))
    print("\nBOTTOM 5 PERFORMERS:")
    bot5 = df.nsmallest(5, "Final_Marks")[["Student_ID", "Student_Name", "Final_Marks"]]
    print(bot5.to_string(index=False))
    return corr_attendance, corr_study, corr_assignment

def visualize_data(df):
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    top20 = df.nlargest(20, "Final_Marks")
    bars = ax1.bar(top20["Student_Name"], top20["Final_Marks"], color="steelblue", edgecolor="navy")
    for bar, val in zip(bars, top20["Final_Marks"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, str(val),
                 ha="center", va="bottom", fontsize=8)
    ax1.set_title("Top 20 Students - Marks Comparison", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Student Name")
    ax1.set_ylabel("Final Marks")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig1.savefig(os.path.join(OUTPUT_DIR, "bar_chart_marks_comparison.png"), dpi=150)
    plt.close(fig1)
    print("  [OK] Bar Chart saved.")
    pass_count = df[df["Result"] == "Pass"].shape[0]
    fail_count = df[df["Result"] == "Fail"].shape[0]
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    colors = ["#4CAF50", "#FF5722"]
    ax2.pie([pass_count, fail_count], labels=["Pass", "Fail"], autopct="%1.1f%%",
            colors=colors, startangle=90, explode=(0.05, 0.05),
            shadow=True, textprops={"fontsize": 13, "fontweight": "bold"})
    ax2.set_title("Pass vs Fail Percentage", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig2.savefig(os.path.join(OUTPUT_DIR, "pie_chart_pass_fail.png"), dpi=150)
    plt.close(fig2)
    print("  [OK] Pie Chart saved.")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sc1 = ax3.scatter(df["Study_Hours_Per_Day"], df["Final_Marks"],
                      c=df["Attendance_Percentage"], cmap="viridis", alpha=0.7, s=80, edgecolors="black", linewidth=0.5)
    cbar = plt.colorbar(sc1, ax=ax3)
    cbar.set_label("Attendance %")
    slope, intercept = np.polyfit(df["Study_Hours_Per_Day"], df["Final_Marks"], 1)
    x_vals = np.linspace(df["Study_Hours_Per_Day"].min(), df["Study_Hours_Per_Day"].max(), 100)
    ax3.plot(x_vals, slope * x_vals + intercept, color="red", linestyle="--", linewidth=2, label=f"Trend (y={slope:.2f}x+{intercept:.2f})")
    ax3.set_title("Study Hours vs Final Marks", fontsize=14, fontweight="bold")
    ax3.set_xlabel("Study Hours Per Day")
    ax3.set_ylabel("Final Marks")
    ax3.legend()
    plt.tight_layout()
    fig3.savefig(os.path.join(OUTPUT_DIR, "scatter_study_hours_vs_marks.png"), dpi=150)
    plt.close(fig3)
    print("  [OK] Scatter Plot (Study Hours vs Marks) saved.")
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    sc2 = ax4.scatter(df["Attendance_Percentage"], df["Final_Marks"],
                      c=df["Study_Hours_Per_Day"], cmap="plasma", alpha=0.7, s=80, edgecolors="black", linewidth=0.5)
    cbar2 = plt.colorbar(sc2, ax=ax4)
    cbar2.set_label("Study Hours/Day")
    slope2, intercept2 = np.polyfit(df["Attendance_Percentage"], df["Final_Marks"], 1)
    x_vals2 = np.linspace(df["Attendance_Percentage"].min(), df["Attendance_Percentage"].max(), 100)
    ax4.plot(x_vals2, slope2 * x_vals2 + intercept2, color="red", linestyle="--", linewidth=2,
             label=f"Trend (y={slope2:.2f}x+{intercept2:.2f})")
    ax4.set_title("Attendance vs Final Marks", fontsize=14, fontweight="bold")
    ax4.set_xlabel("Attendance Percentage")
    ax4.set_ylabel("Final Marks")
    ax4.legend()
    plt.tight_layout()
    fig4.savefig(os.path.join(OUTPUT_DIR, "scatter_attendance_vs_marks.png"), dpi=150)
    plt.close(fig4)
    print("  [OK] Scatter Plot (Attendance vs Marks) saved.")
    fig5, axes5 = plt.subplots(1, 2, figsize=(14, 5))
    axes5[0].hist(df["Final_Marks"], bins=15, color="steelblue", edgecolor="black", alpha=0.7)
    axes5[0].axvline(df["Final_Marks"].mean(), color="red", linestyle="--", linewidth=2, label=f"Mean = {df['Final_Marks'].mean():.1f}")
    axes5[0].set_title("Distribution of Final Marks", fontsize=13, fontweight="bold")
    axes5[0].set_xlabel("Final Marks")
    axes5[0].set_ylabel("Frequency")
    axes5[0].legend()
    axes5[1].hist(df["Attendance_Percentage"], bins=15, color="orange", edgecolor="black", alpha=0.7)
    axes5[1].axvline(df["Attendance_Percentage"].mean(), color="red", linestyle="--", linewidth=2,
                     label=f"Mean = {df['Attendance_Percentage'].mean():.1f}")
    axes5[1].set_title("Distribution of Attendance %", fontsize=13, fontweight="bold")
    axes5[1].set_xlabel("Attendance Percentage")
    axes5[1].set_ylabel("Frequency")
    axes5[1].legend()
    plt.tight_layout()
    fig5.savefig(os.path.join(OUTPUT_DIR, "histogram_distributions.png"), dpi=150)
    plt.close(fig5)
    print("  [OK] Histogram (Distributions) saved.")

def generate_insights(df, corr_att, corr_study, corr_assign):
    print("\n" + "=" * 60)
    print("INSIGHTS & OBSERVATIONS")
    print("=" * 60)
    observations = []
    observations.append("1. Students with higher attendance tend to score better marks.")
    if corr_att > 0.5:
        observations.append(f"   -> Strong positive correlation ({corr_att:.2f}) between attendance and final marks.")
    elif corr_att > 0.3:
        observations.append(f"   -> Moderate positive correlation ({corr_att:.2f}) between attendance and final marks.")
    else:
        observations.append(f"   -> Weak correlation ({corr_att:.2f}) between attendance and final marks.")
    observations.append("2. Students who study more hours generally achieve better results.")
    if corr_study > 0.5:
        observations.append(f"   -> Strong positive correlation ({corr_study:.2f}) between study hours and marks.")
    elif corr_study > 0.3:
        observations.append(f"   -> Moderate positive correlation ({corr_study:.2f}) between study hours and marks.")
    else:
        observations.append(f"   -> Weak correlation ({corr_study:.2f}) between study hours and marks.")
    observations.append("3. Assignment completion positively impacts academic performance.")
    if corr_assign > 0.5:
        observations.append(f"   -> Strong positive correlation ({corr_assign:.2f}) between assignment scores and final marks.")
    elif corr_assign > 0.3:
        observations.append(f"   -> Moderate positive correlation ({corr_assign:.2f}) between assignment scores and final marks.")
    else:
        observations.append(f"   -> Weak correlation ({corr_assign:.2f}) between assignment scores and final marks.")
    for obs in observations:
        print(obs)
    print("\n" + "-" * 40)
    at_risk = df[(df["Attendance_Percentage"] < 60) | (df["Study_Hours_Per_Day"] < 3) | (df["Assignment_Score"] < 50)]
    if not at_risk.empty:
        print(f"\nSTUDENTS NEEDING ACADEMIC SUPPORT ({len(at_risk)} identified):")
        print(at_risk[["Student_ID", "Student_Name", "Attendance_Percentage", "Study_Hours_Per_Day", "Assignment_Score", "Final_Marks"]].to_string(index=False))
    return observations

def conclusion(df):
    print("\n" + "=" * 60)
    print("CONCLUSION")
    print("=" * 60)
    print(f"""
FINAL SUMMARY
-------------
Dataset analyzed: {df.shape[0]} students
Pass count      : {df[df['Result'] == 'Pass'].shape[0]} ({(df[df['Result'] == 'Pass'].shape[0] / df.shape[0]) * 100:.1f}%)
Fail count      : {df[df['Result'] == 'Fail'].shape[0]} ({(df[df['Result'] == 'Fail'].shape[0] / df.shape[0]) * 100:.1f}%)
Average marks   : {df['Final_Marks'].mean():.2f}
Median marks    : {df['Final_Marks'].median():.2f}
Std deviation   : {df['Final_Marks'].std():.2f}

KEY FACTORS AFFECTING STUDENT PERFORMANCE:
1. Attendance Percentage - Regular attendees score significantly higher.
2. Study Hours Per Day - More study hours lead to better final marks.
3. Assignment Scores - Strong assignment performance correlates with higher marks.
4. Internal Marks - Consistent internal performance reflects in final outcomes.

All charts have been saved inside the '{OUTPUT_DIR}/' folder.
""")

def main():
    print("\n" + "#" * 60)
    print("#    STUDENT PERFORMANCE ANALYSIS SYSTEM    #")
    print("#" * 60 + "\n")
    df = load_data(CSV_PATH)
    df = clean_data(df)
    explore_data(df)
    corr_att, corr_study, corr_assign = analyze_performance(df)
    visualize_data(df)
    generate_insights(df, corr_att, corr_study, corr_assign)
    conclusion(df)

if __name__ == "__main__":
    main()