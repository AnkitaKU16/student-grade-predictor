"""
Student Grade Predictor
-----------------------
Predicts final grades based on assignment scores, attendance,
quiz performance, and study hours using regression models.

Author: [Your Name]
Date: May 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PLOT STYLE
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "text.color":        "#e6edf3",
    "axes.labelcolor":   "#e6edf3",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "grid.color":        "#21262d",
    "axes.edgecolor":    "#30363d",
})

PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#ffa657"]


# ─────────────────────────────────────────────
# 1. DATA GENERATION
# ─────────────────────────────────────────────
def generate_student_data(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic student performance data.
    Features: assignment scores (5), quiz scores (3), attendance (%),
    study hours/week, midterm score → final grade.
    """
    rng = np.random.default_rng(seed)

    attendance     = rng.uniform(40, 100, n).round(1)
    study_hours    = np.clip(rng.normal(10, 4, n), 1, 30).round(1)

    # Assignments (0–100 each)
    assignments = {
        f"assignment_{i}": np.clip(
            rng.normal(70 + (attendance - 70) * 0.2 + study_hours * 0.5, 10, n),
            0, 100
        ).round(1)
        for i in range(1, 6)
    }

    # Quizzes (0–20 each)
    quizzes = {
        f"quiz_{i}": np.clip(
            rng.normal(14 + study_hours * 0.2, 3, n),
            0, 20
        ).round(1)
        for i in range(1, 4)
    }

    midterm = np.clip(
        rng.normal(65, 12, n)
        + (attendance - 70) * 0.15
        + study_hours * 0.8, 0, 100
    ).round(1)

    # Final grade — weighted formula + noise
    assignment_avg = np.mean(list(assignments.values()), axis=0)
    quiz_avg       = np.mean(list(quizzes.values()),     axis=0) * 5  # scale to 100
    final_grade    = (
        0.30 * assignment_avg
        + 0.20 * quiz_avg
        + 0.25 * midterm
        + 0.15 * (attendance * 0.85)
        + 0.10 * np.clip(study_hours * 3, 0, 100)
        + rng.normal(0, 4, n)
    )
    final_grade = np.clip(final_grade, 0, 100).round(1)

    df = pd.DataFrame({
        "student_id":   [f"STU{str(i).zfill(4)}" for i in range(1, n+1)],
        "attendance":   attendance,
        "study_hours":  study_hours,
        **assignments,
        **quizzes,
        "midterm_score": midterm,
        "final_grade":  final_grade,
    })

    # Grade letter
    df["grade_letter"] = pd.cut(
        df["final_grade"],
        bins=[0, 40, 50, 60, 70, 80, 90, 100],
        labels=["F", "D", "C-", "C", "B", "A-", "A"],
        right=True
    )
    return df


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create aggregate features from raw columns."""
    assign_cols = [c for c in df.columns if c.startswith("assignment_")]
    quiz_cols   = [c for c in df.columns if c.startswith("quiz_")]

    df["assignment_avg"]   = df[assign_cols].mean(axis=1).round(2)
    df["assignment_std"]   = df[assign_cols].std(axis=1).round(2)
    df["quiz_avg_scaled"]  = (df[quiz_cols].mean(axis=1) / 20 * 100).round(2)
    df["quiz_std"]         = df[quiz_cols].std(axis=1).round(2)
    df["attendance_tier"]  = pd.cut(df["attendance"],
                                    bins=[0, 60, 75, 85, 100],
                                    labels=[0, 1, 2, 3]).astype(int)
    return df


# ─────────────────────────────────────────────
# 3. MODEL TRAINING
# ─────────────────────────────────────────────
FEATURES = [
    "attendance", "study_hours",
    "assignment_avg", "assignment_std",
    "quiz_avg_scaled", "quiz_std",
    "midterm_score", "attendance_tier",
]

def train_models(df: pd.DataFrame):
    """Train multiple regression models and return results."""
    df = engineer_features(df.copy())
    X = df[FEATURES]
    y = df["final_grade"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LinearRegression()),
        ]),
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  Ridge(alpha=1.0)),
        ]),
        "Polynomial (deg 2)": Pipeline([
            ("scaler", StandardScaler()),
            ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
            ("model",  Ridge(alpha=5.0)),
        ]),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Cross-validation R²
        cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")

        results[name] = {
            "model":   model,
            "y_test":  y_test,
            "y_pred":  y_pred,
            "r2":      r2_score(y_test, y_pred),
            "mae":     mean_absolute_error(y_test, y_pred),
            "rmse":    np.sqrt(mean_squared_error(y_test, y_pred)),
            "cv_r2":   cv_scores.mean(),
            "cv_std":  cv_scores.std(),
        }
        print(f"  {name:22s}  R²={results[name]['r2']:.4f}  "
              f"MAE={results[name]['mae']:.2f}  "
              f"RMSE={results[name]['rmse']:.2f}  "
              f"CV-R²={results[name]['cv_r2']:.4f} ±{results[name]['cv_std']:.4f}")

    # Best model
    best_name = max(results, key=lambda k: results[k]["r2"])
    print(f"\n  🏆 Best model: {best_name}  (R² = {results[best_name]['r2']:.4f})\n")
    return results, best_name, X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# 4. FEATURE IMPORTANCE
# ─────────────────────────────────────────────
def get_feature_importance(results: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Extract coefficients from best linear model."""
    df = engineer_features(df.copy())
    X = df[FEATURES]
    y = df["final_grade"]

    lr = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lr.fit(X, y)
    coefs = lr.named_steps["model"].coef_

    importance = pd.DataFrame({
        "feature":    FEATURES,
        "importance": np.abs(coefs),
        "coefficient": coefs,
    }).sort_values("importance", ascending=False)
    return importance


# ─────────────────────────────────────────────
# 5. VISUALIZATIONS
# ─────────────────────────────────────────────
def plot_all(df: pd.DataFrame, results: dict, best_name: str):
    fig = plt.figure(figsize=(18, 14), facecolor="#0d1117")
    fig.suptitle("📚 Student Grade Predictor — Analysis Dashboard",
                 fontsize=18, color="#e6edf3", fontweight="bold", y=0.99)

    axes = [fig.add_subplot(3, 2, i) for i in range(1, 7)]

    # ── 1. Actual vs Predicted ────────────────
    ax = axes[0]
    best = results[best_name]
    ax.scatter(best["y_test"], best["y_pred"],
               alpha=0.6, color=PALETTE[0], edgecolors="none", s=40)
    lo = min(best["y_test"].min(), best["y_pred"].min()) - 2
    hi = max(best["y_test"].max(), best["y_pred"].max()) + 2
    ax.plot([lo, hi], [lo, hi], "--", color="#f78166", linewidth=1.5)
    ax.set_xlabel("Actual Grade")
    ax.set_ylabel("Predicted Grade")
    ax.set_title(f"🎯 Actual vs Predicted — {best_name}\n"
                 f"R²={best['r2']:.4f}  MAE={best['mae']:.2f}",
                 color="#e6edf3", fontsize=11)

    # ── 2. Model Comparison ───────────────────
    ax = axes[1]
    names  = list(results.keys())
    r2s    = [results[n]["r2"]  for n in names]
    maes   = [results[n]["mae"] for n in names]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w/2, r2s, w, label="R²",       color=PALETTE[1], alpha=0.85)
    b2 = ax.bar(x + w/2, [m/100 for m in maes], w, label="MAE/100", color=PALETTE[2], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    ax.set_title("📊 Model Comparison", color="#e6edf3", fontsize=11)
    ax.legend(framealpha=0.3, fontsize=8)
    for bar in b1: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                           f"{bar.get_height():.3f}", ha="center", fontsize=7, color="white")

    # ── 3. Feature Importance ─────────────────
    ax = axes[2]
    imp = get_feature_importance(results, df)
    colors = [PALETTE[1] if c >= 0 else PALETTE[2] for c in imp["coefficient"]]
    ax.barh(imp["feature"], imp["importance"], color=colors, alpha=0.85)
    ax.set_title("🔑 Feature Importance (|coefficient|)", color="#e6edf3", fontsize=11)
    ax.set_xlabel("Importance")
    ax.invert_yaxis()

    # ── 4. Grade Distribution ─────────────────
    ax = axes[3]
    df_eng = engineer_features(df.copy())
    ax.hist(df_eng["final_grade"], bins=20, color=PALETTE[3],
            edgecolor="#0d1117", alpha=0.85)
    ax.axvline(df_eng["final_grade"].mean(), color=PALETTE[2],
               linestyle="--", linewidth=1.5, label=f"Mean={df_eng['final_grade'].mean():.1f}")
    ax.set_title("📈 Final Grade Distribution", color="#e6edf3", fontsize=11)
    ax.set_xlabel("Final Grade")
    ax.set_ylabel("Count")
    ax.legend(framealpha=0.3)

    # ── 5. Residuals ──────────────────────────
    ax = axes[4]
    residuals = best["y_test"] - best["y_pred"]
    ax.scatter(best["y_pred"], residuals, alpha=0.6,
               color=PALETTE[4], edgecolors="none", s=35)
    ax.axhline(0, color="#f78166", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Predicted Grade")
    ax.set_ylabel("Residual")
    ax.set_title("🔍 Residual Plot", color="#e6edf3", fontsize=11)

    # ── 6. Correlation heatmap ────────────────
    ax = axes[5]
    df_eng = engineer_features(df.copy())
    cols_for_corr = ["attendance", "study_hours", "assignment_avg",
                     "quiz_avg_scaled", "midterm_score", "final_grade"]
    corr = df_eng[cols_for_corr].corr()
    short_names = ["Attend", "Study h", "Assign avg", "Quiz avg", "Midterm", "Final"]
    corr.columns = short_names
    corr.index   = short_names
    sns.heatmap(corr, ax=ax, cmap="RdYlGn", center=0, annot=True,
                fmt=".2f", square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.7}, annot_kws={"size": 8})
    ax.set_title("📐 Feature Correlation Matrix", color="#e6edf3", fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fname = "grade_predictor_dashboard.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"✅ Dashboard saved → {fname}")
    plt.show()


# ─────────────────────────────────────────────
# 6. PREDICT NEW STUDENT
# ─────────────────────────────────────────────
def predict_student(model, sample: dict) -> float:
    """Predict grade for a new student given their scores."""
    df_s = pd.DataFrame([sample])
    df_s = engineer_features(df_s)
    pred = model.predict(df_s[FEATURES])[0]
    return round(np.clip(pred, 0, 100), 2)


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*55)
    print("  📚 STUDENT GRADE PREDICTOR")
    print("="*55)

    # Generate & save data
    print("\n📦 Generating student dataset (300 students)...")
    df = generate_student_data(n=300)
    df.to_csv("student_data.csv", index=False)
    print(f"   Dataset shape: {df.shape}")
    print(f"   Saved to: student_data.csv")
    print(f"\n   Grade distribution:\n{df['grade_letter'].value_counts().sort_index().to_string()}")

    # Train
    print("\n🤖 Training regression models...\n")
    results, best_name, X_train, X_test, y_train, y_test = train_models(df)

    # Visualize
    print("📊 Generating dashboard...")
    plot_all(df, results, best_name)

    # Demo prediction
    print("\n🔮 DEMO PREDICTION")
    print("-" * 40)
    sample = {
        "attendance":     88.0,
        "study_hours":    14.0,
        "assignment_1":   78.0,
        "assignment_2":   82.0,
        "assignment_3":   75.0,
        "assignment_4":   80.0,
        "assignment_5":   77.0,
        "quiz_1":         15.0,
        "quiz_2":         14.0,
        "quiz_3":         16.0,
        "midterm_score":  72.0,
    }
    best_model = results[best_name]["model"]

    # Re-train on full data for demo
    df_eng = engineer_features(df.copy())
    X_full = df_eng[FEATURES]
    y_full = df_eng["final_grade"]
    best_model.fit(X_full, y_full)

    predicted = predict_student(best_model, sample)
    letter = "A" if predicted >= 90 else "A-" if predicted >= 80 else "B" if predicted >= 70 else "C" if predicted >= 60 else "D"
    print(f"   Student profile: Attendance={sample['attendance']}%, "
          f"Study Hours={sample['study_hours']}/week")
    print(f"   Assignment avg : {np.mean([sample[f'assignment_{i}'] for i in range(1,6)]):.1f}")
    print(f"   Midterm score  : {sample['midterm_score']}")
    print(f"\n   ➤  Predicted Final Grade : {predicted}  ({letter})")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
