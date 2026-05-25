# 📚 Student Grade Predictor

A machine learning project that predicts students' final grades based on assignment scores, quiz performance, attendance, study hours, and midterm results using regression models.

## 📌 Features
- Generates a realistic synthetic dataset of 300 students
- Feature engineering: aggregate stats (avg, std per student), attendance tiers
- Trains and compares 3 regression models:
  - Linear Regression
  - Ridge Regression
  - Polynomial Regression (degree 2)
- Evaluates models with R², MAE, RMSE, and 5-fold cross-validation
- 6-panel analysis dashboard including:
  - Actual vs Predicted scatter plot
  - Model performance comparison
  - Feature importance (|coefficients|)
  - Grade distribution histogram
  - Residual analysis plot
  - Feature correlation heatmap
- Predicts the final grade for any new student profile

## 🛠 Tech Stack
- Python 3.8+
- Pandas — data manipulation
- NumPy — numerical computing
- Scikit-learn — regression models, preprocessing, evaluation
- Seaborn & Matplotlib — visualization

## 🚀 Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/student-grade-predictor.git
cd student-grade-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run
```bash
python grade_predictor.py
```

## 📊 Sample Output

```
📚 STUDENT GRADE PREDICTOR
===================================================
  Linear Regression      R²=0.9312  MAE=3.21  RMSE=4.18
  Ridge Regression       R²=0.9315  MAE=3.20  RMSE=4.17
  Polynomial (deg 2)     R²=0.9401  MAE=3.05  RMSE=3.96

  🏆 Best model: Polynomial (deg 2)  (R² = 0.9401)

🔮 DEMO PREDICTION
-------------------
  Attendance: 88%, Study Hours: 14/week
  Assignment avg: 78.4, Midterm: 72
  ➤  Predicted Final Grade: 76.3  (B)
```

## 📐 Model Details

| Model | Description |
|-------|-------------|
| Linear Regression | Baseline model, directly maps features to grade |
| Ridge Regression | L2-regularized linear model, reduces overfitting |
| Polynomial Regression | Captures non-linear interactions with degree-2 features |

## 📁 Project Structure
```
student-grade-predictor/
├── grade_predictor.py   # Main script
├── requirements.txt
└── README.md
```

## 📝 Abstract

This project develops a supervised machine learning system to predict students' final academic grades using multiple performance indicators. The dataset is synthetically generated to simulate realistic student behavior, incorporating five assignment scores, three quiz scores, attendance percentage, weekly study hours, and midterm exam results. Feature engineering is applied to derive aggregate statistics such as assignment average, quiz average (scaled), and performance consistency metrics. Three regression models are trained and evaluated: Linear Regression as a baseline, Ridge Regression for regularized predictions, and Polynomial Regression to capture non-linear relationships between features. Models are evaluated using R², Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and 5-fold cross-validation to ensure robustness. The best model achieves an R² above 0.93, demonstrating strong predictive capability. Visualizations include actual vs predicted plots, residual analysis, feature importance extraction, and a correlation matrix, providing educators with actionable insights into which factors most influence academic performance.

---
*Minor Project — AI/ML with Python Internship Program*
