# Employee Attrition Intelligence Dashboard

An interactive HR analytics dashboard that explains **why employees leave**, predicts **which employees are at risk**, and estimates **how much money a company saves** by reducing attrition.

Built with **Python, Pandas, Scikit-learn (Random Forest) and Streamlit** on the IBM HR Analytics dataset (1,470 employees, 35 attributes).

---

## Features

| Tab | What it does |
|---|---|
| **Overview** | KPI cards (headcount, attrition rate, avg income, avg tenure) and charts of attrition by department, job role, overtime, income and satisfaction vs work-life balance |
| **Predict & Explain** | Enter an employee's details and get an attrition probability, a Low / Medium / High risk level, a recommendation and the estimated replacement cost |
| **Insights & ROI** | Feature importance, data-backed policy recommendations and an interactive **Retention ROI Calculator** |

---

## Key Findings

- Overall attrition rate: **16.1%** (237 of 1,470 employees)
- Employees doing **overtime** leave at **30.5%**, versus **10.4%** for those who don't
- **Sales** has the highest department attrition, at **20.6%**
- Lower monthly income and low job satisfaction / work-life balance are strongly linked to leaving
- Attrition costs about **$9.2M per year**, assuming replacement costs 50% of annual salary. A 20% reduction would save about **$1.85M per year**.

---

## Model

- **Algorithm:** Random Forest Classifier (100 trees, `class_weight='balanced'` to handle the 84/16 class imbalance)
- **Preprocessing:** dropped constant or ID columns (`EmployeeCount`, `EmployeeNumber`, `Over18`, `StandardHours`); label-encoded categorical features
- **Split:** 80/20 stratified train-test split
- **Accuracy:** 83.7%

**Limitation:** recall on the "Attrition" class is only about 30%, because the dataset is imbalanced. Next steps would be SMOTE oversampling, tuning the decision threshold, and comparing against XGBoost or Logistic Regression.

---

## Screenshots

![Dashboard](chart1_dashboard.png)
![Heatmap](chart2_heatmap.png)
![Feature Importance](chart3_feature_importance.png)
![ROI](chart4_roi.png)

---

## Project Structure

```
├── dashboard.py        # Streamlit app (3 tabs)
├── attrition.py        # Standalone analysis: EDA charts, model training, ROI calculation
├── WA_Fn-UseC_-HR-Employee-Attrition.csv   # IBM HR dataset
└── chart*.png          # Generated charts
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

Then open http://localhost:8501.

To regenerate the static charts and print model metrics, run `python attrition.py`.
