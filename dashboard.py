import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Attrition Intelligence Dashboard",
    page_icon="📊",
    layout="wide"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Syne', sans-serif !important;
    }
    .main { background-color: #0f1117; }

    .kpi-card {
        background: linear-gradient(135deg, #1e2130, #252a3d);
        border: 1px solid #2e3350;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px 0;
    }
    .kpi-value {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        color: #f0c040;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #8892b0;
        margin-top: 4px;
    }
    .risk-high {
        background: linear-gradient(135deg, #3d1515, #5c1f1f);
        border: 2px solid #e74c3c;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
    }
    .risk-low {
        background: linear-gradient(135deg, #0d2e1a, #1a4d2e);
        border: 2px solid #2ecc71;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
    }
    .risk-medium {
        background: linear-gradient(135deg, #2e2a0d, #4d430d);
        border: 2px solid #f39c12;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
    }
    .risk-label {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
    }
    .insight-card {
        background: #1a1f2e;
        border-left: 4px solid #f0c040;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 10px 0;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD & TRAIN MODEL (cached) ───────────────────────────────────────────────
@st.cache_resource
def load_and_train():
    df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
    df.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1, inplace=True)
    df['Attrition_Binary'] = (df['Attrition'] == 'Yes').astype(int)

    df_model = df.copy()
    le_dict = {}
    cat_cols = df_model.select_dtypes(include='object').columns.tolist()
    cat_cols.remove('Attrition')
    for col in cat_cols:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])
        le_dict[col] = le

    X = df_model.drop(['Attrition', 'Attrition_Binary'], axis=1)
    y = df_model['Attrition_Binary']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                         random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)
    return df, rf, le_dict, X.columns.tolist()

df, model, le_dict, feature_cols = load_and_train()

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 30px 0 10px 0;'>
    <h1 style='font-size:2.8rem; color:#f0c040; margin:0;'>📊 Employee Attrition Intelligence</h1>
    <p style='color:#8892b0; font-size:1.1rem; margin-top:8px;'>
        Predict · Explain · Retain — Powered by Random Forest & ROI Analytics
    </p>
</div>
<hr style='border:1px solid #2e3350; margin-bottom:20px;'>
""", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🏠  Overview", "🔮  Predict & Explain", "💡  Insights & ROI"])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Portfolio Overview")

    # KPI Row
    total = len(df)
    attritors = df['Attrition_Binary'].sum()
    rate = df['Attrition_Binary'].mean() * 100
    avg_income = df['MonthlyIncome'].mean()
    avg_tenure = df['YearsAtCompany'].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value">{total}</div>
            <div class="kpi-label">Total Employees</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value">{attritors}</div>
            <div class="kpi-label">Employees Left</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value">{rate:.1f}%</div>
            <div class="kpi-label">Attrition Rate</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value">${avg_income:,.0f}</div>
            <div class="kpi-label">Avg Monthly Income</div></div>""", unsafe_allow_html=True)
    with c5:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value">{avg_tenure:.1f} yrs</div>
            <div class="kpi-label">Avg Tenure</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row 1
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Attrition Rate by Department")
        dept = df.groupby('Department')['Attrition_Binary'].mean() * 100
        fig, ax = plt.subplots(figsize=(6, 3.5), facecolor='#1a1f2e')
        ax.set_facecolor('#1a1f2e')
        colors = ['#e74c3c' if v > 15 else '#2ecc71' for v in dept.values]
        bars = ax.bar(dept.index, dept.values, color=colors, edgecolor='#0f1117', linewidth=1.5)
        for bar, v in zip(bars, dept.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{v:.1f}%', ha='center', color='white', fontweight='bold', fontsize=10)
        ax.set_ylabel('Attrition Rate (%)', color='#8892b0')
        ax.tick_params(colors='#8892b0')
        ax.spines[:].set_color('#2e3350')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### Attrition Rate by Overtime")
        ot = df.groupby('OverTime')['Attrition_Binary'].mean() * 100
        fig, ax = plt.subplots(figsize=(6, 3.5), facecolor='#1a1f2e')
        ax.set_facecolor('#1a1f2e')
        colors = ['#2ecc71', '#e74c3c']
        bars = ax.bar(ot.index, ot.values, color=colors, width=0.4, edgecolor='#0f1117')
        for bar, v in zip(bars, ot.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{v:.1f}%', ha='center', color='white', fontweight='bold', fontsize=12)
        ax.set_ylabel('Attrition Rate (%)', color='#8892b0')
        ax.tick_params(colors='#8892b0')
        ax.spines[:].set_color('#2e3350')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Charts Row 2
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### Monthly Income by Attrition Status")
        fig, ax = plt.subplots(figsize=(6, 3.5), facecolor='#1a1f2e')
        ax.set_facecolor('#1a1f2e')
        ax.hist(df[df['Attrition']=='No']['MonthlyIncome'], bins=30,
                alpha=0.7, color='#2ecc71', label='No Attrition')
        ax.hist(df[df['Attrition']=='Yes']['MonthlyIncome'], bins=30,
                alpha=0.7, color='#e74c3c', label='Attrition')
        ax.set_xlabel('Monthly Income ($)', color='#8892b0')
        ax.set_ylabel('Count', color='#8892b0')
        ax.tick_params(colors='#8892b0')
        ax.spines[:].set_color('#2e3350')
        ax.legend(facecolor='#1a1f2e', labelcolor='white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        st.markdown("#### Satisfaction vs Work-Life Balance Heatmap")
        fig, ax = plt.subplots(figsize=(6, 3.5), facecolor='#1a1f2e')
        ax.set_facecolor('#1a1f2e')
        pivot = df.pivot_table(values='Attrition_Binary',
                               index='JobSatisfaction',
                               columns='WorkLifeBalance',
                               aggfunc='mean') * 100
        sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn_r', ax=ax,
                    linewidths=0.5,
                    xticklabels=['Bad','Good','Better','Best'],
                    yticklabels=['Low','Med','High','V.High'])
        ax.set_xlabel('Work-Life Balance', color='#8892b0')
        ax.set_ylabel('Job Satisfaction', color='#8892b0')
        ax.tick_params(colors='#8892b0')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Job Role Chart
    st.markdown("#### Attrition Rate by Job Role")
    role = df.groupby('JobRole')['Attrition_Binary'].mean() * 100
    role = role.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 4), facecolor='#1a1f2e')
    ax.set_facecolor('#1a1f2e')
    colors = ['#e74c3c' if v > 15 else '#3498db' for v in role.values]
    ax.barh(role.index, role.values, color=colors, edgecolor='#0f1117')
    for i, v in enumerate(role.values):
        ax.text(v + 0.3, i, f'{v:.1f}%', va='center', color='white', fontsize=9)
    ax.set_xlabel('Attrition Rate (%)', color='#8892b0')
    ax.tick_params(colors='#8892b0')
    ax.spines[:].set_color('#2e3350')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — PREDICT & EXPLAIN
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🔮 Individual Employee Attrition Predictor")
    st.markdown("Fill in the employee details below to get an attrition risk assessment.")

    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age", 18, 60, 35)
            monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
            job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4],
                                            format_func=lambda x: {1:"Low",2:"Medium",3:"High",4:"Very High"}[x])
            overtime = st.selectbox("Overtime", ["No", "Yes"])
            years_at_company = st.slider("Years at Company", 0, 40, 5)

        with col2:
            department = st.selectbox("Department", ["Human Resources", "Research & Development", "Sales"])
            job_role = st.selectbox("Job Role", sorted(df['JobRole'].unique()))
            education = st.selectbox("Education Level", [1,2,3,4,5],
                                     format_func=lambda x: {1:"Below College",2:"College",3:"Bachelor",4:"Master",5:"Doctor"}[x])
            work_life_balance = st.selectbox("Work-Life Balance", [1,2,3,4],
                                             format_func=lambda x: {1:"Bad",2:"Good",3:"Better",4:"Best"}[x])
            num_companies = st.slider("Num Companies Worked", 0, 9, 2)

        with col3:
            distance_home = st.slider("Distance from Home (km)", 1, 29, 10)
            total_working_years = st.slider("Total Working Years", 0, 40, 10)
            training_times = st.slider("Training Times Last Year", 0, 6, 2)
            years_in_role = st.slider("Years in Current Role", 0, 18, 3)
            environment_satisfaction = st.selectbox("Environment Satisfaction", [1,2,3,4],
                                                    format_func=lambda x: {1:"Low",2:"Medium",3:"High",4:"Very High"}[x])

        submitted = st.form_submit_button("🔍 Predict Attrition Risk", use_container_width=True)

    if submitted:
        # Build input matching training features
        sample = pd.DataFrame([{
            'Age': age,
            'BusinessTravel': 'Travel_Rarely',
            'DailyRate': 800,
            'Department': department,
            'DistanceFromHome': distance_home,
            'Education': education,
            'EducationField': 'Life Sciences',
            'EnvironmentSatisfaction': environment_satisfaction,
            'Gender': 'Male',
            'HourlyRate': 66,
            'JobInvolvement': 3,
            'JobLevel': 2,
            'JobRole': job_role,
            'JobSatisfaction': job_satisfaction,
            'MaritalStatus': 'Single',
            'MonthlyIncome': monthly_income,
            'MonthlyRate': 14000,
            'NumCompaniesWorked': num_companies,
            'OverTime': overtime,
            'PercentSalaryHike': 14,
            'PerformanceRating': 3,
            'RelationshipSatisfaction': 3,
            'StockOptionLevel': 1,
            'TotalWorkingYears': total_working_years,
            'TrainingTimesLastYear': training_times,
            'WorkLifeBalance': work_life_balance,
            'YearsAtCompany': years_at_company,
            'YearsInCurrentRole': years_in_role,
            'YearsSinceLastPromotion': 2,
            'YearsWithCurrManager': 3,
        }])

        # Encode categoricals
        for col in sample.select_dtypes(include='object').columns:
            if col in le_dict:
                try:
                    sample[col] = le_dict[col].transform(sample[col])
                except:
                    sample[col] = 0

        # Ensure column order matches training
        sample = sample[feature_cols]

        prob = model.predict_proba(sample)[0][1]
        pct = prob * 100

        st.markdown("<br>", unsafe_allow_html=True)

        # Risk badge
        if pct >= 60:
            risk_class = "risk-high"
            risk_label = "🔴 HIGH RISK"
            risk_color = "#e74c3c"
            advice = "Immediate intervention recommended. Schedule 1-on-1 retention conversation."
        elif pct >= 25:
            risk_class = "risk-medium"
            risk_label = "🟡 MEDIUM RISK"
            risk_color = "#f39c12"
            advice = "Monitor closely. Consider workload review and career development discussion."
        else:
            risk_class = "risk-low"
            risk_label = "🟢 LOW RISK"
            risk_color = "#2ecc71"
            advice = "Employee appears stable. Continue current engagement practices."

        col_r1, col_r2 = st.columns([1, 2])

        with col_r1:
            st.markdown(f"""
            <div class="{risk_class}">
                <div class="risk-label" style="color:{risk_color}">{risk_label}</div>
                <div style="font-size:3rem; font-weight:800; color:white; margin:10px 0">{pct:.1f}%</div>
                <div style="color:#ccc; font-size:0.9rem">Attrition Probability</div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="insight-card" style="margin-top:16px">
                <b style="color:#f0c040">💬 Recommendation</b><br>
                <span style="color:#ccc">{advice}</span>
            </div>
            """, unsafe_allow_html=True)

        with col_r2:
            st.markdown("#### Key Risk Factors for This Employee")
            # Feature importance as proxy for explanation
            importances = model.feature_importances_
            feat_series = pd.Series(importances, index=feature_cols).sort_values(ascending=False).head(8)

            fig, ax = plt.subplots(figsize=(7, 4), facecolor='#1a1f2e')
            ax.set_facecolor('#1a1f2e')
            colors = ['#e74c3c' if i < 4 else '#2ecc71' for i in range(len(feat_series))]
            feat_series[::-1].plot(kind='barh', ax=ax, color=colors[::-1])
            ax.set_title('Top Factors Influencing Attrition Risk', color='white', fontweight='bold')
            ax.set_xlabel('Importance Score', color='#8892b0')
            ax.tick_params(colors='#8892b0')
            ax.spines[:].set_color('#2e3350')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # ROI for this employee
        replacement_cost = monthly_income * 12 * 0.5
        st.markdown(f"""
        <div class="insight-card">
            <b style="color:#f0c040">💰 Financial Impact</b><br>
            <span style="color:#ccc">
            If this employee leaves, estimated replacement cost:
            <b style="color:white">${replacement_cost:,.0f}</b>
            (50% of annual salary of ${monthly_income*12:,.0f})
            </span>
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — INSIGHTS & ROI
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 💡 Global Insights & Retention ROI Calculator")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Top 10 Feature Importances")
        feat_imp = pd.Series(model.feature_importances_, index=feature_cols)\
                     .sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(6, 5), facecolor='#1a1f2e')
        ax.set_facecolor('#1a1f2e')
        colors = ['#e74c3c' if i < 3 else '#3498db' for i in range(len(feat_imp))]
        feat_imp[::-1].plot(kind='barh', ax=ax, color=colors[::-1])
        ax.set_xlabel('Importance Score', color='#8892b0')
        ax.tick_params(colors='#8892b0')
        ax.spines[:].set_color('#2e3350')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### 📋 Evidence-Based Policy Recommendations")
        recommendations = [
            ("💰 Income Review", "Employees earning below $3,000/month show 2.5x higher attrition. Implement salary benchmarking annually."),
            ("⏰ Overtime Policy", "Overtime workers leave at 30.5% vs 10.4%. Cap mandatory overtime and compensate fairly."),
            ("🎯 Sales Department", "Sales has highest attrition at 20.6%. Introduce performance bonuses and clearer career paths."),
            ("📈 Career Growth", "Low job involvement strongly predicts attrition. Create individual development plans for all staff."),
            ("🏠 Work-Life Balance", "Employees rating WLB as 'Bad' show significantly higher exit rates. Introduce flexible working policies."),
        ]
        for title, desc in recommendations:
            st.markdown(f"""
            <div class="insight-card">
                <b style="color:#f0c040">{title}</b><br>
                <span style="color:#ccc; font-size:0.9rem">{desc}</span>
            </div>
            """, unsafe_allow_html=True)

    # ROI Calculator
    st.markdown("---")
    st.markdown("### 🧮 Retention ROI Calculator (Novelty Feature)")
    st.markdown("Adjust the sliders to see how much your organisation could save by reducing attrition.")

    rc1, rc2 = st.columns(2)
    with rc1:
        avg_salary_input = st.slider("Average Annual Salary ($)", 30000, 150000, 78000, step=1000)
        reduction_target = st.slider("Target Attrition Reduction (%)", 5, 50, 20, step=5)
    with rc2:
        replacement_pct = st.slider("Replacement Cost (% of salary)", 20, 100, 50, step=5)
        employee_count  = st.slider("Total Employees", 100, 5000, 1470, step=50)

    current_rate    = 0.161
    current_attr    = int(employee_count * current_rate)
    replacement_c   = avg_salary_input * (replacement_pct / 100)
    current_cost    = current_attr * replacement_c
    saved_employees = int(current_attr * (reduction_target / 100))
    savings         = saved_employees * replacement_c

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value">{current_attr}</div>
            <div class="kpi-label">Current Attritors/Year</div></div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value">${current_cost/1e6:.2f}M</div>
            <div class="kpi-label">Current Annual Cost</div></div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value">{saved_employees}</div>
            <div class="kpi-label">Employees Retained</div></div>""", unsafe_allow_html=True)
    with m4:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-value" style="color:#2ecc71">${savings/1e6:.2f}M</div>
            <div class="kpi-label">Estimated Annual Savings</div></div>""", unsafe_allow_html=True)

    # ROI Chart
    reductions = list(range(5, 55, 5))
    savings_list = [int(current_attr * (r/100)) * replacement_c for r in reductions]
    fig, ax = plt.subplots(figsize=(10, 4), facecolor='#1a1f2e')
    ax.set_facecolor('#1a1f2e')
    ax.fill_between(reductions, [s/1e6 for s in savings_list], alpha=0.3, color='#2ecc71')
    ax.plot(reductions, [s/1e6 for s in savings_list], color='#2ecc71', linewidth=2.5, marker='o')
    ax.axvline(x=reduction_target, color='#f0c040', linestyle='--', linewidth=1.5,
               label=f'Your target: {reduction_target}%')
    ax.set_xlabel('Attrition Reduction Target (%)', color='#8892b0')
    ax.set_ylabel('Estimated Savings ($ Millions)', color='#8892b0')
    ax.set_title('Retention ROI Curve', color='white', fontweight='bold')
    ax.tick_params(colors='#8892b0')
    ax.spines[:].set_color('#2e3350')
    ax.legend(facecolor='#1a1f2e', labelcolor='white')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<hr style='border:1px solid #2e3350; margin-top:40px;'>
<div style='text-align:center; color:#8892b0; font-size:0.85rem; padding:10px 0'>
    Employee Attrition Intelligence Dashboard · Built with Streamlit & Random Forest ·
    IBM HR Analytics Dataset · Ramaiah Institute of Technology 2025–26
</div>
""", unsafe_allow_html=True)