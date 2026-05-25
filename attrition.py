import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── 0. LOAD DATA ──────────────────────────────────────────────────────────────
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
print("Dataset shape:", df.shape)
print("\nAttrition value counts:\n", df['Attrition'].value_counts())

# ── 1. BASIC PREPROCESSING ────────────────────────────────────────────────────
# Drop useless columns
df.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1, inplace=True)

# Encode target
df['Attrition_Binary'] = (df['Attrition'] == 'Yes').astype(int)

attrition_rate = df['Attrition_Binary'].mean() * 100
print(f"\nOverall Attrition Rate: {attrition_rate:.1f}%")

# ── 2. CHART 1 — Attrition Rate by Department ─────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Employee Attrition Analysis Dashboard', fontsize=16, fontweight='bold', y=1.01)

dept_attrition = df.groupby('Department')['Attrition_Binary'].mean() * 100
colors = ['#e74c3c' if v > 15 else '#2ecc71' for v in dept_attrition.values]
axes[0, 0].bar(dept_attrition.index, dept_attrition.values, color=colors, edgecolor='white')
axes[0, 0].set_title('Attrition Rate by Department (%)', fontweight='bold')
axes[0, 0].set_ylabel('Attrition Rate (%)')
axes[0, 0].set_xlabel('Department')
for i, v in enumerate(dept_attrition.values):
    axes[0, 0].text(i, v + 0.3, f'{v:.1f}%', ha='center', fontweight='bold')

# ── 3. CHART 2 — Attrition by Job Role ───────────────────────────────────────
role_attrition = df.groupby('JobRole')['Attrition_Binary'].mean() * 100
role_attrition = role_attrition.sort_values(ascending=True)
axes[0, 1].barh(role_attrition.index, role_attrition.values,
                color=['#e74c3c' if v > 15 else '#3498db' for v in role_attrition.values])
axes[0, 1].set_title('Attrition Rate by Job Role (%)', fontweight='bold')
axes[0, 1].set_xlabel('Attrition Rate (%)')
for i, v in enumerate(role_attrition.values):
    axes[0, 1].text(v + 0.3, i, f'{v:.1f}%', va='center', fontsize=8)

# ── 4. CHART 3 — Monthly Income Distribution ──────────────────────────────────
yes = df[df['Attrition'] == 'Yes']['MonthlyIncome']
no  = df[df['Attrition'] == 'No']['MonthlyIncome']
axes[1, 0].hist(no,  bins=30, alpha=0.6, color='#2ecc71', label='No Attrition')
axes[1, 0].hist(yes, bins=30, alpha=0.6, color='#e74c3c', label='Attrition')
axes[1, 0].set_title('Monthly Income Distribution by Attrition', fontweight='bold')
axes[1, 0].set_xlabel('Monthly Income ($)')
axes[1, 0].set_ylabel('Count')
axes[1, 0].legend()

# ── 5. CHART 4 — Attrition by OverTime ───────────────────────────────────────
ot_attrition = df.groupby('OverTime')['Attrition_Binary'].mean() * 100
axes[1, 1].bar(ot_attrition.index, ot_attrition.values,
               color=['#2ecc71', '#e74c3c'], edgecolor='white', width=0.4)
axes[1, 1].set_title('Attrition Rate by Overtime Status (%)', fontweight='bold')
axes[1, 1].set_ylabel('Attrition Rate (%)')
axes[1, 1].set_xlabel('Overtime')
for i, v in enumerate(ot_attrition.values):
    axes[1, 1].text(i, v + 0.3, f'{v:.1f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('chart1_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: chart1_dashboard.png")

# ── 6. CHART 5 — Satisfaction Heatmap ────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(10, 5))
pivot = df.pivot_table(values='Attrition_Binary',
                       index='JobSatisfaction',
                       columns='WorkLifeBalance',
                       aggfunc='mean') * 100
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn_r',
            ax=ax, linewidths=0.5,
            xticklabels=['Bad(1)', 'Good(2)', 'Better(3)', 'Best(4)'],
            yticklabels=['Low(1)', 'Medium(2)', 'High(3)', 'Very High(4)'])
ax.set_title('Attrition Rate (%) by Job Satisfaction vs Work-Life Balance', fontweight='bold')
ax.set_xlabel('Work-Life Balance')
ax.set_ylabel('Job Satisfaction')
plt.tight_layout()
plt.savefig('chart2_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: chart2_heatmap.png")

# ── 7. MODEL TRAINING ─────────────────────────────────────────────────────────
# Encode categoricals
df_model = df.copy()
le = LabelEncoder()
cat_cols = df_model.select_dtypes(include='object').columns.tolist()
cat_cols.remove('Attrition')
for col in cat_cols:
    df_model[col] = le.fit_transform(df_model[col])

X = df_model.drop(['Attrition', 'Attrition_Binary'], axis=1)
y = df_model['Attrition_Binary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                     random_state=42, stratify=y)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nRandom Forest Accuracy: {acc*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=['No Attrition', 'Attrition']))

# ── 8. CHART 6 — Feature Importance ──────────────────────────────────────────
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
fig3, ax3 = plt.subplots(figsize=(10, 6))
colors_fi = ['#e74c3c' if i < 3 else '#3498db' for i in range(len(feat_imp))]
feat_imp.plot(kind='barh', ax=ax3, color=colors_fi[::-1])
ax3.set_title('Top 10 Feature Importances (Random Forest)', fontweight='bold')
ax3.set_xlabel('Importance Score')
ax3.invert_yaxis()
plt.tight_layout()
plt.savefig('chart3_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: chart3_feature_importance.png")

# ── 9. NOVELTY — Retention ROI Calculator ────────────────────────────────────
print("\n" + "="*60)
print("RETENTION ROI CALCULATOR (Novelty Component)")
print("="*60)

total_employees   = len(df)
current_attritors = df['Attrition_Binary'].sum()
avg_salary        = df['MonthlyIncome'].mean() * 12        # annual
replacement_cost  = avg_salary * 0.50                      # 50% of annual salary (industry standard)
current_cost      = current_attritors * replacement_cost

print(f"Total Employees       : {total_employees}")
print(f"Current Attritors     : {current_attritors}")
print(f"Avg Annual Salary     : ${avg_salary:,.0f}")
print(f"Replacement Cost/Emp  : ${replacement_cost:,.0f}  (50% of salary)")
print(f"Total Attrition Cost  : ${current_cost:,.0f}")

# Savings at different reduction scenarios
print("\nROI Scenarios — If Attrition is Reduced By:")
for pct in [10, 20, 30]:
    saved = current_attritors * (pct / 100) * replacement_cost
    print(f"  {pct}% reduction → Save ${saved:,.0f} per year")

# CHART 7 — ROI Bar Chart
fig4, ax4 = plt.subplots(figsize=(8, 5))
reductions = [10, 20, 30, 40, 50]
savings = [current_attritors * (r/100) * replacement_cost for r in reductions]
bars = ax4.bar([f'{r}%' for r in reductions], [s/1e6 for s in savings],
               color=['#f39c12', '#e67e22', '#e74c3c', '#c0392b', '#922b21'],
               edgecolor='white')
ax4.set_title('Retention ROI — Estimated Annual Savings by Attrition Reduction', fontweight='bold')
ax4.set_xlabel('Attrition Reduction Target')
ax4.set_ylabel('Estimated Savings ($ Millions)')
for bar, s in zip(bars, savings):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'${s/1e6:.2f}M', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('chart4_roi.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: chart4_roi.png")

print("\n✅ ALL DONE! You have 4 chart images + model metrics above.")
print("Take screenshots of the charts and the printed output for your report.")