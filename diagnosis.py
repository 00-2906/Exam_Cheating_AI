# ==============================
# AI-Based Exam Cheating Detection
# diagnose_dataset.py  —  Run this to check your dataset health
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = r"C:\Users\hamna_u5hc2zx\Downloads\Exam_Cheating_Data.xlsx"

FEATURE_COLS = [
    'head_turns', 'gaze_off_screen_sec', 'tab_switch_count',
    'window_focus_loss', 'keyboard_idle_sec',
    'copy_paste_events', 'phone_detected', 'multiple_faces',
]

df = pd.read_excel(DATA_PATH)
df = df.dropna(axis=1, how='all')

print("=" * 55)
print("1. DATASET SIZE")
print("=" * 55)
print(f"   Total rows    : {len(df)}")
print(f"   Total columns : {len(df.columns)}")
if len(df) < 500:
    print("   ⚠️  WARNING: Less than 500 rows — probabilities will be unreliable.")
elif len(df) < 1000:
    print("   ⚠️  CAUTION: Less than 1000 rows — borderline cases may be inaccurate.")
else:
    print("   ✅ Dataset size looks OK.")

print()
print("=" * 55)
print("2. CLASS BALANCE  (cheating_label)")
print("=" * 55)
counts = df['cheating_label'].value_counts()
total  = len(df)
for label, count in counts.items():
    pct = count / total * 100
    bar = "█" * int(pct / 2)
    flag = "⚠️  IMBALANCED" if pct < 20 or pct > 80 else "✅"
    print(f"   Class {label}: {count:>5} rows ({pct:5.1f}%)  {bar}  {flag}")

print()
print("=" * 55)
print("3. FEATURE VALUE RANGES  (expected vs actual)")
print("=" * 55)
EXPECTED = {
    'head_turns':          (0, 10),
    'gaze_off_screen_sec': (0, 300),
    'tab_switch_count':    (0, 10),
    'window_focus_loss':   (0, 3),
    'keyboard_idle_sec':   (0, 300),
    'mouse_idle_sec':      (0, 300),
    'copy_paste_events':   (0, 10),
    'phone_detected':      (0, 1),
    'multiple_faces':      (0, 1),
}
for col in FEATURE_COLS:
    lo, hi     = EXPECTED[col]
    actual_min = df[col].min()
    actual_max = df[col].max()
    out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
    flag = f"⚠️  {out_of_range} rows OUT OF RANGE" if out_of_range > 0 else "✅"
    print(f"   {col:<25} expected [{lo:>3}–{hi:>3}]  actual [{actual_min:>6.1f}–{actual_max:>6.1f}]  {flag}")

print()
print("=" * 55)
print("4. MISSING VALUES")
print("=" * 55)
missing = df[FEATURE_COLS].isnull().sum()
if missing.sum() == 0:
    print("   ✅ No missing values found.")
else:
    for col, cnt in missing[missing > 0].items():
        print(f"   ⚠️  {col}: {cnt} missing values")

print()
print("=" * 55)
print("5. FEATURE CORRELATION  (values > 0.9 = redundant)")
print("=" * 55)
corr = df[FEATURE_COLS].corr()
found = False
for i in range(len(FEATURE_COLS)):
    for j in range(i + 1, len(FEATURE_COLS)):
        c = corr.iloc[i, j]
        if abs(c) > 0.9:
            print(f"   ⚠️  {FEATURE_COLS[i]}  ↔  {FEATURE_COLS[j]}  corr={c:.2f}  (nearly identical — consider removing one)")
            found = True
if not found:
    print("   ✅ No highly correlated feature pairs found.")

print()
print("=" * 55)
print("6. BORDERLINE EXAMPLES  (prob ≈ 0.4–0.6 in training data)")
print("=" * 55)
# Estimate: rows where feature values are moderate (not extreme)
numeric_cols = [c for c in FEATURE_COLS if c not in ('phone_detected', 'multiple_faces')]
norm = (df[numeric_cols] - df[numeric_cols].min()) / (df[numeric_cols].max() - df[numeric_cols].min() + 1e-9)
df['avg_intensity'] = norm.mean(axis=1)
borderline = df[(df['avg_intensity'] > 0.3) & (df['avg_intensity'] < 0.7)]
pct_border  = len(borderline) / len(df) * 100
flag = "⚠️  Very few borderline examples — model may be overconfident" if pct_border < 15 else "✅"
print(f"   Borderline rows: {len(borderline)} ({pct_border:.1f}% of dataset)  {flag}")
print("\n7. FEATURE DISTRIBUTIONS PER CLASS")
print("=" * 55)
print(df.groupby('cheating_label')[FEATURE_COLS].describe().round(2).to_string())

# ─── Save plots ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Class distribution
counts.plot(kind='bar', ax=axes[0], color=['#3B8BD4', '#E8593C'], edgecolor='none')
axes[0].set_title('Class distribution')
axes[0].set_xlabel('cheating_label')
axes[0].set_ylabel('count')
axes[0].tick_params(axis='x', rotation=0)

# Feature correlation heatmap
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            ax=axes[1], linewidths=0.5, cbar_kws={'shrink': 0.8})
axes[1].set_title('Feature correlation matrix')

plt.tight_layout()
out = r"C:\Users\hamna_u5hc2zx\hamna roject\C++ PROJECT\.vscode\Exam_Cheating_AI\models\dataset_diagnosis.png"
plt.savefig(out, dpi=120)
print(f"\n📊 Diagnosis plot saved → {out}")
print("\n✅ Diagnosis complete. Fix any ⚠️  warnings before retraining.")