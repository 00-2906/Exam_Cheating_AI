# ==============================
# AI-Based Exam Cheating Detection
# train.py  —  Training Script with Multiple Models, SHAP + LIME
# ==============================

import pandas as pd
import numpy as np
import os
import shap
import lime
import lime.lime_tabular
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

# ─── 1. Paths ────────────────────────────────────────────────────────────────
DATA_PATH       = r"C:\Users\hamna_u5hc2zx\Downloads\Exam_Cheating_Data_Final (1).xlsx"
MODELS_DIR      = r"C:\Users\hamna_u5hc2zx\hamna roject\C++ PROJECT\.vscode\Exam_Cheating_AI\models"
MODEL_PATH      = os.path.join(MODELS_DIR, "model.pkl")
SCALER_PATH     = os.path.join(MODELS_DIR, "scaler.pkl")
SHAP_PATH       = os.path.join(MODELS_DIR, "shap_explainer.pkl")
LIME_DATA_PATH  = os.path.join(MODELS_DIR, "lime_train_data.pkl")   # save data NOT explainer
METRICS_PATH    = os.path.join(MODELS_DIR, "model_metrics.json")
os.makedirs(MODELS_DIR, exist_ok=True)

THRESHOLD = 0.45

FEATURE_COLS = [
    'head_turns', 'gaze_off_screen_sec', 'tab_switch_count',
    'window_focus_loss', 'keyboard_idle_sec',
    'copy_paste_events', 'phone_detected', 'multiple_faces',
]

# ─── 2. Load data ────────────────────────────────────────────────────────────
print("=" * 80)
print("LOADING DATA")
print("=" * 80)
df = pd.read_excel(DATA_PATH)
df = df.dropna(axis=1, how='all')

print("Columns:", df.columns.tolist())
print(f"\nClass distribution:\n{df['cheating_label'].value_counts()}\n")

X = df[FEATURE_COLS]
y = df['cheating_label']

# ─── 3. Train / test split ───────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} rows  |  Test: {len(X_test)} rows\n")

# ─── 4. Scale features ───────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLS)
X_test_scaled  = pd.DataFrame(scaler.transform(X_test),      columns=FEATURE_COLS)

# ─── 5. Train Multiple Models ────────────────────────────────────────────────
print("=" * 80)
print("TRAINING MULTIPLE MODELS")
print("=" * 80)

models      = {}
metrics_log = {}

print("\n[1/5] Training RandomForest...")
rf_model = RandomForestClassifier(
    n_estimators=300, max_depth=12, min_samples_leaf=10,
    class_weight='balanced', random_state=42, n_jobs=-1
)
rf_model.fit(X_train_scaled, y_train)
models['RandomForest'] = rf_model
print("OK RandomForest trained")

print("[2/5] Training GradientBoosting...")
gb_model = GradientBoostingClassifier(
    n_estimators=200, max_depth=7, learning_rate=0.1,
    subsample=0.8, random_state=42
)
gb_model.fit(X_train_scaled, y_train)
models['GradientBoosting'] = gb_model
print("OK GradientBoosting trained")

print("[3/5] Training AdaBoost...")
ada_model = AdaBoostClassifier(
    n_estimators=200, learning_rate=0.8, random_state=42
)
ada_model.fit(X_train_scaled, y_train)
models['AdaBoost'] = ada_model
print("OK AdaBoost trained")

print("[4/5] Training LogisticRegression...")
lr_model = LogisticRegression(
    max_iter=10000, class_weight='balanced', random_state=42, n_jobs=-1
)
lr_model.fit(X_train_scaled, y_train)
models['LogisticRegression'] = lr_model
print("OK LogisticRegression trained")

print("[5/5] Training SVM...")
svm_model = SVC(
    kernel='rbf', C=1.0, probability=True,
    class_weight='balanced', random_state=42
)
svm_model.fit(X_train_scaled, y_train)
models['SVM'] = svm_model
print("OK SVM trained")

# ─── 6. Evaluate All Models ──────────────────────────────────────────────────
print("\n" + "=" * 80)
print("EVALUATING MODELS")
print("=" * 80)

for model_name, model in models.items():
    print(f"\n{model_name}:")
    print("-" * 40)

    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob >= THRESHOLD).astype(int)

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    roc_auc   = roc_auc_score(y_test, y_prob)

    metrics_log[model_name] = {
        'accuracy':  float(accuracy),
        'precision': float(precision),
        'recall':    float(recall),
        'f1':        float(f1),
        'roc_auc':   float(roc_auc),
        'threshold': THRESHOLD,
    }

    print(f"Accuracy:  {accuracy*100:.2f}%")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-Score:  {f1:.3f}")
    print(f"ROC-AUC:   {roc_auc:.3f}")

# ─── 7. Select Best Model ────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("MODEL SELECTION")
print("=" * 80)

best_model_name = max(metrics_log.keys(), key=lambda k: metrics_log[k]['f1'])
best_model      = models[best_model_name]
best_metrics    = metrics_log[best_model_name]

print(f"\nBEST MODEL: {best_model_name}")
print(f"   F1-Score: {best_metrics['f1']:.3f}")
print(f"   Accuracy: {best_metrics['accuracy']*100:.2f}%")
print(f"   ROC-AUC:  {best_metrics['roc_auc']:.3f}")

# ─── 8. Calibrate best model ─────────────────────────────────────────────────
print("\n" + "=" * 80)
print("CALIBRATING BEST MODEL")
print("=" * 80)

calibrated_model = CalibratedClassifierCV(best_model, method='sigmoid', cv=5)
calibrated_model.fit(X_train_scaled, y_train)
print("OK Calibrated model trained\n")

y_prob_calibrated = calibrated_model.predict_proba(X_test_scaled)[:, 1]
y_pred_calibrated = (y_prob_calibrated >= THRESHOLD).astype(int)

print("FINAL CALIBRATED MODEL PERFORMANCE:")
print("-" * 40)
print(f"Threshold : {THRESHOLD}")
print(f"Accuracy  : {accuracy_score(y_test, y_pred_calibrated)*100:.2f}%")
print(f"Precision : {precision_score(y_test, y_pred_calibrated, zero_division=0):.3f}")
print(f"Recall    : {recall_score(y_test, y_pred_calibrated, zero_division=0):.3f}")
print(f"F1-Score  : {f1_score(y_test, y_pred_calibrated, zero_division=0):.3f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob_calibrated):.3f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred_calibrated, target_names=['No Cheat', 'Cheat']))

# ─── 9. SHAP Explainer ───────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("BUILDING SHAP EXPLAINER")
print("=" * 80)

shap_explainer = None
shap_cheat     = None

if best_model_name in ['RandomForest', 'GradientBoosting', 'AdaBoost']:
    print("Creating TreeExplainer (tree-based model)...")
    try:
        shap_explainer = shap.TreeExplainer(
            models[best_model_name],
            data=X_train_scaled,
            feature_perturbation='interventional'
        )
        print("OK TreeExplainer created\n")
    except Exception as e:
        print(f"WARNING TreeExplainer failed: {e}")
else:
    print(f"Skipping SHAP TreeExplainer for {best_model_name} (non-tree model)\n")

if shap_explainer:
    print("Computing SHAP values on test sample (first 50 samples)...")
    try:
        X_shap_sample = X_test_scaled.iloc[:min(50, len(X_test_scaled))]
        raw_shap = shap_explainer.shap_values(X_shap_sample)

        print(f"  raw shap type  : {type(raw_shap)}")
        if isinstance(raw_shap, np.ndarray):
            print(f"  raw shap shape : {raw_shap.shape}")
        elif isinstance(raw_shap, list):
            print(f"  raw shap is list of {len(raw_shap)} arrays")

        if isinstance(raw_shap, list):
            shap_cheat = np.array(raw_shap[1])
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            shap_cheat = raw_shap[1] if raw_shap.shape[0] == 2 else raw_shap[:, :, 1]
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 2:
            shap_cheat = raw_shap
        else:
            shap_cheat = np.array(raw_shap).reshape(len(X_shap_sample), -1)

        print(f"  shap_cheat shape: {shap_cheat.shape}")
        print(f"  computed on     : {len(X_shap_sample)} samples")
        print(f"\nSHAP value range: {shap_cheat.min():.4f} to {shap_cheat.max():.4f}")
        print("\nMean |SHAP| per feature (importance for cheating detection):")
        mean_shap = pd.Series(
            np.abs(shap_cheat).mean(axis=0), index=FEATURE_COLS
        ).sort_values(ascending=False)
        print(mean_shap.to_string())
        if mean_shap.max() < 0.01:
            print("\nWARNING: SHAP values near zero (may indicate weak features)")
        else:
            print("\nOK SHAP values look meaningful")

        print("\nSaving SHAP summary plot...")
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_cheat, X_shap_sample, feature_names=FEATURE_COLS,
                          show=False, plot_type='bar')
        plt.title(f"Feature Importance (SHAP) -- {best_model_name}")
        plt.tight_layout()
        shap_plot_path = os.path.join(MODELS_DIR, "shap_summary.png")
        plt.savefig(shap_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"SHAP summary plot -> {shap_plot_path}")

    except Exception as e:
        print(f"WARNING SHAP computation failed: {e}")
        import traceback
        traceback.print_exc()
        shap_explainer = None

# ─── 10. LIME Explainer ──────────────────────────────────────────────────────
# ROOT CAUSE OF ERROR:
#   LimeTabularExplainer stores lambda functions internally (in its discretizer).
#   Lambda functions cannot be pickled by joblib or pickle — this is a known
#   Python limitation and not a LIME bug.
#
# FIX:
#   Do NOT save the explainer object.
#   Instead save only the numpy training data array (always picklable).
#   predict.py rebuilds the explainer in <1 second from this saved array.
print("\n" + "=" * 80)
print("BUILDING LIME EXPLAINER")
print("=" * 80)

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data         = X_train_scaled.values,
    feature_names         = FEATURE_COLS,
    class_names           = ['No Cheat', 'Cheat'],
    mode                  = 'classification',
    discretize_continuous = True,
    random_state          = 42
)
print("OK LIME explainer created\n")

# Save training data only (NOT the explainer — it is not picklable)
joblib.dump(
    {
        'X_train_scaled': X_train_scaled.values,   # plain numpy array, always picklable
        'feature_names':  FEATURE_COLS,
        'class_names':    ['No Cheat', 'Cheat'],
    },
    LIME_DATA_PATH
)
print(f"SAVED lime_train_data.pkl -> {LIME_DATA_PATH}")
print("  (explainer rebuilt on demand from this data in predict.py)\n")

# Compute LIME on first 50 samples — same slice as SHAP for fair comparison
print("Computing LIME values on test sample (first 50 samples)...")
X_lime_sample       = X_test_scaled.iloc[:min(50, len(X_test_scaled))]
lime_weights_matrix = np.zeros((len(X_lime_sample), len(FEATURE_COLS)))

# Helper: predict_proba wrapper that accepts numpy arrays (suppresses feature-name warning)
def _predict_proba_np(X_np):
    return best_model.predict_proba(pd.DataFrame(X_np, columns=FEATURE_COLS))

# Helper: safely get LIME weights for label 1 (Cheat)
# top_labels=2 asks LIME to explain BOTH classes — label 1 is then always present
def _lime_weights_for_cheat(exp):
    available = list(exp.local_exp.keys())
    label = 1 if 1 in available else available[0]
    return dict(exp.as_list(label=label))

for i in range(len(X_lime_sample)):
    instance = X_lime_sample.values[i]
    exp = lime_explainer.explain_instance(
        instance,
        _predict_proba_np,
        num_features = len(FEATURE_COLS),
        top_labels   = 2          # always explain both classes so label 1 is guaranteed
    )
    weight_dict = _lime_weights_for_cheat(exp)
    for j, feat in enumerate(FEATURE_COLS):
        for cond_key, weight in weight_dict.items():
            if feat in cond_key:
                lime_weights_matrix[i, j] = weight
                break

print(f"  lime_weights shape: {lime_weights_matrix.shape}")
print(f"  computed on       : {len(X_lime_sample)} samples")

mean_lime = pd.Series(
    np.abs(lime_weights_matrix).mean(axis=0), index=FEATURE_COLS
).sort_values(ascending=False)

print(f"\nLIME weight range: {lime_weights_matrix.min():.4f} to {lime_weights_matrix.max():.4f}")
print("\nMean |LIME| per feature (importance for cheating detection):")
print(mean_lime.to_string())

if mean_lime.max() < 0.001:
    print("\nWARNING: LIME weights near zero (may indicate weak features)")
else:
    print("\nOK LIME weights look meaningful")

# Save LIME bar chart
print("\nSaving LIME summary plot...")
fig, ax = plt.subplots(figsize=(10, 6))
colors  = ['#ff4757' if v > 0 else '#2ed573' for v in mean_lime.values]
ax.barh(mean_lime.index[::-1], mean_lime.values[::-1], color=colors[::-1])
ax.set_xlabel("Mean |LIME Weight|")
ax.set_title(f"Feature Importance (LIME) -- {best_model_name}")
ax.axvline(0, color='gray', linewidth=0.8)
plt.tight_layout()
lime_plot_path = os.path.join(MODELS_DIR, "lime_summary.png")
plt.savefig(lime_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"LIME summary plot -> {lime_plot_path}")

# Save one detailed LIME explanation for a cheating sample
cheat_indices = np.where(y_test.values == 1)[0]
if len(cheat_indices) > 0:
    idx      = cheat_indices[0]
    instance = X_test_scaled.values[idx]
    exp = lime_explainer.explain_instance(
        instance, best_model.predict_proba,
        num_features=len(FEATURE_COLS), top_labels=1
    )
    fig_lime = exp.as_pyplot_figure()
    fig_lime.suptitle(f"LIME Detail -- Test Sample #{idx} (Cheating)", fontsize=11)
    lime_detail_path = os.path.join(MODELS_DIR, "lime_detail.png")
    fig_lime.savefig(lime_detail_path, dpi=150, bbox_inches='tight')
    plt.close(fig_lime)
    print(f"LIME detail plot -> {lime_detail_path}")

# ─── 11. ROC Curve ───────────────────────────────────────────────────────────
print("\nGenerating ROC curve...")
fpr, tpr, _ = roc_curve(y_test, y_prob_calibrated)
roc_auc_val = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, 'b-', label=f'Model (AUC = {roc_auc_val:.3f})')
plt.plot([0, 1], [0, 1], 'r--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'ROC Curve -- {best_model_name}')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
roc_path = os.path.join(MODELS_DIR, "roc_curve.png")
plt.savefig(roc_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"ROC curve -> {roc_path}")

# ─── 12. Calibration curve ───────────────────────────────────────────────────
print("Generating calibration curve...")
fraction_pos, mean_pred = calibration_curve(y_test, y_prob_calibrated, n_bins=5)
plt.figure(figsize=(8, 6))
plt.plot(mean_pred, fraction_pos, 's-', label='Model', linewidth=2, markersize=8)
plt.plot([0, 1], [0, 1], '--', label='Perfect calibration')
plt.xlabel('Mean Predicted Probability')
plt.ylabel('Fraction of Positives')
plt.title(f'Calibration Curve -- {best_model_name}')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
curve_path = os.path.join(MODELS_DIR, "calibration_curve.png")
plt.savefig(curve_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Calibration curve -> {curve_path}\n")

# ─── 13. Model Comparison ────────────────────────────────────────────────────
print("=" * 80)
print("SAVING ARTIFACTS")
print("=" * 80)

comparison_df  = pd.DataFrame(metrics_log).T.sort_values('f1', ascending=False)
comparison_csv = os.path.join(MODELS_DIR, "model_comparison.csv")
comparison_df.to_csv(comparison_csv)
print(f"Model comparison -> {comparison_csv}\n")
print(comparison_df.to_string())

final_metrics = {
    'best_model':         best_model_name,
    'training_timestamp': datetime.now().isoformat(),
    'train_size':         len(X_train),
    'test_size':          len(X_test),
    'threshold':          THRESHOLD,
    'feature_count':      len(FEATURE_COLS),
    'features':           FEATURE_COLS,
    'all_models':         metrics_log,
    'best_model_metrics': {
        'accuracy':  float(accuracy_score(y_test, y_pred_calibrated)),
        'precision': float(precision_score(y_test, y_pred_calibrated, zero_division=0)),
        'recall':    float(recall_score(y_test, y_pred_calibrated, zero_division=0)),
        'f1':        float(f1_score(y_test, y_pred_calibrated, zero_division=0)),
        'roc_auc':   float(roc_auc_score(y_test, y_prob_calibrated)),
    }
}
with open(METRICS_PATH, 'w') as f:
    json.dump(final_metrics, f, indent=2)
print(f"Metrics JSON -> {METRICS_PATH}")

# ─── 14. Save all artifacts ───────────────────────────────────────────────────
joblib.dump(
    {
        'model':      calibrated_model,
        'base_model': best_model,
        'model_name': best_model_name,
        'threshold':  THRESHOLD,
        'features':   FEATURE_COLS,
    },
    MODEL_PATH
)
joblib.dump(scaler, SCALER_PATH)
if shap_explainer:
    joblib.dump(shap_explainer, SHAP_PATH)

print(f"\nSAVED model.pkl           -> {MODEL_PATH}")
print(f"SAVED scaler.pkl          -> {SCALER_PATH}")
if shap_explainer:
    print(f"SAVED shap_explainer.pkl  -> {SHAP_PATH}")
print(f"SAVED lime_train_data.pkl -> {LIME_DATA_PATH}")

print("\n" + "=" * 80)
print("TRAINING COMPLETE -- BEST MODEL + SHAP + LIME SAVED")
print("=" * 80)
print(f"\nBest Model: {best_model_name}")
print(f"F1-Score:   {best_metrics['f1']:.3f}")
print(f"Saved to:   {MODEL_PATH}\n")