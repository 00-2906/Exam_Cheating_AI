# ==============================
# AI-Based Exam Cheating Detection
# predict.py  —  Prediction with SHAP + LIME
# ==============================

import pandas as pd
import numpy as np
import joblib
import os
import lime
import lime.lime_tabular

# ─── 1. Paths ────────────────────────────────────────────────────────────────
MODELS_DIR     = r"C:\Users\hamna_u5hc2zx\hamna roject\C++ PROJECT\.vscode\Exam_Cheating_AI\models"
MODEL_PATH     = os.path.join(MODELS_DIR, "model.pkl")
SCALER_PATH    = os.path.join(MODELS_DIR, "scaler.pkl")
SHAP_PATH      = os.path.join(MODELS_DIR, "shap_explainer.pkl")
LIME_DATA_PATH = os.path.join(MODELS_DIR, "lime_train_data.pkl")   # data, not explainer

# ─── 2. Load model + scaler + SHAP ───────────────────────────────────────────
bundle     = joblib.load(MODEL_PATH)
model      = bundle['model']
base_model = bundle.get('base_model', model)
model_name = bundle.get('model_name', 'Model')
THRESHOLD  = bundle['threshold']
FEATURES   = bundle['features']

scaler = joblib.load(SCALER_PATH)

shap_explainer = None
if os.path.exists(SHAP_PATH):
    try:
        shap_explainer = joblib.load(SHAP_PATH)
        print(f"OK SHAP explainer loaded")
    except Exception as e:
        print(f"WARNING SHAP load failed: {e}")
else:
    print("WARNING shap_explainer.pkl not found -- SHAP will be skipped")

# ─── 3. Rebuild LIME explainer from saved training data ──────────────────────
# WHY: LimeTabularExplainer cannot be pickled (contains lambda functions).
# FIX: train.py saves the training data array; we rebuild the explainer here.
#      Rebuilding takes less than 1 second and is identical to what train.py used.
lime_explainer = None
if os.path.exists(LIME_DATA_PATH):
    try:
        lime_data = joblib.load(LIME_DATA_PATH)
        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data         = lime_data['X_train_scaled'],   # same array as training
            feature_names         = lime_data['feature_names'],
            class_names           = lime_data['class_names'],
            mode                  = 'classification',
            discretize_continuous = True,
            random_state          = 42                             # same seed as training
        )
        print(f"OK LIME explainer rebuilt from lime_train_data.pkl")
    except Exception as e:
        print(f"WARNING LIME rebuild failed: {e}")
else:
    print("WARNING lime_train_data.pkl not found -- LIME will be skipped")

print(f"OK Model loaded  [{model_name}] | threshold = {THRESHOLD}")
print(f"OK Scaler loaded\n")

# ─── 4. Valid input ranges ───────────────────────────────────────────────────
FIELD_RANGES = {
    'head_turns':          (0, 8),
    'gaze_off_screen_sec': (0, 69),
    'tab_switch_count':    (0, 8),
    'window_focus_loss':   (0, 3),
    'keyboard_idle_sec':   (0, 59),
    'copy_paste_events':   (0, 5),
    'phone_detected':      (0, 1),
    'multiple_faces':      (0, 1),
}

def get_validated_input(prompt, field):
    lo, hi = FIELD_RANGES[field]
    raw = int(input(f"  {prompt} [{lo}-{hi}]: "))
    if raw < lo or raw > hi:
        clamped = max(lo, min(hi, raw))
        print(f"  WARNING {raw} is out of range [{lo}-{hi}]. Clamped to {clamped}.")
        return clamped
    return raw

# ─── 5. SHAP explanation function ────────────────────────────────────────────
def get_shap_explanation(input_df_scaled):
    """
    Takes a scaled 1-row DataFrame.
    Returns a list of dicts sorted by absolute SHAP value (most important first).
    Explains WHY the model flagged or cleared this student.
    """
    raw = shap_explainer.shap_values(input_df_scaled)

    if isinstance(raw, list) and len(raw) == 2:
        vals = raw[1][0]
    elif isinstance(raw, np.ndarray) and raw.ndim == 2:
        vals = raw[0]
    else:
        vals = np.array(raw).flatten()

    explanation = [
        {
            'feature':    fn,
            'shap_value': round(float(sv), 4),
            'direction':  'toward cheating' if sv > 0 else 'toward safe',
            'raw_value':  float(input_df_scaled[fn].iloc[0]),
        }
        for fn, sv in zip(FEATURES, vals)
    ]
    return sorted(explanation, key=lambda x: abs(x['shap_value']), reverse=True)

# ─── 6. Print SHAP explanation ────────────────────────────────────────────────
def print_shap_explanation(explanation, prob):
    print("\n  -- Explainable AI -- SHAP ------------------------------------------")
    print(f"  {'Feature':<25} {'SHAP Value':>10}  {'Bar':<22} Direction")
    print(f"  {'-'*25} {'-'*10}  {'-'*22} {'-'*16}")

    for item in explanation:
        sv      = item['shap_value']
        bar_len = min(int(abs(sv) * 60), 20)
        if sv > 0:
            bar       = '>' * bar_len
            color_tag = '[CHEAT]'
        else:
            bar       = '<' * bar_len
            color_tag = '[SAFE] '
        bar = bar if bar else '.'
        print(f"  {item['feature']:<25} {sv:>+10.4f}  {bar:<22} {color_tag} {item['direction']}")

    top    = explanation[0]
    second = explanation[1] if len(explanation) > 1 else None
    print(f"\n  Top reason   : {top['feature']} ({top['direction']}, SHAP={top['shap_value']:+.4f})")
    if second and abs(second['shap_value']) > 0.001:
        print(f"  Second reason: {second['feature']} ({second['direction']}, SHAP={second['shap_value']:+.4f})")

    if all(abs(item['shap_value']) < 0.005 for item in explanation):
        print("\n  WARNING: All SHAP values near zero -- model may not be learning.")
    print("  " + "-" * 65)

# ─── 7. LIME explanation function ────────────────────────────────────────────
# Mirrors get_shap_explanation exactly -- same input, same output shape
def get_lime_explanation(input_df_scaled):
    """
    Takes a scaled 1-row DataFrame.
    Returns a list of dicts sorted by absolute LIME weight (most important first).
    Explains WHY the model flagged or cleared this student (local approximation).
    """
    instance    = input_df_scaled.values[0]
    exp         = lime_explainer.explain_instance(
        instance,
        base_model.predict_proba,        # uncalibrated base for LIME
        num_features = len(FEATURES),
        top_labels   = 1
    )
    weight_dict = dict(exp.as_list(label=1))

    explanation = []
    for fn in FEATURES:
        weight = 0.0
        # LIME keys are condition strings like "head_turns > 2.00"
        # match by checking if the feature name appears in the condition string
        for cond_key, w in weight_dict.items():
            if fn in cond_key:
                weight = w
                break
        explanation.append({
            'feature':     fn,
            'lime_weight': round(float(weight), 4),
            'direction':   'toward cheating' if weight > 0 else 'toward safe',
            'raw_value':   float(input_df_scaled[fn].iloc[0]),
        })

    return sorted(explanation, key=lambda x: abs(x['lime_weight']), reverse=True)

# ─── 8. Print LIME explanation ────────────────────────────────────────────────
# Mirrors print_shap_explanation exactly -- same layout, same symbols
def print_lime_explanation(explanation, prob):
    print("\n  -- Explainable AI -- LIME ------------------------------------------")
    print(f"  {'Feature':<25} {'LIME Weight':>11}  {'Bar':<22} Direction")
    print(f"  {'-'*25} {'-'*11}  {'-'*22} {'-'*16}")

    for item in explanation:
        lw      = item['lime_weight']
        bar_len = min(int(abs(lw) * 60), 20)
        if lw > 0:
            bar       = '>' * bar_len
            color_tag = '[CHEAT]'
        else:
            bar       = '<' * bar_len
            color_tag = '[SAFE] '
        bar = bar if bar else '.'
        print(f"  {item['feature']:<25} {lw:>+11.4f}  {bar:<22} {color_tag} {item['direction']}")

    top    = explanation[0]
    second = explanation[1] if len(explanation) > 1 else None
    print(f"\n  Top reason   : {top['feature']} ({top['direction']}, LIME={top['lime_weight']:+.4f})")
    if second and abs(second['lime_weight']) > 0.001:
        print(f"  Second reason: {second['feature']} ({second['direction']}, LIME={second['lime_weight']:+.4f})")

    if all(abs(item['lime_weight']) < 0.005 for item in explanation):
        print("\n  WARNING: All LIME weights near zero -- model may not be learning.")
    print("  " + "-" * 65)

# ─── 9. Collect student inputs ───────────────────────────────────────────────
num     = int(input("Enter number of students to predict: "))
results = []

for student_num in range(1, num + 1):
    print(f"\n{'='*55}")
    print(f"  Student {student_num}")
    print(f"{'='*55}")

    head_turns          = get_validated_input("Head turns",                  'head_turns')
    gaze_off_screen_sec = get_validated_input("Gaze off screen (sec)",       'gaze_off_screen_sec')
    tab_switch_count    = get_validated_input("Tab switches",                'tab_switch_count')
    window_focus_loss   = get_validated_input("Window focus loss",           'window_focus_loss')
    keyboard_idle_sec   = get_validated_input("Keyboard idle (sec)",         'keyboard_idle_sec')
    copy_paste_events   = get_validated_input("Copy/paste actions",          'copy_paste_events')
    phone_detected      = get_validated_input("Phone detected (0=No 1=Yes)", 'phone_detected')
    multiple_faces      = get_validated_input("Multiple faces (0=No 1=Yes)", 'multiple_faces')

    # ─── 10. Build raw DataFrame ─────────────────────────────────────────────
    input_raw = pd.DataFrame([{
        'head_turns':          head_turns,
        'gaze_off_screen_sec': gaze_off_screen_sec,
        'tab_switch_count':    tab_switch_count,
        'window_focus_loss':   window_focus_loss,
        'keyboard_idle_sec':   keyboard_idle_sec,
        'copy_paste_events':   copy_paste_events,
        'phone_detected':      phone_detected,
        'multiple_faces':      multiple_faces,
    }])[FEATURES]

    # ─── 11. Scale ───────────────────────────────────────────────────────────
    input_scaled = pd.DataFrame(
        scaler.transform(input_raw),
        columns=FEATURES
    )

    # ─── 12. Predict ─────────────────────────────────────────────────────────
    prob       = model.predict_proba(input_scaled)[0][1]
    prediction = int(prob >= THRESHOLD)
    verdict    = "CHEATING DETECTED" if prediction == 1 else "No cheating detected"

    print(f"\n  Probability : {prob:.3f}")
    print(f"  Result      : {verdict}")

    # ─── 13. SHAP Explanation ────────────────────────────────────────────────
    if shap_explainer:
        shap_exp        = get_shap_explanation(input_scaled)
        print_shap_explanation(shap_exp, prob)
        top_shap_reason = f"{shap_exp[0]['feature']} ({shap_exp[0]['shap_value']:+.4f})"
    else:
        print("\n  -- SHAP not available (run train.py first) --")
        shap_exp        = []
        top_shap_reason = "N/A"

    # ─── 14. LIME Explanation ────────────────────────────────────────────────
    # Placed directly after SHAP -- mirrors its exact structure
    if lime_explainer:
        lime_exp        = get_lime_explanation(input_scaled)
        print_lime_explanation(lime_exp, prob)
        top_lime_reason = f"{lime_exp[0]['feature']} ({lime_exp[0]['lime_weight']:+.4f})"
    else:
        print("\n  -- LIME not available (run train.py first) --")
        lime_exp        = []
        top_lime_reason = "N/A"

    results.append({
        'Student':         student_num,
        'Probability':     round(prob, 3),
        'Prediction':      prediction,
        'Verdict':         verdict,
        'Top SHAP reason': top_shap_reason,
        'Top LIME reason': top_lime_reason,   # new column beside SHAP
    })

# ─── 15. Summary table ───────────────────────────────────────────────────────
print(f"\n{'='*80}")
print("SUMMARY")
print(f"{'='*80}")
print(pd.DataFrame(results).to_string(index=False))