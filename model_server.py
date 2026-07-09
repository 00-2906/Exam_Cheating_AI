"""
ExamShield AI — Local Proctoring Model Server
=============================================
Run with:  python model_server.py
Listens on: http://localhost:5000/predict
"""

from flask import Flask, request, jsonify
import joblib, numpy as np, pandas as pd

# ── Load your actual model bundle ─────────────────────────────
MODEL_PATH = r"C:\Users\hamna_u5hc2zx\hamna roject\C++ PROJECT\.vscode\Exam_Cheating_AI\models\model.pkl"

bundle    = joblib.load(MODEL_PATH)
model     = bundle['model']
THRESHOLD = bundle['threshold']
FEATURES  = bundle['features']

print(f"✅ Model loaded  |  threshold = {THRESHOLD}")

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

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        # ── Build input DataFrame from posted features ─────────
        input_data = pd.DataFrame([{
            'head_turns':          int(data.get('head_turns',           0)),
            'gaze_off_screen_sec': float(data.get('gaze_off_screen_sec', 0)),
            'tab_switch_count':    int(data.get('tab_switch_count',     0)),
            'window_focus_loss':   int(data.get('window_focus_loss',    0)),
            'keyboard_idle_sec':   float(data.get('keyboard_idle_sec',  0)),
            'copy_paste_events':   int(data.get('copy_paste_events',    0)),
            'phone_detected':      int(data.get('phone_detected',       0)),
            'multiple_faces':      int(data.get('multiple_faces',       0)),
        }])[FEATURES]

        # ── Clamp all values to valid training ranges ──────────
        for col, (lo, hi) in FIELD_RANGES.items():
            if col in input_data.columns:
                input_data[col] = input_data[col].clip(lo, hi)

        # ── Run actual model inference ─────────────────────────
        prob       = float(np.clip(model.predict_proba(input_data)[0][1], 0.0, 1.0))
        prediction = int(prob >= THRESHOLD)

        # ── Rule-based score (used for display confidence) ─────
        rule_score = 0
        ht   = int(data.get('head_turns',          0))
        gaze = float(data.get('gaze_off_screen_sec', 0))
        tab  = int(data.get('tab_switch_count',    0))
        wfl  = int(data.get('window_focus_loss',   0))
        cp   = int(data.get('copy_paste_events',   0))
        idle = float(data.get('keyboard_idle_sec', 0))
        ph   = int(data.get('phone_detected',      0))
        mf   = int(data.get('multiple_faces',      0))

        if   ht >= 6: rule_score += 3
        elif ht >= 3: rule_score += 2
        elif ht >= 1: rule_score += 1

        if   gaze >= 20: rule_score += 3
        elif gaze >= 10: rule_score += 2
        elif gaze >=  3: rule_score += 1

        if   tab >= 3: rule_score += 3
        elif tab >= 2: rule_score += 2
        elif tab >= 1: rule_score += 1

        if   wfl >= 3: rule_score += 3
        elif wfl >= 2: rule_score += 2
        elif wfl >= 1: rule_score += 1

        if   cp >= 4: rule_score += 3
        elif cp >= 2: rule_score += 2
        elif cp >= 1: rule_score += 1

        if   idle >= 120: rule_score += 3
        elif idle >=  60: rule_score += 2
        elif idle >=  20: rule_score += 1

        if ph == 1: rule_score += 3
        if mf == 1: rule_score += 3

        # ── Display confidence — always rule-based, never raw ML
        display_confidence = round(min(rule_score / 10.0, 1.0), 3)

        # ── Merge ML + rule score for final risk level ─────────
        effective_score = rule_score
        if   prob >= 0.7: effective_score = max(rule_score, 4)
        elif prob >= 0.4: effective_score = max(rule_score, 2)

        if   effective_score >= 4: risk_level = "DANGER"
        elif effective_score >= 2: risk_level = "CAUTIOUS"
        else:                      risk_level = "SAFE"

        return jsonify({
            "cheating":       bool(prediction == 1),
            "confidence":     display_confidence,  # shown in UI
            "ml_probability": round(prob, 3),      # for logging only
            "risk_level":     risk_level,
            "label":          "cheating" if prediction == 1 else "normal"
        })

    except Exception as e:
        return jsonify({
            "error":      str(e),
            "cheating":   False,
            "confidence": 0.0,
            "risk_level": "SAFE"
        }), 500


if __name__ == "__main__":
    print("🛡️  ExamShield Proctoring Model Server running on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)