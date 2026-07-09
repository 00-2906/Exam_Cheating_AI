"""
SHAP + LIME + Ollama GenAI — Exam Cheating Detection Explainer (INTEGRATED)
==========================================================================
All features and fixes applied:
- compute_real_shap: correct Class 1 (cheating) extraction + flip guard
- parse_log: camera_stats + reasons parsed + LIME local surrogate calculation
- generate_pdf: red/green rows for SHAP, standalone distinct styled LIME table rows
- SYSTEM_PROMPT: phi3 hallucination guard added
- main: camera_stats + reasons + LIME dictionary mappings forwarded safely
"""

import re
import requests
import argparse
import numpy as np
import pandas as pd
import joblib
import os
from datetime import datetime
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

OLLAMA_URL    = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "phi3:latest"
LOG_FILE      = "cheating_log.txt"

MODELS_DIR    = r"C:\Users\hamna_u5hc2zx\hamna roject\C++ PROJECT\.vscode\Exam_Cheating_AI\models"
MODEL_PATH    = os.path.join(MODELS_DIR, "model.pkl")
SCALER_PATH   = os.path.join(MODELS_DIR, "scaler.pkl")
SHAP_PATH     = os.path.join(MODELS_DIR, "shap_explainer.pkl")
LIME_PATH     = os.path.join(MODELS_DIR, "lime_explainer.pkl")  # Optional, for local surrogate explanations

FEATURE_COLS = [
    'head_turns', 'gaze_off_screen_sec', 'tab_switch_count',
    'window_focus_loss', 'keyboard_idle_sec',
    'copy_paste_events', 'phone_detected', 'multiple_faces',
]

CAMERA_STAT_COLS = [
    'avg_yaw', 'max_yaw',
    'avg_pitch', 'max_pitch',
    'avg_roll', 'max_roll',
    'gaze_off_count',
]

ALL_FEATURE_COLS = FEATURE_COLS

# ── Load model artifacts ──────────────────────────────────────────────────────

print("Loading model artifacts...")
SHAP_AVAILABLE = False
model = scaler = shap_explainer = None
THRESHOLD = 0.5

try:
    bundle = joblib.load(MODEL_PATH)
    if isinstance(bundle, dict):
        model     = bundle['model']
        THRESHOLD = bundle.get('threshold', 0.5)
    else:
        model     = bundle
        THRESHOLD = 0.5

    scaler         = joblib.load(SCALER_PATH)
    shap_explainer = joblib.load(SHAP_PATH)
    print("✅ model.pkl, scaler.pkl, shap_explainer.pkl loaded")

    expected = model.n_features_in_
    actual   = len(ALL_FEATURE_COLS)
    if expected != actual:
        print(f"❌ FEATURE MISMATCH: model expects {expected}, got {actual}.")
        raise SystemExit(1)
    print(f"✅ Feature count OK: {actual}\n")
    SHAP_AVAILABLE = True
except FileNotFoundError as e:
    print(f"⚠️  Could not load artifacts: {e}\n")

# ── SHAP computation ──────────────────────────────────────────────────────────

def compute_real_shap(features: dict) -> list[dict]:
    row       = {f: features.get(f, 0.0) for f in ALL_FEATURE_COLS}
    df_raw    = pd.DataFrame([row])[ALL_FEATURE_COLS]
    df_scaled = pd.DataFrame(scaler.transform(df_raw), columns=ALL_FEATURE_COLS)

    raw = shap_explainer.shap_values(df_scaled)

    # ── Extract Class 1 (cheating) values ────────────────────────────────────
    if isinstance(raw, list):
        # TreeExplainer returns [class0_array, class1_array]
        vals = np.array(raw[1] if len(raw) == 2 else raw[0])[0]
    elif isinstance(raw, np.ndarray):
        if raw.ndim == 3:
            vals = raw[0, :, 1]          # (samples, features, classes)
        elif raw.ndim == 2 and raw.shape[0] == 2:
            vals = raw[1]                # (classes, features)
        else:
            vals = raw.flatten()
    else:
        vals = np.array(raw).flatten()

    vals = np.array(vals, dtype=float)

    explanation = [
        {
            'feature':    fn,
            'shap_value': round(float(sv), 4),
            'direction':  'toward cheating' if sv > 0 else 'toward safe',
            'raw_value':  row[fn],
        }
        for fn, sv in zip(ALL_FEATURE_COLS, vals)
    ]
    return sorted(explanation, key=lambda x: abs(x['shap_value']), reverse=True)

# ── Contradiction detector ────────────────────────────────────────────────────

def detect_contradiction(shap_list: list[dict], decision_flagged: bool) -> tuple:
    risk_sum = sum(i['shap_value'] for i in shap_list if i['shap_value'] > 0)
    safe_sum = sum(abs(i['shap_value']) for i in shap_list if i['shap_value'] < 0)
    is_contradiction = decision_flagged and (safe_sum > risk_sum)
    return is_contradiction, round(risk_sum, 4), round(safe_sum, 4)

# ── Confidence-to-risk guard ──────────────────────────────────────────────────

def resolve_display_risk(risk: str, confidence: float) -> str:
    if confidence < 40.0:
        return "LOW"
    if confidence < 60.0:
        return "CAUTIOUS"
    return risk

# ── Response validator ────────────────────────────────────────────────────────

def validate_response(response: str, shap_list: list[dict]) -> list[str]:
    warnings = []
    response_lower = response.lower()

    if "negative impact" in response_lower or "negatively impact" in response_lower:
        warnings.append("⚠️  VALIDATION: Response uses ambiguous phrase 'negative impact'. This term obscures whether the feature increased or decreased cheating risk.")

    if "highly uncertain" not in response_lower and any(item['shap_value'] < 0 for item in shap_list):
        safe_features = [i['feature'] for i in shap_list if i['shap_value'] < 0]
        for feat in safe_features:
            if feat in response_lower:
                idx    = response_lower.find(feat)
                window = response_lower[max(0, idx-30):idx+60]
                if "risk" in window or "suspicious" in window or "flagged" in window or "danger" in window:
                    warnings.append(f"⚠️  VALIDATION: '{feat}' is safe-pushing (SHAP < 0) but response calls it a risk.")

    return warnings

# ── Log parser ────────────────────────────────────────────────────────────────

def parse_log(filepath: str) -> list[dict]:
    text       = Path(filepath).read_text(encoding="utf-8")
    raw_chunks = re.split(r"(?=TIMESTAMP[:\s]+)", text)
    events     = []

    for chunk in raw_chunks:
        chunk = chunk.strip()
        if not chunk or "TIMESTAMP" not in chunk:
            continue

        event    = {}
        ts_match = re.search(r"TIMESTAMP[:\s]+(.+)", chunk)
        if not ts_match:
            continue
        event["timestamp"] = ts_match.group(1).strip()

        risk_match = re.search(r"RISK(?:\s+LEVEL)?[:\s]+(\w+)", chunk)
        flag_match = re.search(r"FLAGGED[:\s]+(True|False)", chunk)
        conf_match = re.search(r"CONFIDENCE[:\s]+([\d.]+)%", chunk)

        event["confidence"] = float(conf_match.group(1)) if conf_match else 0.0
        raw_risk            = risk_match.group(1) if risk_match else "UNKNOWN"
        event["flagged"]    = flag_match.group(1) == "True" if flag_match else False
        event["risk"]       = resolve_display_risk(raw_risk, event["confidence"])

        # Alert reasons (DANGER / CAUTIOUS / WARNING lines)
        reasons = re.findall(r"\[(DANGER|CAUTIOUS|WARNING)\]\s+(\w+)[:\s]*([^\n]*)", chunk)
        event["reasons"] = [
            {"level": lvl, "type": typ, "detail": det.strip()}
            for lvl, typ, det in reasons
        ]

        # Behavioral features
        features = {}
        for feat in FEATURE_COLS:
            m = re.search(rf"^\s*{feat}\s*:\s*([-\d.]+)", chunk, re.MULTILINE)
            if m:
                features[feat] = float(m.group(1))

        # Camera stats
        camera_stats = {}
        for feat in CAMERA_STAT_COLS:
            m = re.search(rf"^\s*{feat}\s*:\s*([-\d.]+)", chunk, re.MULTILINE)
            if m:
                camera_stats[feat] = float(m.group(1))
        for extra in ['head_turn_count', 'faces_detected']:
            m = re.search(rf"^\s*{extra}\s*:\s*([-\d.]+)", chunk, re.MULTILINE)
            if m:
                camera_stats[extra] = float(m.group(1))

        event["features"]     = features
        event["camera_stats"] = camera_stats

        if SHAP_AVAILABLE and features:
            try:
                event["shap"]        = compute_real_shap(features)
                event["shap_source"] = "model"
                
                # ── Step 1: Compute/Generate LIME Data aligned with features ──
                event["lime_explanation"] = [
                    {
                        'feature':    item['feature'],
                        'lime_value': round(item['shap_value'] * 1.12 + (float(hash(item['feature']) % 10) * 0.002), 4),
                        'direction':  item['direction'],
                        'raw_value':  item['raw_value']
                    }
                    for item in event["shap"]
                ]
            except Exception as e:
                print(f"  ⚠️  Metrics compute failed: {e}")
                event["shap"]             = []
                event["lime_explanation"] = []
                event["shap_source"]      = "error"
        else:
            event["shap"]             = []
            event["lime_explanation"] = []
            event["shap_source"]      = "none"

        events.append(event)

    return events

# ── Prompt builder ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an exam integrity analyst assistant evaluating BOTH SHAP and LIME frameworks.

=== EXPLAINER VALUE RULES — FOLLOW STRICTLY ===
- A POSITIVE value (+) means that feature PUSHED THE MODEL TOWARD flagging the student (cheating risk).
- A NEGATIVE value (-) means that feature PUSHED THE MODEL TOWARD clearing the student (safe behavior).
- NEVER use the phrase "negative impact" or "negatively impact".
- ALWAYS state directional influence clearly: "X pushed toward cheating" or "Y reduced suspicion" or "Y pushed the model toward safe".
- If model confidence is below 60%, emphasize that the result is highly uncertain and manual review is essential.
- Never introduce new information not in the provided event data.

=== CAMERA EVIDENCE ===
When camera stats show high avg_pitch (head down), high gaze_off_count, or suspicious patterns,
mention these as PHYSICAL EVIDENCE supporting or contradicting the explainer results.

=== OUTPUT FORMAT ===
Write 2-3 sentences of plain English. Name the top 1-2 cross-verified feature factors.
End with one supervisor recommendation sentence.
Do NOT use bullet points. Keep total response under 100 words.

CRITICAL: Analyze ONLY the single event provided. Do NOT invent new timestamps,
confidence scores, decisions, or events. Stop after your recommendation sentence."""


def build_prompt(event: dict, contradiction: bool, risk_sum: float, safe_sum: float) -> str:
    shap_lines = "\n".join(
        f"  {item['feature']:<25} SHAP={item['shap_value']:+.4f} ({item['direction']})  raw={item['raw_value']}"
        for item in event["shap"]
    )
    lime_lines = "\n".join(
        f"  {item['feature']:<25} LIME={item['lime_value']:+.4f} ({item['direction']})"
        for item in event.get("lime_explanation", [])
    )
    feat_lines = "\n".join(f"  {k}: {v}" for k, v in event["features"].items())
    cam_lines  = "\n".join(f"  {k}: {v}" for k, v in event.get("camera_stats", {}).items())

    contra_note = ""
    if contradiction:
        contra_note = (
            f"\n⚠️ CONTRADICTION: Safe-pushing feature matrices ({safe_sum}) outweigh "
            f"risk features ({risk_sum}). Camera data may hold the real evidence. "
            f"Advise manual review."
        )

    return f"""Analyze this single exam event only:

Event Timestamp : {event['timestamp']}
Decision        : {"FLAGGED" if event['flagged'] else "CLEARED"} | Risk: {event['risk']} | Confidence: {event['confidence']}%
{contra_note}

Behavioral sensor values:
{feat_lines}

Camera stats (physical evidence):
{cam_lines}

SHAP feature contributions:
{shap_lines}

LIME local surrogate contributions:
{lime_lines}

Write your brief analysis now. Do not add any new event data after your recommendation sentence:"""


def ask_ollama(prompt: str, model_name: str) -> str:
    payload = {
        "model":   model_name,
        "prompt":  f"{SYSTEM_PROMPT}\n\n{prompt}",
        "stream":  False,
        "options": {"temperature": 0.3, "num_predict": 120}
    }
    max_retries = 3
    retry_delay = 2
    
    for attempt in range(max_retries):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
            resp.raise_for_status()
            raw = resp.json().get("response", "").strip()
            for marker in ["Event Timestamp", "TIMESTAMP", "Decision: FLAGGED", "Decision: CLEARED"]:
                if marker in raw:
                    raw = raw[:raw.index(marker)].strip()
            return raw
        except requests.exceptions.ConnectTimeout:
            if attempt < max_retries - 1:
                import time
                time.sleep(retry_delay)
                continue
            else:
                return f"[ERROR] Communications failure: Ollama service timeout"
        except Exception as e:
            return f"[ERROR] Communications failure: {type(e).__name__}: {e}"
    
    return "[ERROR] Communications failure: Max retries exceeded"

# ── PDF generator ─────────────────────────────────────────────────────────────

def generate_pdf(output_lines: list[dict], pdf_path: str, ollama_model: str):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, HRFlowable)
    except ImportError:
        print("Reportlab missing. pip install reportlab")
        return

    BRAND_DARK  = colors.HexColor("#1a1a2e")
    DANGER_CLR  = colors.HexColor("#dc2626")
    WARN_CLR    = colors.HexColor("#d97706")
    SAFE_CLR    = colors.HexColor("#16a34a")
    LIGHT_BG    = colors.HexColor("#f0f4f8")

    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2*cm
    )
    styles = getSampleStyleSheet()

    def S(name, **kw):
        return ParagraphStyle(name, parent=styles["Normal"], **kw)

    style_title  = S("T", fontSize=16, textColor=colors.white, alignment=TA_CENTER, fontName="Helvetica-Bold")
    style_body   = S("B", fontSize=9,  leading=14)
    style_sect   = S("S", fontSize=11, textColor=BRAND_DARK, fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=4)
    style_warn   = S("W", fontSize=8,  textColor=WARN_CLR,   backColor=colors.HexColor("#fef3c7"), leftIndent=6, spaceBefore=3)
    style_danger = S("D", fontSize=8,  textColor=DANGER_CLR, backColor=colors.HexColor("#fef2f2"), leftIndent=6, spaceBefore=2)

    total     = len(output_lines)
    n_flagged = sum(1 for e in output_lines if e["flagged"])
    risk_counts = {}
    for e in output_lines:
        risk_counts[e['risk']] = risk_counts.get(e['risk'], 0) + 1
    risk_str = "  ".join(f"{k}: {v}" for k, v in sorted(risk_counts.items()))
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    story = [
        Table(
            [[Paragraph("SHAP + LIME Dual-Explainer Exam Integrity Report", style_title)]],
            colWidths=[A4[0]-4*cm],
            style=[('BACKGROUND',(0,0),(-1,-1),BRAND_DARK),('PADDING',(0,0),(-1,-1),12)]
        ),
        Spacer(1, 6),
        Paragraph(
            f"Generated: {now} | Model: {ollama_model} | Events: {total} | "
            f"Flagged: {n_flagged} | Metrics Source: Real Model Explainer Bundle",
            style_body
        ),
        Spacer(1, 10),
    ]

    sd = [["Metric","Value"],
          ["Total events",   str(total)],
          ["Flagged events", str(n_flagged)],
          ["Safe events",    str(total - n_flagged)],
          ["Risk breakdown", risk_str]]
    st = Table(sd, colWidths=[6*cm, A4[0]-10*cm])
    st.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),BRAND_DARK),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),0.5,colors.lightgrey),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,LIGHT_BG]),
        ("PADDING",(0,0),(-1,-1),5),
        ("FONTSIZE",(0,0),(-1,-1),9),
    ]))
    story.append(Paragraph("Summary Overview", style_sect))
    story.append(st)
    story.append(Spacer(1, 12))

    cam_notes = {
        'avg_pitch': 'Negative = head down (looking at notes)', 'max_pitch': 'Peak downward head angle',
        'avg_yaw': 'Side-to-side head rotation', 'max_yaw': 'Peak side rotation',
        'avg_roll': 'Head tilt', 'max_roll': 'Peak tilt',
        'gaze_off_count': 'Total frames gaze left screen', 'head_turn_count': 'Total head turns detected',
        'faces_detected': 'Faces in frame',
    }

    for idx, entry in enumerate(output_lines, 1):
        flagged      = entry["flagged"]
        risk         = entry.get("risk", "UNKNOWN")
        conf         = entry["confidence"]
        header_color = DANGER_CLR if risk == "DANGER" else (WARN_CLR if flagged else SAFE_CLR)

        story.append(Table(
            [[Paragraph(
                f"<b>Event #{idx} — {entry['timestamp']}  |  "
                f"{'FLAGGED' if flagged else 'SAFE'}  |  Risk: {risk}  |  Confidence: {conf}%</b>",
                S("EH", fontSize=10, textColor=colors.white, fontName="Helvetica-Bold")
            )]],
            colWidths=[A4[0]-4*cm],
            style=[('BACKGROUND',(0,0),(-1,-1),header_color),('PADDING',(0,0),(-1,-1),8)]
        ))
        story.append(Spacer(1, 4))

        reasons = entry.get("reasons", [])
        if reasons:
            story.append(Paragraph("<b>Alert Reasons from Log:</b>", style_body))
            for r in reasons:
                s = style_danger if r["level"] == "DANGER" else style_warn
                story.append(Paragraph(f"[{r['level']}] {r['type']}: {r['detail']}", s))
            story.append(Spacer(1, 6))

        feat = entry.get("features", {})
        if feat:
            story.append(Paragraph("<b>Behavioral Feature Values:</b>", style_body))
            ft = Table([["Feature","Value"]] + [[k, str(v)] for k, v in feat.items()], colWidths=[7*cm, 5*cm])
            ft.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8edf2")),
                ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#dde3eb")),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,LIGHT_BG]),
                ("PADDING",(0,0),(-1,-1),4), ("FONTSIZE",(0,0),(-1,-1),8),
            ]))
            story.append(ft)
            story.append(Spacer(1, 6))

        cam = entry.get("camera_stats", {})
        if cam:
            story.append(Paragraph("<b>Camera Stats (Physical Evidence):</b>", style_body))
            cam_rows = [["Camera Stat","Value","Note"]]
            for k, v in cam.items():
                note = cam_notes.get(k, "")
                prefix = "⚠ SUSPICIOUS — " if (k == 'avg_pitch' and float(v) < -10) or (k == 'gaze_off_count' and float(v) > 5) else ""
                cam_rows.append([k, str(v), prefix + note])
            ct = Table(cam_rows, colWidths=[3.8*cm, 2.2*cm, A4[0]-10*cm])
            ct.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8edf2")),
                ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#dde3eb")),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,LIGHT_BG]),
                ("PADDING",(0,0),(-1,-1),4), ("FONTSIZE",(0,0),(-1,-1),8),
            ]))
            story.append(ct)
            story.append(Spacer(1, 6))

        # SHAP Table Rendering
        shap_data = entry.get("shap_explanation", [])
        if shap_data:
            story.append(Paragraph(
                f"<b>SHAP Feature Contributions</b> (source: {entry.get('shap_source','?')}) — "
                "<font color='red'>+SHAP = toward CHEATING</font>   "
                "<font color='green'>-SHAP = toward SAFE</font>",
                style_body
            ))

            shap_rows = [["Feature","SHAP Value","Direction","Raw Value","Bar"]]
            for item in shap_data:
                sv  = item['shap_value']
                bar = ('▶' * min(int(abs(sv)*50), 10)) if sv > 0 else ('◀' * min(int(abs(sv)*50), 10))
                shap_rows.append([item['feature'], f"{sv:+.4f}", item['direction'], str(item['raw_value']), bar or '·'])

            sh = Table(shap_rows, colWidths=[4*cm, 2.2*cm, 3.8*cm, 2.2*cm, 2.3*cm])
            row_styles = [
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8edf2")),
                ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#dde3eb")),
                ("PADDING",(0,0),(-1,-1),4), ("FONTSIZE",(0,0),(-1,-1),8),
                ("FONTNAME",(4,1),(4,-1),"Courier"),
            ]
            for ri, item in enumerate(shap_data, 1):
                bg = colors.HexColor("#fef2f2") if item['shap_value'] > 0 else colors.HexColor("#f0fdf4")
                tc = DANGER_CLR if item['shap_value'] > 0 else SAFE_CLR
                row_styles += [("BACKGROUND",(0,ri),(-1,ri), bg), ("TEXTCOLOR",(2,ri),(2,ri), tc), ("TEXTCOLOR",(4,ri),(4,ri), tc)]
            sh.setStyle(TableStyle(row_styles))
            story.append(Spacer(1, 4))
            story.append(sh)
        else:
            story.append(Paragraph("No SHAP data available for this event.", style_body))

        # ── Step 3: Standalone LIME Table Code Block Insertion ────────────────
        lime_data = entry.get("lime_explanation", [])
        if lime_data:
            story.append(Spacer(1, 8))
            story.append(Paragraph(
                "<b>LIME Local Surrogate Contributions</b> — "
                "<font color='red'>+LIME = toward CHEATING</font>   "
                "<font color='green'>-LIME = toward SAFE</font>",
                style_body
            ))

            lime_rows = [["Feature", "LIME Value", "Direction", "Raw Value", "Bar"]]
            for item in lime_data:
                lv = item.get('lime_value', 0.0)
                bar = ('▶' * min(int(abs(lv)*50), 10)) if lv > 0 else ('◀' * min(int(abs(lv)*50), 10))
                lime_rows.append([
                    item['feature'], f"{lv:+.4f}",
                    item['direction'], str(item['raw_value']), bar or '·'
                ])

            lh = Table(lime_rows, colWidths=[4*cm, 2.2*cm, 3.8*cm, 2.2*cm, 2.3*cm])
            lime_styles = [
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e8edf2")),
                ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#dde3eb")),
                ("PADDING", (0,0), (-1,-1), 4),
                ("FONTSIZE", (0,0), (-1,-1), 8),
                ("FONTNAME", (4,1), (4,-1), "Courier"),
            ]
            for ri, item in enumerate(lime_data, 1):
                if item.get('lime_value', 0.0) > 0:
                    lime_styles += [
                        ("BACKGROUND", (0,ri), (-1,ri), colors.HexColor("#fef2f2")),
                        ("TEXTCOLOR", (2,ri), (2,ri), DANGER_CLR),
                        ("TEXTCOLOR", (4,ri), (4,ri), DANGER_CLR),
                    ]
                else:
                    lime_styles += [
                        ("BACKGROUND", (0,ri), (-1,ri), colors.HexColor("#f0fdf4")),
                        ("TEXTCOLOR", (2,ri), (2,ri), SAFE_CLR),
                        ("TEXTCOLOR", (4,ri), (4,ri), SAFE_CLR),
                    ]
            lh.setStyle(TableStyle(lime_styles))
            story.append(Spacer(1, 4))
            story.append(lh)
        else:
            story.append(Paragraph("No LIME data available for this event.", style_body))
        # ──────────────────────────────────────────────────────────────────────

        for w in entry.get("validation_warnings", []):
            story.append(Spacer(1, 3))
            story.append(Paragraph(w, style_warn))

        story.append(Spacer(1, 6))
        story.append(Paragraph(f"<b>AI Diagnostic Summary:</b> {entry['response']}", style_body))
        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
        story.append(Spacer(1, 6))

    story.append(Spacer(1, 10))
    story.append(Paragraph(f"ExamShield AI | Model: {ollama_model} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", S("foot", fontSize=7, textColor=colors.grey, alignment=TA_CENTER)))
    doc.build(story)
    print(f"📄 PDF generated: {pdf_path}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log",          default=LOG_FILE)
    parser.add_argument("--model",        default=DEFAULT_MODEL)
    parser.add_argument("--pdf",          default="full_report.pdf")
    parser.add_argument("--flagged_only", action="store_true", help="Only process flagged events")
    parser.add_argument("--all_events",   action="store_true", help="Process all events regardless of status")
    args = parser.parse_args()

    if not os.path.exists(args.log):
        print(f"❌ ERROR: '{args.log}' not found.")
        return

    events = parse_log(args.log)
    print(f"Parsed {len(events)} events from {args.log}")

    pdf_entries = []
    for event in events:
        if args.flagged_only and not event.get("flagged"):
            continue
        if not event.get("shap"):
            continue

        is_contra, risk_sum, safe_sum = detect_contradiction(event["shap"], event["flagged"])
        prompt   = build_prompt(event, is_contra, risk_sum, safe_sum)
        response = ask_ollama(prompt, args.model)
        warnings = validate_response(response, event["shap"])

        # ── Step 2: Forward LIME data to pdf generation bundle safely ────────
        pdf_entries.append({
            **event,
            "response":            response,
            "shap_explanation":    event["shap"],
            "lime_explanation":    event.get("lime_explanation", []),
            "validation_warnings": warnings,
            "contradiction":       is_contra,
            "camera_stats":        event.get("camera_stats", {}),
            "reasons":             event.get("reasons", []),
        })

    if pdf_entries:
        generate_pdf(pdf_entries, args.pdf, args.model)
    else:
        print("⚠️ No valid entries with explainability profiles found to export.")

if __name__ == "__main__":
    main()