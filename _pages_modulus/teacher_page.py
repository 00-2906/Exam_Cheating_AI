import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from firebase_admin import firestore
from _pages_modulus import style
import pandas as pd
import random, string
import plotly.express as px
import json, subprocess, tempfile, pathlib
import io
import re
from collections import Counter
from datetime import datetime
 

def _gen_code(n=6):
    return ''.join(random.choices(string.ascii_uppercase + string.digits, k=n))

def _parse_cheating_log(log_text: str) -> tuple[list[dict], dict]:
    """
    Parse the raw cheating_log.txt string.
    """
    evaluations = []
    
    # Split by TIMESTAMP to keep the whole snapshot intact
    chunks = log_text.split("TIMESTAMP:")
    
    for chunk in chunks[1:]:
        chunk = "TIMESTAMP:" + chunk
 
        ev = {
            "timestamp":        "",
            "risk":             "UNKNOWN",
            "flagged":          False,
            "confidence":       0.0,
            "reasons":          [],
            "features":         {},
            "camera_stats":     {},
            "shap_explanation": [],
            "lime_explanation": [],
        }
 
        # ── Timestamp ────────────────────────────────────────
        ts_m = re.search(r"TIMESTAMP:\s*(.+)", chunk)
        if ts_m:
            ev["timestamp"] = ts_m.group(1).strip()
 
        # ── Risk level ───────────────────────────────────────
        risk_m = re.search(r"RISK:\s*(\w+)", chunk)
        if risk_m:
            ev["risk"] = risk_m.group(1).strip()
 
        # ── Flagged ──────────────────────────────────────────
        flag_m = re.search(r"FLAGGED:\s*(\w+)", chunk)
        if flag_m:
            ev["flagged"] = flag_m.group(1).strip().lower() == "true"
 
        # ── Confidence ───────────────────────────────────────
        conf_m = re.search(r"CONFIDENCE:\s*([\d.]+)%", chunk)
        if conf_m:
            ev["confidence"] = float(conf_m.group(1))
 
        # ── Reasons ──────────────────────────────────────────
        reasons = re.findall(r"\[(DANGER|CAUTIOUS|WARNING)\]\s+\w+:\s+(.+)", chunk)
        ev["reasons"] = [f"[{sev}] {msg.strip()}" for sev, msg in reasons]
 
        # ── Features block ───────────────────────────────────
        feat_section = re.search(r"FEATURES:(.*?)CAMERA STATS:", chunk, re.DOTALL)
        if feat_section:
            for line in feat_section.group(1).splitlines():
                m = re.search(r"(\w+):\s+([\d.]+)", line)
                if m:
                    ev["features"][m.group(1)] = float(m.group(2))
 
        # ── Camera stats block ───────────────────────────────
        cam_section = re.search(r"CAMERA STATS:(.*?)(?:SHAP|LIME|={10,}|$)", chunk, re.DOTALL)
        if cam_section:
            for line in cam_section.group(1).splitlines():
                m = re.search(r"(\w+):\s+([-\d.]+)", line)
                if m:
                    ev["camera_stats"][m.group(1)] = float(m.group(2))

        # ── SHAP block ───────────────────────────────────────
        shap_section = re.search(r"SHAP feature contributions:(.*?)(?:LIME feature contributions:|={10,}|$)", chunk, re.DOTALL)
        if shap_section:
            for line in shap_section.group(1).splitlines():
                m = re.search(r"(\S+)\s+([+-][\d.]+)\s+.*\((.+?)\)", line)
                if m:
                    ev["shap_explanation"].append({
                        "feature":    m.group(1),
                        "shap_value": float(m.group(2)),
                        "direction":  m.group(3).strip(),
                    })

        # ── LIME block ───────────────────────────────────────
        lime_section = re.search(r"LIME feature contributions:(.*?)(?:={10,}|$)", chunk, re.DOTALL)
        if lime_section:
            for line in lime_section.group(1).splitlines():
                m = re.search(r"(.+?)\s{2,}([+-][\d.]+)\s+.*\((.+?)\)", line)
                if m:
                    ev["lime_explanation"].append({
                        "feature":     m.group(1).strip(),
                        "lime_weight": float(m.group(2)),
                        "direction":   m.group(3).strip(),
                    })

        if ev["timestamp"]:
            evaluations.append(ev)
 
    # ── Build overall verdict ─────────────────────────────────
    total      = len(evaluations)
    flagged    = sum(1 for e in evaluations if e["flagged"])
    safe       = sum(1 for e in evaluations if e["risk"] == "SAFE")
    danger     = sum(1 for e in evaluations if e["risk"] == "DANGER")
    cautious   = sum(1 for e in evaluations if e["risk"] == "CAUTIOUS")
 
    all_reasons = []
    for e in evaluations:
        for r in e["reasons"]:
            km = re.search(r"\]\s+(\w+):", r)
            if km:
                all_reasons.append(km.group(1))
    top_reasons = Counter(all_reasons).most_common(5)
 
    flag_ratio = flagged / total if total else 0
 
    if danger >= 3 or flag_ratio >= 0.6:
        final_verdict = "HIGH RISK"
        verdict_color = "red"
    elif flagged >= 2 or flag_ratio >= 0.3:
        final_verdict = "SUSPICIOUS"
        verdict_color = "orange"
    else:
        final_verdict = "CLEAN"
        verdict_color = "green"
 
    verdict = {
        "total_snapshots": total,
        "flagged_count":   flagged,
        "safe_count":      safe,
        "danger_count":    danger,
        "cautious_count":  cautious,
        "top_reasons":     top_reasons,
        "final_verdict":   final_verdict,
        "verdict_color":   verdict_color,
    }
 
    return evaluations, verdict
 

# ─────────────────────────────────────────────────────────────────────────────
# REPORT GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
def _generate_proctoring_report(attempt_data: dict) -> bytes | None:
    """
    Build a .docx proctoring report from attempt_data with integrated Camera Evidence.
 
    attempt_data keys used:
        student_name, exam_title, subject, score, total, flags,
        time_spent, submitted_at,
        cheating_log   <-- raw text of cheating_log.txt
        evaluations    <-- fallback list if no log text
        q_results      <-- list of per-question dicts
    """
    try:
        import streamlit as st
    except ImportError:
        st = None
 
    def _err(msg):
        if st:
            st.error(msg)
        else:
            print("ERROR:", msg)
 
    try:
        from docx import Document
        from docx.shared import Pt, RGBColor, Inches, Cm
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement
    except ImportError:
        _err("python-docx not installed. Run: pip install python-docx")
        return None
 
    # ── Parse log ────────────────────────────────────────────
    log_text = attempt_data.get("cheating_log", "")
    if log_text:
        evaluations, verdict = _parse_cheating_log(log_text)
    else:
        evaluations = attempt_data.get("evaluations", [])
        verdict = {
            "total_snapshots": len(evaluations),
            "flagged_count":   attempt_data.get("flags", 0),
            "safe_count":      0,
            "danger_count":    0,
            "cautious_count":  0,
            "top_reasons":     [],
            "final_verdict":   "HIGH RISK" if attempt_data.get("flags", 0) >= 3 else
                               "SUSPICIOUS" if attempt_data.get("flags", 0) >= 1 else "CLEAN",
            "verdict_color":   "red" if attempt_data.get("flags", 0) >= 3 else
                               "orange" if attempt_data.get("flags", 0) >= 1 else "green",
        }
 
    # ── Color helper ─────────────────────────────────────────
    COLORS = {
        "red":    RGBColor(0xC0, 0x39, 0x2B),
        "orange": RGBColor(0xE6, 0x7E, 0x22),
        "green":  RGBColor(0x1E, 0x8B, 0x4C),
        "blue":   RGBColor(0x1A, 0x5F, 0x7A),
        "gray":   RGBColor(0x60, 0x60, 0x60),
        "white":  RGBColor(0xFF, 0xFF, 0xFF),
        "purple": RGBColor(0x6C, 0x3D, 0x91),
        "teal":   RGBColor(0x0E, 0x7C, 0x7B),
        "header_bg": "1A5F7A",
        "danger_bg": "FADBD8",
        "caution_bg":"FDEBD0",
        "safe_bg":   "D5F5E3",
    }
 
    def _set_cell_bg(cell, hex_color: str):
        tc   = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd  = OxmlElement("w:shd")
        shd.set(qn("w:val"),   "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"),  hex_color)
        tcPr.append(shd)
 
    def _bold_run(para, text, color=None, size=11):
        run = para.add_run(text)
        run.bold = True
        run.font.size = Pt(size)
        if color:
            run.font.color.rgb = color
        return run
 
    def _add_header_row(table, headers: list, bg="1A5F7A"):
        row = table.rows[0]
        for i, h in enumerate(headers):
            cell = row.cells[i]
            cell.text = ""
            _set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            r = p.add_run(h)
            r.bold = True
            r.font.color.rgb = COLORS["white"]
            r.font.size = Pt(10)

    def _direction_bar(value: float, max_bar: int = 20) -> str:
        """Build a simple ASCII direction bar for XAI values."""
        arrow = '▶' if value > 0 else '◀'
        count = min(int(abs(value) * 30), max_bar)
        return arrow * count if count > 0 else '—'
 
    # ── Build document ───────────────────────────────────────
    doc = Document()
 
    for section in doc.sections:
        section.top_margin    = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin   = Cm(2.5)
        section.right_margin  = Cm(2.5)
 
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(11)
 
    # ── 1. Title ─────────────────────────────────────────────
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _bold_run(title_p, "ExamShield AI", COLORS["blue"], size=20)
 
    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _bold_run(sub_p, "Proctoring Report", COLORS["gray"], size=14)
 
    doc.add_paragraph()
 
    # ── 2. Final Verdict banner ───────────────────────────────
    verdict_color_key = verdict["verdict_color"]
    verdict_bg = {"red": "FADBD8", "orange": "FDEBD0", "green": "D5F5E3"}[verdict_color_key]
    verdict_text_color = COLORS[verdict_color_key]
 
    v_table = doc.add_table(rows=1, cols=1)
    v_table.style = "Table Grid"
    v_cell = v_table.rows[0].cells[0]
    _set_cell_bg(v_cell, verdict_bg)
    v_p = v_cell.paragraphs[0]
    v_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _bold_run(v_p, f"FINAL VERDICT: {verdict['final_verdict']}", verdict_text_color, size=16)
 
    doc.add_paragraph()
 
    # ── 3. Session Summary ────────────────────────────────────
    h = doc.add_heading("Session Summary", level=2)
    h.runs[0].font.color.rgb = COLORS["blue"]
 
    submitted_raw = attempt_data.get("submitted_at")
    if submitted_raw:
        try:
            submitted_str = datetime.fromtimestamp(submitted_raw / 1000).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            submitted_str = str(submitted_raw)
    else:
        submitted_str = "—"
 
    summary_rows = [
        ("Student Name",     attempt_data.get("student_name", "—")),
        ("Exam Title",       attempt_data.get("exam_title",   "—")),
        ("Subject",          attempt_data.get("subject",      "—")),
        ("Score",            f"{attempt_data.get('score', 0)} / {attempt_data.get('total', 0)}"),
        ("Total Flags",      str(verdict["flagged_count"])),
        ("Danger Events",    str(verdict["danger_count"])),
        ("Cautious Events",  str(verdict["cautious_count"])),
        ("Safe Snapshots",   str(verdict["safe_count"])),
        ("Total Snapshots",  str(verdict["total_snapshots"])),
        ("Time Spent",       f"{attempt_data.get('time_spent', 0)} seconds"),
        ("Submitted At",     submitted_str),
    ]
 
    s_tbl = doc.add_table(rows=len(summary_rows), cols=2)
    s_tbl.style = "Table Grid"
    for i, (label, value) in enumerate(summary_rows):
        c0, c1 = s_tbl.rows[i].cells
        _set_cell_bg(c0, "EAF2F8")
        c0.text = label
        for run in c0.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(10)
        c1.text = value
        for run in c1.paragraphs[0].runs:
            run.font.size = Pt(10)
 
    doc.add_paragraph()
 
    # ── 4. Top Flagging Reasons ───────────────────────────────
    if verdict["top_reasons"]:
        h2 = doc.add_heading("Primary Reasons for Flagging", level=2)
        h2.runs[0].font.color.rgb = COLORS["red"]
 
        r_tbl = doc.add_table(rows=1, cols=2)
        r_tbl.style = "Table Grid"
        _add_header_row(r_tbl, ["Reason", "Occurrences"], bg="C0392B")
 
        for reason, count in verdict["top_reasons"]:
            row = r_tbl.add_row().cells
            row[0].text = reason.replace("_", " ").title()
            row[1].text = str(count)
            for cell in row:
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(10)
 
        doc.add_paragraph()

    # ── Build all_reasons for dominant factor scoring ─────────
    all_reasons = []
    for ev in evaluations:
        for r in ev.get("reasons", []):
            km = re.search(r"\]\s+(\w+):", r)
            if km:
                all_reasons.append(km.group(1))

    # ── 4b. Session-Wide Camera Metrics Summary ───────────────
    camera_summary = {}
    for ev in evaluations:
        for k, v in ev.get("camera_stats", {}).items():
            if k not in camera_summary:
                camera_summary[k] = {"max": v, "total": v, "count": 1}
            else:
                if v > camera_summary[k]["max"]:
                    camera_summary[k]["max"] = v
                camera_summary[k]["total"] += v
                camera_summary[k]["count"] += 1

    # ── 4c. Dominant Cheating Factor (from camera + reasons) ──
    # Score each potential cheating signal using camera stats + reason frequency
    CAMERA_RISK_WEIGHTS = {
        "head_turn_count":        3.0,   # strong — physical looking away
        "gaze_off_count":         2.5,   # strong — eyes away from screen
        "avg_yaw":                1.5,   # moderate — sustained head rotation
        "max_yaw":                2.0,   # peak head rotation
        "avg_pitch":              1.5,   # looking down (notes)
        "max_pitch":              2.0,   # peak down-look
        "avg_roll":               0.5,   # minor — head tilt
        "faces_detected":         2.0,   # multiple people
    }
    REASON_RISK_WEIGHTS = {
        "HEAD_MOVEMENT":   2.5,
        "HEAD_PITCH":      2.5,
        "GAZE_TRACKING":   2.0,
        "GAZE_DIRECTION":  2.0,
        "PHONE_DETECTED":  3.0,
        "MULTIPLE_FACES":  3.0,
        "TAB_SWITCHING":   1.5,
        "WINDOW_FOCUS":    1.5,
        "COPY_PASTE":      1.0,
        "KEYBOARD_IDLE":   0.5,
    }
    FACTOR_LABELS = {
        "head_turn_count":   "Excessive Head Turning",
        "gaze_off_count":    "Gaze Away from Screen",
        "avg_yaw":           "Sustained Head Rotation (Yaw)",
        "max_yaw":           "Peak Head Rotation (Yaw)",
        "avg_pitch":         "Head Pitched Down (Notes)",
        "max_pitch":         "Peak Head Pitch (Notes)",
        "avg_roll":          "Head Tilt (Roll)",
        "faces_detected":    "Multiple Faces Detected",
        "HEAD_MOVEMENT":     "Head Movement Violations",
        "HEAD_PITCH":        "Head Pitch (Looking Down)",
        "GAZE_TRACKING":     "Prolonged Gaze Away",
        "GAZE_DIRECTION":    "Gaze Direction Deviation",
        "PHONE_DETECTED":    "Mobile Phone Detected",
        "MULTIPLE_FACES":    "Multiple People in Frame",
        "TAB_SWITCHING":     "Tab / App Switching",
        "WINDOW_FOCUS":      "Window Focus Loss",
        "COPY_PASTE":        "Copy-Paste Activity",
        "KEYBOARD_IDLE":     "Keyboard Idle Periods",
    }

    # Build scored signals
    cheating_signals = {}

    # Score from camera stats
    for k, stats in camera_summary.items():
        if k in CAMERA_RISK_WEIGHTS:
            avg_v = stats["total"] / stats["count"]
            raw_score = avg_v * CAMERA_RISK_WEIGHTS[k]
            cheating_signals[k] = cheating_signals.get(k, 0) + raw_score

    # Score from reason frequency
    reason_counts = Counter(all_reasons)
    for reason_type, count in reason_counts.items():
        if reason_type in REASON_RISK_WEIGHTS:
            raw_score = count * REASON_RISK_WEIGHTS[reason_type]
            cheating_signals[reason_type] = cheating_signals.get(reason_type, 0) + raw_score

    # Sort by score descending
    sorted_signals = sorted(cheating_signals.items(), key=lambda x: x[1], reverse=True)
    dominant_factor = sorted_signals[0] if sorted_signals else None

    # ── Render Dominant Cheating Factor Banner ────────────────
    if dominant_factor:
        doc.add_paragraph()
        h_dom = doc.add_heading("⚠ Dominant Cheating Factor", level=2)
        h_dom.runs[0].font.color.rgb = COLORS["red"]

        doc.add_paragraph(
            "The dominant cheating factor is the single behavioral signal that contributed most "
            "to the suspicion score across the entire exam session, derived from both camera telemetry "
            "and rule-based violation frequency."
        ).runs[0].font.size = Pt(9)

        dom_tbl = doc.add_table(rows=3, cols=2)
        dom_tbl.style = "Table Grid"

        # Row 0 — Factor name (highlighted)
        _set_cell_bg(dom_tbl.rows[0].cells[0], "C0392B")
        _set_cell_bg(dom_tbl.rows[0].cells[1], "FADBD8")
        r0 = dom_tbl.rows[0].cells[0].paragraphs[0].add_run("Dominant Factor")
        r0.bold = True; r0.font.color.rgb = COLORS["white"]; r0.font.size = Pt(10)
        r1 = dom_tbl.rows[0].cells[1].paragraphs[0].add_run(
            FACTOR_LABELS.get(dominant_factor[0], dominant_factor[0].replace("_", " ").title())
        )
        r1.bold = True; r1.font.color.rgb = COLORS["red"]; r1.font.size = Pt(11)

        # Row 1 — Risk score
        _set_cell_bg(dom_tbl.rows[1].cells[0], "EAF2F8")
        dom_tbl.rows[1].cells[0].text = "Composite Risk Score"
        dom_tbl.rows[1].cells[1].text = f"{dominant_factor[1]:.2f}"
        for run in dom_tbl.rows[1].cells[0].paragraphs[0].runs:
            run.bold = True; run.font.size = Pt(10)

        # Row 2 — All signals ranked
        _set_cell_bg(dom_tbl.rows[2].cells[0], "EAF2F8")
        dom_tbl.rows[2].cells[0].text = "All Signals Ranked"
        ranked_text = "\n".join(
            f"{i+1}. {FACTOR_LABELS.get(k, k.replace('_',' ').title())}  [{score:.2f}]"
            for i, (k, score) in enumerate(sorted_signals[:6])
        )
        dom_tbl.rows[2].cells[1].text = ranked_text
        for run in dom_tbl.rows[2].cells[0].paragraphs[0].runs:
            run.bold = True; run.font.size = Pt(10)
        for run in dom_tbl.rows[2].cells[1].paragraphs[0].runs:
            run.font.size = Pt(9)

        doc.add_paragraph()

    # ── Render Camera Summary Table ───────────────────────────
    if camera_summary:
        h_cam = doc.add_heading("Session-Wide Camera Evidence Summary", level=2)
        h_cam.runs[0].font.color.rgb = COLORS["blue"]

        doc.add_paragraph(
            "Macro overview of behavioral metrics captured by the camera tracking system. "
            "Highlighted rows indicate values that exceeded normal thresholds."
        ).runs[0].font.size = Pt(9)

        # Thresholds for highlighting suspicious camera values
        CAM_THRESHOLDS = {
            "head_turn_count": 3,
            "gaze_off_count":  10,
            "max_yaw":         25,
            "avg_yaw":         10,
            "max_pitch":       20,
            "avg_pitch":       10,
            "faces_detected":  1.5,
        }

        cam_tbl = doc.add_table(rows=1, cols=4)
        cam_tbl.style = "Table Grid"
        _add_header_row(
            cam_tbl,
            ["Camera Metric", "Peak Value", "Session Average", "Status"],
            bg="1A5F7A"
        )

        for k, stats in camera_summary.items():
            max_v = stats["max"]
            avg_v = stats["total"] / stats["count"]
            threshold = CAM_THRESHOLDS.get(k)
            is_suspicious = threshold is not None and max_v > threshold

            row = cam_tbl.add_row().cells
            row_bg = "FADBD8" if is_suspicious else "F8F9F9"
            for cell in row:
                _set_cell_bg(cell, row_bg)

            row[0].text = k.replace("_", " ").title()
            row[1].text = str(int(max_v)) if float(max_v).is_integer() else f"{max_v:.2f}"
            row[2].text = str(int(avg_v)) if float(avg_v).is_integer() else f"{avg_v:.2f}"
            row[3].text = "⚠ Suspicious" if is_suspicious else "✓ Normal"

            # Bold + color status cell
            status_run = row[3].paragraphs[0].runs
            if status_run:
                status_run[0].bold = True
                status_run[0].font.color.rgb = COLORS["red"] if is_suspicious else COLORS["green"]

            # Bold metric name
            for run in row[0].paragraphs[0].runs:
                run.bold = True

            for cell in row:
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(9)

        doc.add_paragraph()

    # ── 5. 10-Second Evaluation Timeline ─────────────────────
    if evaluations:
        h3 = doc.add_heading("10-Second Evaluation Timeline with Camera Evidence", level=2)
        h3.runs[0].font.color.rgb = COLORS["blue"]

        doc.add_paragraph(
            "Granular timeline log showing why a student was flagged or labeled safe at each interval. "
            "Red = DANGER, Orange = CAUTIOUS, White = SAFE. "
            "The dominant camera signal per snapshot is highlighted in bold."
        ).runs[0].font.size = Pt(9)

        ev_tbl = doc.add_table(rows=1, cols=5)
        ev_tbl.style = "Table Grid"
        _add_header_row(
            ev_tbl,
            ["Timestamp", "Risk Level", "AI Confidence", "Rule Violations", "Camera Evidence Telemetry"],
        )

        ROW_BG = {"DANGER": "FADBD8", "CAUTIOUS": "FDEBD0", "SAFE": "FFFFFF", "UNKNOWN": "F2F3F4"}

        # Which camera keys are "high concern" for per-row highlighting
        HIGH_CONCERN_CAM_KEYS = {"head_turn_count", "gaze_off_count", "max_yaw", "max_pitch", "faces_detected"}

        for ev in evaluations:
            row = ev_tbl.add_row().cells
            bg  = ROW_BG.get(ev["risk"], "FFFFFF")
            for cell in row:
                _set_cell_bg(cell, bg)

            row[0].text = ev["timestamp"]
            row[1].text = ev["risk"]
            row[2].text = f"{ev['confidence']}%"
            row[3].text = "\n".join(ev["reasons"]) if ev["reasons"] else "—"

            # Build camera telemetry cell with dominant signal highlighted
            cam_stats = ev.get("camera_stats", {})
            if cam_stats:
                # Find dominant signal in this snapshot
                snap_scores = {
                    k: v * CAMERA_RISK_WEIGHTS.get(k, 0.5)
                    for k, v in cam_stats.items()
                }
                dom_key = max(snap_scores, key=snap_scores.get) if snap_scores else None

                cam_cell = row[4]
                cam_cell.text = ""
                cam_para = cam_cell.paragraphs[0]

                for k, v in cam_stats.items():
                    label   = k.replace("_", " ").title()
                    val_str = str(int(v)) if float(v).is_integer() else f"{v:.2f}"
                    line    = f"• {label}: {val_str}"
                    is_dom  = (k == dom_key and snap_scores.get(k, 0) > 0)

                    if cam_para.runs:
                        cam_para.add_run("\n")
                    r = cam_para.add_run(line)
                    r.font.size = Pt(8)
                    if is_dom:
                        r.bold = True
                        r.font.color.rgb = COLORS["red"] if ev["risk"] == "DANGER" else COLORS["orange"]
            else:
                row[4].text = "—"

            # Style risk level cell
            if ev["risk"] in ("DANGER", "CAUTIOUS"):
                for run in row[1].paragraphs[0].runs:
                    run.bold = True
                    run.font.color.rgb = COLORS["red"] if ev["risk"] == "DANGER" else COLORS["orange"]

            for cell in row:
                for run in cell.paragraphs[0].runs:
                    if run.font.size is None:
                        run.font.size = Pt(9)

        doc.add_paragraph()

    # ── 6. XAI EXPLANATION SECTION ───────────────────────────
    all_shap = {}
    all_lime = {}
    for ev in evaluations:
        for item in ev.get("shap_explanation", []):
            all_shap.setdefault(item["feature"], []).append(item["shap_value"])
        for item in ev.get("lime_explanation", []):
            all_lime.setdefault(item["feature"], []).append(item["lime_weight"])

    # ── 6a. SHAP Aggregate Table ──────────────────────────────
    if all_shap:
        h_shap = doc.add_heading("SHAP Explanation — Feature Impact (AI Model)", level=2)
        h_shap.runs[0].font.color.rgb = COLORS["purple"]

        intro = doc.add_paragraph(
            "SHAP shows each feature's exact contribution to the model's prediction. "
            "Positive values push toward 'cheating'; negative values push toward 'safe'."
        )
        intro.runs[0].font.size = Pt(9)
        intro.runs[0].font.color.rgb = COLORS["gray"]

        shap_sorted = sorted(
            all_shap.items(),
            key=lambda kv: abs(sum(kv[1]) / len(kv[1])),
            reverse=True,
        )

        shap_tbl = doc.add_table(rows=1, cols=4)
        shap_tbl.style = "Table Grid"
        _add_header_row(shap_tbl, ["Feature", "Avg SHAP Value", "Direction", "Impact Bar"], bg="6C3D91")

        for feat, vals in shap_sorted:
            avg_val   = sum(vals) / len(vals)
            direction = "Toward Cheating" if avg_val > 0 else "Toward Safe"
            bar       = _direction_bar(avg_val)

            row = shap_tbl.add_row().cells
            row_bg = "FEF9FF" if avg_val > 0 else "F0FFF4"
            for cell in row:
                _set_cell_bg(cell, row_bg)

            row[0].text = feat.replace("_", " ").title()
            row[1].text = f"{avg_val:+.4f}"
            row[2].text = direction
            row[3].text = bar

            dir_color = COLORS["red"] if avg_val > 0 else COLORS["green"]
            for run in row[2].paragraphs[0].runs:
                run.bold = True
                run.font.color.rgb = dir_color

            for cell in row:
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(9)

        doc.add_paragraph()

    # ── 6b. LIME Aggregate Table ──────────────────────────────
    if all_lime:
        h_lime = doc.add_heading("LIME Explanation — Local Feature Reasoning", level=2)
        h_lime.runs[0].font.color.rgb = COLORS["teal"]

        intro2 = doc.add_paragraph(
            "LIME approximates why specific instance variants were flagged using feature thresholds."
        )
        intro2.runs[0].font.size = Pt(9)
        intro2.runs[0].font.color.rgb = COLORS["gray"]

        lime_sorted = sorted(
            all_lime.items(),
            key=lambda kv: abs(sum(kv[1]) / len(kv[1])),
            reverse=True,
        )

        lime_tbl = doc.add_table(rows=1, cols=4)
        lime_tbl.style = "Table Grid"
        _add_header_row(lime_tbl, ["Feature Condition", "Avg LIME Weight", "Direction", "Impact Bar"], bg="0E7C7B")

        for feat, vals in lime_sorted:
            avg_val   = sum(vals) / len(vals)
            direction = "Toward Cheating" if avg_val > 0 else "Toward Safe"
            bar       = _direction_bar(avg_val)

            row = lime_tbl.add_row().cells
            row_bg = "FFF8F0" if avg_val > 0 else "F0FFFD"
            for cell in row:
                _set_cell_bg(cell, row_bg)

            row[0].text = feat
            row[1].text = f"{avg_val:+.4f}"
            row[2].text = direction
            row[3].text = bar

            dir_color = COLORS["red"] if avg_val > 0 else COLORS["green"]
            for run in row[2].paragraphs[0].runs:
                run.bold = True
                run.font.color.rgb = dir_color

            for cell in row:
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(9)

        doc.add_paragraph()

    # ── 6c. Per-snapshot XAI detail (flagged only) ────────────
    flagged_evs = [ev for ev in evaluations
                   if ev["flagged"] and
                   (ev.get("shap_explanation") or ev.get("lime_explanation"))]

    if flagged_evs:
        h_detail = doc.add_heading("Per-Snapshot XAI Detail (Flagged Events Only)", level=2)
        h_detail.runs[0].font.color.rgb = COLORS["red"]

        for ev in flagged_evs:
            snap_p = doc.add_paragraph()
            snap_run = snap_p.add_run(f"Snapshot: {ev['timestamp']} | Risk: {ev['risk']} | Confidence: {ev['confidence']}%")
            snap_run.bold = True
            snap_run.font.size = Pt(10)
            snap_run.font.color.rgb = COLORS["red"] if ev["risk"] == "DANGER" else COLORS["orange"]

            if ev.get("shap_explanation"):
                snap_shap_tbl = doc.add_table(rows=1, cols=3)
                snap_shap_tbl.style = "Table Grid"
                _add_header_row(snap_shap_tbl, ["Feature", "SHAP Value", "Direction"], bg="6C3D91")
                for item in ev["shap_explanation"]:
                    r = snap_shap_tbl.add_row().cells
                    r[0].text = item["feature"].replace("_", " ").title()
                    r[1].text = f"{item['shap_value']:+.4f}"
                    r[2].text = item["direction"].title()
                    for cell in r:
                        for run in cell.paragraphs[0].runs: run.font.size = Pt(8)

            if ev.get("lime_explanation"):
                doc.add_paragraph()
                snap_lime_tbl = doc.add_table(rows=1, cols=3)
                snap_lime_tbl.style = "Table Grid"
                _add_header_row(snap_lime_tbl, ["Feature Condition", "LIME Weight", "Direction"], bg="0E7C7B")
                for item in ev["lime_explanation"]:
                    r = snap_lime_tbl.add_row().cells
                    r[0].text = item["feature"]
                    r[1].text = f"{item['lime_weight']:+.4f}"
                    r[2].text = item["direction"].title()
                    for cell in r:
                        for run in cell.paragraphs[0].runs: run.font.size = Pt(8)
            doc.add_paragraph()
 
    # ── 7. Question-by-Question Results ──────────────────────
    q_results = attempt_data.get("q_results", [])
    if q_results:
        h4 = doc.add_heading("Question-by-Question Results", level=2)
        h4.runs[0].font.color.rgb = COLORS["blue"]
 
        q_tbl = doc.add_table(rows=1, cols=6)
        q_tbl.style = "Table Grid"
        _add_header_row(q_tbl, ["Q#", "Type", "Question", "Student Answer", "Marks", "Feedback"])
 
        for q in q_results:
            row = q_tbl.add_row().cells
            row[0].text = str(q.get("Q#", ""))
            row[1].text = str(q.get("Type", ""))
            row[2].text = str(q.get("Question", ""))[:120]
            row[3].text = str(q.get("Student Answer", ""))
            row[4].text = f"{q.get('Earned', 0)}/{q.get('Marks', 0)}"
            row[5].text = str(q.get("Feedback", ""))
 
            feedback = str(q.get("Feedback", "")).lower()
            bg = "D5F5E3" if "correct" in feedback else \
                 "FADBD8" if "wrong"   in feedback else "FDEBD0"
            _set_cell_bg(row[5], bg)
 
            for cell in row:
                for run in cell.paragraphs[0].runs: run.font.size = Pt(9)
        doc.add_paragraph()
 
    # ── 8. Footer ─────────────────────────────────────────────
    footer_p = doc.add_paragraph(f"Generated by ExamShield AI  •  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_p.runs[0].font.size = Pt(8)
    footer_p.runs[0].font.color.rgb = COLORS["gray"]
 
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def sidebar():
    with st.sidebar:
        st.markdown("""
        <div class='logo-row'>
            <span class='logo-icon'>🛡️</span>
            <span class='logo-text'>ExamShield AI</span>
        </div>""", unsafe_allow_html=True)

        st.markdown(
            f"<div style='color:#6b7280; font-size:0.8rem; margin-bottom:1rem;'>"
            f"👤 {st.session_state.user_name}<br>"
            f"<span style='color:#00e5ff;font-size:0.7rem;text-transform:uppercase;"
            f"font-weight:700;'>Teacher</span></div>",
            unsafe_allow_html=True
        )

        choice = st.radio(
            "Navigation",
            ["📊 Dashboard", "➕ Create Exam", "📋 My Exams", "📈 Analytics"],
            label_visibility="collapsed"
        )
        st.markdown("---")

        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()

    return choice


def show(db):
    style.apply()
    choice = sidebar()

    if   "Dashboard" in choice: _dashboard(db)
    elif "Create"    in choice: _create_exam(db)
    elif "My Exams"  in choice: _my_exams(db)
    elif "Analytics" in choice: _analytics(db)


# ─────────────────────────────────────────────
# GRADING HELPER
# ─────────────────────────────────────────────
def _auto_grade(answers: dict, questions: list) -> tuple:
    score   = 0
    total   = 0
    results = []

    for i, q in enumerate(questions):
        q_type  = q.get("type", "")
        marks   = int(q.get("marks", 1))
        correct = q.get("correct", "")
        student = str(answers.get(str(i), "")).strip()
        total  += marks
        earned  = 0
        feedback = ""

        if q_type == "MCQ":
            if student.upper() == correct.upper():
                earned   = marks
                feedback = "Correct"
            else:
                feedback = f"Wrong (correct: {correct})"

        elif q_type == "True/False":
            if student.lower() == correct.lower():
                earned   = marks
                feedback = "Correct"
            else:
                feedback = f"Wrong (correct: {correct})"

        elif q_type == "Short Answer":
            feedback = "Pending manual grading"

        score += earned
        results.append({
            "Q#":             i + 1,
            "Type":           q_type,
            "Question":       q.get("text", "")[:80],
            "Student Answer": student if student else "",
            "Marks":          marks,
            "Earned":         earned,
            "Feedback":       feedback,
        })

    return score, total, results


# ─────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────
def _dashboard(db):
    st.markdown("""
    <div class='page-header'>
        <h1>📊 Teacher Dashboard</h1>
        <p>Your exams and student performance overview</p>
    </div>""", unsafe_allow_html=True)

    uid      = st.session_state.user_uid
    exams    = list(db.collection("exams").where("teacher_uid", "==", uid).stream())
    exam_ids = [e.id for e in exams]

    attempts = []
    for eid in exam_ids:
        attempts += list(db.collection("attempts").where("exam_id", "==", eid).stream())

    flags = [a for a in attempts if a.to_dict().get("flags", 0) > 0]

    c1, c2, c3, c4 = st.columns(4)
    for col, num, label in [
        (c1, len(exams),    "My Exams"),
        (c2, len(attempts), "Total Attempts"),
        (c3, len(flags),    "Flagged Sessions"),
        (c4, len(set(a.to_dict().get("student_uid", "") for a in attempts)), "Unique Students"),
    ]:
        with col:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-num'>{num}</div>
                <div class='metric-label'>{label}</div>
            </div>""", unsafe_allow_html=True)

    if attempts:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 🧑‍💻 Recent Submissions")
        rows = []
        for a in attempts[-10:]:
            d = a.to_dict()
            rows.append({
                "Student": d.get("student_name", "—"),
                "Exam":    d.get("exam_title",   "—"),
                "Score":   f"{d.get('score',0)}/{d.get('total',0)}",
                "Flags":   d.get("flags", 0),
                "Status":  "🔴 Flagged" if d.get("flags", 0) > 0 else "🟢 Clean",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ─────────────────────────────────────────────
# CREATE EXAM
# ─────────────────────────────────────────────
def _create_exam(db):
    st.markdown("""
    <div class='page-header'>
        <h1>➕ Create New Exam</h1>
        <p>Build and publish an exam for your students</p>
    </div>""", unsafe_allow_html=True)

    if "questions" not in st.session_state:
        st.session_state.questions = []
    if "exam_meta" not in st.session_state:
        st.session_state.exam_meta = None

    with st.form("exam_meta_form"):
        title        = st.text_input("Exam Title", placeholder="e.g. Midterm CS101")
        subject      = st.text_input("Subject",    placeholder="e.g. Computer Science")
        duration     = st.number_input("Duration (minutes)", min_value=5, max_value=180, value=60)
        instructions = st.text_area("Instructions for students",
                                    placeholder="Read all questions carefully...")
        submitted_meta = st.form_submit_button("💾 Save Exam Details")

    if submitted_meta:
        st.session_state["exam_meta"] = {
            "title":        title,
            "subject":      subject,
            "duration":     duration,
            "instructions": instructions,
        }
        st.success("✅ Exam details saved. Now add questions below.")

    st.markdown("---")
    st.markdown("### ❓ Add Questions")

    q_type = st.selectbox(
        "Question Type",
        ["MCQ", "True/False", "Short Answer"],
        key="q_type_selector"
    )

    with st.form("add_question_form"):
        q_text = st.text_area("Question Text")
        marks  = st.number_input("Marks", min_value=1, value=1)

        if q_type == "MCQ":
            st.markdown("**Answer Options**")
            opt_a   = st.text_input("Option A", key="f_opt_a")
            opt_b   = st.text_input("Option B", key="f_opt_b")
            opt_c   = st.text_input("Option C", key="f_opt_c")
            opt_d   = st.text_input("Option D", key="f_opt_d")
            correct = st.selectbox("Correct Answer", ["A", "B", "C", "D"])

        elif q_type == "True/False":
            opt_a = opt_b = opt_c = opt_d = ""
            correct = st.selectbox("Correct Answer", ["True", "False"])

        else:
            opt_a = opt_b = opt_c = opt_d = correct = ""
            st.info("ℹ️ Short answer questions will be manually graded by you in Analytics.")

        add_q = st.form_submit_button("➕ Add Question")

    if add_q:
        if not q_text.strip():
            st.error("Question text cannot be empty.")
        else:
            options = {}
            if q_type == "MCQ":
                raw     = {"A": opt_a, "B": opt_b, "C": opt_c, "D": opt_d}
                options = dict(sorted(raw.items()))

            st.session_state.questions.append({
                "text":    q_text,
                "type":    q_type,
                "options": options,
                "correct": correct,
                "marks":   marks,
            })
            st.success(f"✅ Question {len(st.session_state.questions)} added.")

    if st.session_state.questions:
        st.markdown(f"**{len(st.session_state.questions)} question(s) added:**")
        for i, q in enumerate(st.session_state.questions):
            with st.expander(f"Q{i+1}: {q['text'][:60]}..."):
                st.write(f"**Type:** {q['type']}")
                if q["type"] == "MCQ":
                    for k, v in sorted(q["options"].items()):
                        marker = " ✅" if k == q["correct"] else ""
                        st.write(f"  {k}: {v}{marker}")
                elif q["type"] == "True/False":
                    st.write(f"**Correct:** {q['correct']}")
                else:
                    st.write("_Short answer — manually graded by teacher_")
                st.write(f"**Marks:** {q['marks']}")

        if st.button("🗑️ Clear All Questions"):
            st.session_state.questions = []
            st.rerun()

    st.markdown("---")

    if st.button("🚀 Publish Exam", use_container_width=True):
        meta = st.session_state.get("exam_meta")
        if not meta:
            st.error("❌ Save exam details first (Step 1).")
        elif not st.session_state.questions:
            st.error("❌ Add at least one question.")
        else:
            clean_questions = []
            for q in st.session_state.questions:
                cq = dict(q)
                if cq.get("type") == "MCQ":
                    cq["options"] = dict(sorted(cq["options"].items()))
                clean_questions.append(cq)

            join_code = _gen_code()
            db.collection("exams").add({
                **meta,
                "teacher_uid":  st.session_state.user_uid,
                "teacher_name": st.session_state.user_name,
                "questions":    clean_questions,
                "join_code":    join_code,
                "created_at":   firestore.SERVER_TIMESTAMP,
                "active":       True,
            })
            st.session_state.questions = []
            st.session_state.exam_meta = None
            st.markdown(f"""
            <div class='alert-success'>
                ✅ Exam published successfully!<br>
                <strong>Join Code:
                    <span style='font-size:1.5rem;letter-spacing:0.1em;'>{join_code}</span>
                </strong><br>
                Share this code with your students.
            </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MY EXAMS
# ─────────────────────────────────────────────
def _my_exams(db):
    st.markdown("""
    <div class='page-header'>
        <h1>📋 My Exams</h1>
        <p>Manage your published exams</p>
    </div>""", unsafe_allow_html=True)

    uid   = st.session_state.user_uid
    exams = list(db.collection("exams").where("teacher_uid", "==", uid).stream())

    if not exams:
        st.info("You haven't created any exams yet.")
        return

    for e in exams:
        d = e.to_dict()
        with st.expander(f"📄 {d.get('title','Untitled')} — Code: `{d.get('join_code','—')}`"):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**Subject:** {d.get('subject','—')}")
                st.write(f"**Duration:** {d.get('duration',0)} min  |  "
                         f"**Questions:** {len(d.get('questions',[]))}")
                st.write(f"**Status:** {'🟢 Active' if d.get('active') else '🔴 Closed'}")
            with col2:
                label = "🔴 Close" if d.get("active") else "🟢 Open"
                if st.button(label, key=f"toggle_{e.id}"):
                    db.collection("exams").document(e.id).update(
                        {"active": not d.get("active", True)}
                    )
                    st.rerun()
                if st.button("🗑️ Delete", key=f"del_{e.id}"):
                    db.collection("exams").document(e.id).delete()
                    st.rerun()


# ─────────────────────────────────────────────
# ANALYTICS
# ─────────────────────────────────────────────
def _analytics(db):
    st.markdown("""
    <div class='page-header'>
        <h1>📈 Analytics</h1>
        <p>Detailed performance and proctoring insights</p>
    </div>""", unsafe_allow_html=True)

    uid   = st.session_state.user_uid
    exams = list(db.collection("exams").where("teacher_uid", "==", uid).stream())
    if not exams:
        st.info("No exams to analyze yet.")
        return

    exam_map  = {e.to_dict().get("title", "?"): e.id for e in exams}
    exam_docs = {e.id: e.to_dict() for e in exams}
    selected  = st.selectbox("Select Exam", list(exam_map.keys()))
    eid       = exam_map[selected]
    questions = exam_docs[eid].get("questions", [])
    subject   = exam_docs[eid].get("subject", "—")
    attempts  = list(db.collection("attempts").where("exam_id", "==", eid).stream())

    if not attempts:
        st.info("No attempts for this exam yet.")
        return

    data = []
    for a in attempts:
        d       = a.to_dict()
        answers = d.get("answers", {})
        answers = {str(k): str(v) for k, v in answers.items()} if answers else {}

        if questions:
            graded_score, graded_total, q_results = _auto_grade(answers, questions)
            d["score"]      = graded_score
            d["total"]      = graded_total
            d["q_results"]  = q_results
        d["attempt_id"] = a.id
        data.append(d)

    df = pd.DataFrame(data)

    c1, c2, c3 = st.columns(3)
    with c1:
        avg_score = df["score"].mean() if "score" in df else 0
        st.markdown(f'<div class="metric-card"><div class="metric-num">{avg_score:.1f}</div>'
                    f'<div class="metric-label">Avg Score</div></div>', unsafe_allow_html=True)
    with c2:
        flagged = int((df["flags"] > 0).sum()) if "flags" in df else 0
        st.markdown(f'<div class="metric-card"><div class="metric-num">{flagged}</div>'
                    f'<div class="metric-label">Flagged Students</div></div>', unsafe_allow_html=True)
    with c3:
        avg_time = df["time_spent"].mean() if "time_spent" in df else 0
        st.markdown(f'<div class="metric-card"><div class="metric-num">{int(avg_time)}s</div>'
                    f'<div class="metric-label">Avg Time Spent</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        if "score" in df:
            fig = px.histogram(df, x="score", nbins=10, title="Score Distribution",
                               color_discrete_sequence=["#00e5ff"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#e8eaf0")
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        if "flags" in df:
            flag_counts = df["flags"].value_counts().reset_index()
            flag_counts.columns = ["Flags", "Count"]
            flag_counts = flag_counts.sort_values("Flags")
            flag_counts["Color"] = flag_counts["Flags"].apply(
                lambda x: "🟢 Clean" if x == 0 else "🔴 Flagged"
            )
            fig2 = px.bar(flag_counts, x="Count", y="Flags", title="Flag Distribution",
              color="Color",
              orientation="h",
              color_discrete_map={"🟢 Clean": "#2ed573", "🔴 Flagged": "#ff4757"})
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font_color="#e8eaf0",
                   yaxis=dict(tickmode="linear", dtick=1))
            st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### 🧑‍💻 Student Results")
    display_cols = [c for c in
                    ["student_name", "score", "total", "flags", "time_spent", "submitted_at"]
                    if c in df.columns]
    if display_cols:
        st.dataframe(df[display_cols], use_container_width=True)

    st.markdown("---")
    st.markdown("### 📄 Proctoring Reports")
    st.caption(
        "Download a full .docx proctoring report for any student. "
        "Each report includes the 10-second evaluation timeline, SHAP & LIME XAI explanations, "
        "session summary, and question-by-question results."
    )

    for d in data:
        name       = d.get("student_name", "Unknown")
        flags_n    = d.get("flags", 0)
        score_n    = d.get("score", 0)
        total_n    = d.get("total", 0)
        attempt_id = d.get("attempt_id", "")

        flag_badge = "🔴 Flagged" if flags_n > 0 else "🟢 Clean"

        col_info, col_btn = st.columns([4, 1])
        with col_info:
            st.markdown(
                f"**{name}** &nbsp;|&nbsp; Score: `{score_n}/{total_n}` "
                f"&nbsp;|&nbsp; {flag_badge} ({flags_n} flag{'s' if flags_n != 1 else ''})",
                unsafe_allow_html=True,
            )

        with col_btn:
            btn_key = f"gen_report_{attempt_id}"

            if st.button("📥 Download", key=btn_key, use_container_width=True):
                with st.spinner(f"Generating report for {name}…"):
                    
                    # Force read the local log file for testing 
                    log_content = d.get("cheating_log", "")
                    if not log_content:
                        import os
                        local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cheating_log.txt")
                        if os.path.exists(local_path):
                            try:
                                with open(local_path, "r", encoding="utf-8") as f:
                                    log_content = f.read()
                            except Exception:
                                pass

                    report_payload = {
                        "student_name": name,
                        "exam_title":   selected,
                        "subject":      subject,
                        "score":        score_n,
                        "total":        total_n,
                        "flags":        flags_n,
                        "time_spent":   d.get("time_spent", 0),
                        "submitted_at": d.get("submitted_at", None),
                        "evaluations":  d.get("evaluations", []),
                        "cheating_log": log_content,  # <── Added this back!
                        "q_results":    d.get("q_results", []),
                    }
                    docx_bytes = _generate_proctoring_report(report_payload)
                    if docx_bytes:
                        st.session_state[f"report_bytes_{attempt_id}"] = docx_bytes

            cached = st.session_state.get(f"report_bytes_{attempt_id}")
            if cached:
                safe_name = "".join(c if c.isalnum() or c in "_ " else "_" for c in name)
                filename  = f"Proctoring_{safe_name}_{selected.replace(' ','_')}.docx"
                st.download_button(
                    label     = "💾 Save .docx",
                    data      = cached,
                    file_name = filename,
                    mime      = "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key       = f"dl_{attempt_id}",
                    use_container_width=True,
                )

        st.markdown("---")

    # ── Short Answer Manual Grading ───────────────────────────
    short_answer_qs = [(i, q) for i, q in enumerate(questions)
                       if q.get("type") == "Short Answer"]

    if short_answer_qs:
        st.markdown("### ✍️ Short Answer Grading")
        st.caption("Read each student's answer and award marks manually. "
                   "Marks are added on top of auto-graded MCQ/T-F score.")

        for d in data:
            name          = d.get("student_name", "Unknown")
            answers       = {str(k): str(v) for k, v in d.get("answers", {}).items()}
            attempt_id    = d.get("attempt_id", "")
            current_score = int(d.get("score", 0))
            total         = int(d.get("total", 0))

            with st.expander(f"📄 {name}  —  Auto-graded score: {current_score}/{total}"):
                extra_marks = 0

                for q_idx, q in short_answer_qs:
                    student_ans = answers.get(str(q_idx), "").strip()
                    max_marks   = int(q.get("marks", 1))

                    st.markdown(f"**Q{q_idx + 1}: {q.get('text', '')}**")
                    st.markdown(
                        f"<div style='background:#1e293b; padding:10px; border-radius:6px;"
                        f"border-left:3px solid #00e5ff; margin-bottom:10px;'>"
                        f"📝 {student_ans if student_ans else '<em>No answer provided</em>'}"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                    awarded = st.number_input(
                        f"Award marks (0 – {max_marks})",
                        min_value=0,
                        max_value=max_marks,
                        value=0,
                        step=1,
                        key=f"sa_{attempt_id}_{q_idx}"
                    )
                    extra_marks += awarded
                    st.markdown("---")

                final_score = current_score + extra_marks
                st.markdown(f"**Final Score: `{final_score} / {total}`**")

                if st.button(f"💾 Save Score for {name}", key=f"save_{attempt_id}"):
                    db.collection("attempts").document(attempt_id).update(
                        {"score": final_score}
                    )
                    st.success(f"✅ Score saved: {final_score}/{total}")
                    st.rerun()

def sidebar():
    with st.sidebar:
        st.markdown("""
        <div class='logo-row'>
            <span class='logo-icon'>🛡️</span>
            <span class='logo-text'>ExamShield AI</span>
        </div>""", unsafe_allow_html=True)

        st.markdown(
            f"<div style='color:#6b7280; font-size:0.8rem; margin-bottom:1rem;'>"
            f"👤 {st.session_state.user_name}<br>"
            f"<span style='color:#00e5ff;font-size:0.7rem;text-transform:uppercase;"
            f"font-weight:700;'>Teacher</span></div>",
            unsafe_allow_html=True
        )

        choice = st.radio(
            "Navigation",
            ["📊 Dashboard", "➕ Create Exam", "📋 My Exams", "📈 Analytics"],
            label_visibility="collapsed"
        )
        st.markdown("---")

        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()

    return choice


def show(db):
    style.apply()
    choice = sidebar()

    if   "Dashboard" in choice: _dashboard(db)
    elif "Create"    in choice: _create_exam(db)
    elif "My Exams"  in choice: _my_exams(db)
    elif "Analytics" in choice: _analytics(db)


# ─────────────────────────────────────────────
# GRADING HELPER — MCQ & True/False auto only
# Short Answer is manually graded by teacher
# ─────────────────────────────────────────────
def _auto_grade(answers: dict, questions: list) -> tuple:
    """
    Auto-grade MCQ and True/False only.
    Short Answer questions get 0 pending manual grading by teacher.
    answers: {str(q_index): student_answer_string}
    """
    score   = 0
    total   = 0
    results = []

    for i, q in enumerate(questions):
        q_type  = q.get("type", "")
        marks   = int(q.get("marks", 1))
        correct = q.get("correct", "")
        student = str(answers.get(str(i), "")).strip()
        total  += marks
        earned  = 0
        feedback = ""

        if q_type == "MCQ":
            if student.upper() == correct.upper():
                earned   = marks
                feedback = "Correct"
            else:
                feedback = f"Wrong (correct: {correct})"

        elif q_type == "True/False":
            if student.lower() == correct.lower():
                earned   = marks
                feedback = "Correct"
            else:
                feedback = f"Wrong (correct: {correct})"

        elif q_type == "Short Answer":
            feedback = "Pending manual grading"

        score += earned
        results.append({
            "Q#":             i + 1,
            "Type":           q_type,
            "Question":       q.get("text", "")[:80],
            "Student Answer": student if student else "",
            "Marks":          marks,
            "Earned":         earned,
            "Feedback":       feedback,
        })

    return score, total, results


# ─────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────
def _dashboard(db):
    st.markdown("""
    <div class='page-header'>
        <h1>📊 Teacher Dashboard</h1>
        <p>Your exams and student performance overview</p>
    </div>""", unsafe_allow_html=True)

    uid      = st.session_state.user_uid
    exams    = list(db.collection("exams").where("teacher_uid", "==", uid).stream())
    exam_ids = [e.id for e in exams]

    attempts = []
    for eid in exam_ids:
        attempts += list(db.collection("attempts").where("exam_id", "==", eid).stream())

    flags = [a for a in attempts if a.to_dict().get("flags", 0) > 0]

    c1, c2, c3, c4 = st.columns(4)
    for col, num, label in [
        (c1, len(exams),    "My Exams"),
        (c2, len(attempts), "Total Attempts"),
        (c3, len(flags),    "Flagged Sessions"),
        (c4, len(set(a.to_dict().get("student_uid", "") for a in attempts)), "Unique Students"),
    ]:
        with col:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-num'>{num}</div>
                <div class='metric-label'>{label}</div>
            </div>""", unsafe_allow_html=True)

    if attempts:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 🧑‍💻 Recent Submissions")
        rows = []
        for a in attempts[-10:]:
            d = a.to_dict()
            rows.append({
                "Student": d.get("student_name", "—"),
                "Exam":    d.get("exam_title",   "—"),
                "Score":   f"{d.get('score',0)}/{d.get('total',0)}",
                "Flags":   d.get("flags", 0),
                "Status":  "🔴 Flagged" if d.get("flags", 0) > 0 else "🟢 Clean",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ─────────────────────────────────────────────
# CREATE EXAM
# ─────────────────────────────────────────────
def _create_exam(db):
    st.markdown("""
    <div class='page-header'>
        <h1>➕ Create New Exam</h1>
        <p>Build and publish an exam for your students</p>
    </div>""", unsafe_allow_html=True)

    if "questions" not in st.session_state:
        st.session_state.questions = []
    if "exam_meta" not in st.session_state:
        st.session_state.exam_meta = None

    with st.form("exam_meta_form"):
        title        = st.text_input("Exam Title", placeholder="e.g. Midterm CS101")
        subject      = st.text_input("Subject",    placeholder="e.g. Computer Science")
        duration     = st.number_input("Duration (minutes)", min_value=5, max_value=180, value=60)
        instructions = st.text_area("Instructions for students",
                                    placeholder="Read all questions carefully...")
        submitted_meta = st.form_submit_button("💾 Save Exam Details")

    if submitted_meta:
        st.session_state["exam_meta"] = {
            "title":        title,
            "subject":      subject,
            "duration":     duration,
            "instructions": instructions,
        }
        st.success("✅ Exam details saved. Now add questions below.")

    st.markdown("---")
    st.markdown("### ❓ Add Questions")

    q_type = st.selectbox(
        "Question Type",
        ["MCQ", "True/False", "Short Answer"],
        key="q_type_selector"
    )

    with st.form("add_question_form"):
        q_text = st.text_area("Question Text")
        marks  = st.number_input("Marks", min_value=1, value=1)

        if q_type == "MCQ":
            st.markdown("**Answer Options**")
            opt_a   = st.text_input("Option A", key="f_opt_a")
            opt_b   = st.text_input("Option B", key="f_opt_b")
            opt_c   = st.text_input("Option C", key="f_opt_c")
            opt_d   = st.text_input("Option D", key="f_opt_d")
            correct = st.selectbox("Correct Answer", ["A", "B", "C", "D"])

        elif q_type == "True/False":
            opt_a = opt_b = opt_c = opt_d = ""
            correct = st.selectbox("Correct Answer", ["True", "False"])

        else:
            opt_a = opt_b = opt_c = opt_d = correct = ""
            st.info("ℹ️ Short answer questions will be manually graded by you in Analytics.")

        add_q = st.form_submit_button("➕ Add Question")

    if add_q:
        if not q_text.strip():
            st.error("Question text cannot be empty.")
        else:
            options = {}
            if q_type == "MCQ":
                raw     = {"A": opt_a, "B": opt_b, "C": opt_c, "D": opt_d}
                options = dict(sorted(raw.items()))

            st.session_state.questions.append({
                "text":    q_text,
                "type":    q_type,
                "options": options,
                "correct": correct,
                "marks":   marks,
            })
            st.success(f"✅ Question {len(st.session_state.questions)} added.")

    if st.session_state.questions:
        st.markdown(f"**{len(st.session_state.questions)} question(s) added:**")
        for i, q in enumerate(st.session_state.questions):
            with st.expander(f"Q{i+1}: {q['text'][:60]}..."):
                st.write(f"**Type:** {q['type']}")
                if q["type"] == "MCQ":
                    for k, v in sorted(q["options"].items()):
                        marker = " ✅" if k == q["correct"] else ""
                        st.write(f"  {k}: {v}{marker}")
                elif q["type"] == "True/False":
                    st.write(f"**Correct:** {q['correct']}")
                else:
                    st.write("_Short answer — manually graded by teacher_")
                st.write(f"**Marks:** {q['marks']}")

        if st.button("🗑️ Clear All Questions"):
            st.session_state.questions = []
            st.rerun()

    st.markdown("---")

    if st.button("🚀 Publish Exam", use_container_width=True):
        meta = st.session_state.get("exam_meta")
        if not meta:
            st.error("❌ Save exam details first (Step 1).")
        elif not st.session_state.questions:
            st.error("❌ Add at least one question.")
        else:
            clean_questions = []
            for q in st.session_state.questions:
                cq = dict(q)
                if cq.get("type") == "MCQ":
                    cq["options"] = dict(sorted(cq["options"].items()))
                clean_questions.append(cq)

            join_code = _gen_code()
            db.collection("exams").add({
                **meta,
                "teacher_uid":  st.session_state.user_uid,
                "teacher_name": st.session_state.user_name,
                "questions":    clean_questions,
                "join_code":    join_code,
                "created_at":   firestore.SERVER_TIMESTAMP,
                "active":       True,
            })
            st.session_state.questions = []
            st.session_state.exam_meta = None
            st.markdown(f"""
            <div class='alert-success'>
                ✅ Exam published successfully!<br>
                <strong>Join Code:
                    <span style='font-size:1.5rem;letter-spacing:0.1em;'>{join_code}</span>
                </strong><br>
                Share this code with your students.
            </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MY EXAMS
# ─────────────────────────────────────────────
def _my_exams(db):
    st.markdown("""
    <div class='page-header'>
        <h1>📋 My Exams</h1>
        <p>Manage your published exams</p>
    </div>""", unsafe_allow_html=True)

    uid   = st.session_state.user_uid
    exams = list(db.collection("exams").where("teacher_uid", "==", uid).stream())

    if not exams:
        st.info("You haven't created any exams yet.")
        return

    for e in exams:
        d = e.to_dict()
        with st.expander(f"📄 {d.get('title','Untitled')} — Code: `{d.get('join_code','—')}`"):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**Subject:** {d.get('subject','—')}")
                st.write(f"**Duration:** {d.get('duration',0)} min  |  "
                         f"**Questions:** {len(d.get('questions',[]))}")
                st.write(f"**Status:** {'🟢 Active' if d.get('active') else '🔴 Closed'}")
            with col2:
                label = "🔴 Close" if d.get("active") else "🟢 Open"
                if st.button(label, key=f"toggle_{e.id}"):
                    db.collection("exams").document(e.id).update(
                        {"active": not d.get("active", True)}
                    )
                    st.rerun()
                if st.button("🗑️ Delete", key=f"del_{e.id}"):
                    db.collection("exams").document(e.id).delete()
                    st.rerun()


# ─────────────────────────────────────────────
# ANALYTICS
# ─────────────────────────────────────────────
def _analytics(db):
    st.markdown("""
    <div class='page-header'>
        <h1>📈 Analytics</h1>
        <p>Detailed performance and proctoring insights</p>
    </div>""", unsafe_allow_html=True)

    uid   = st.session_state.user_uid
    exams = list(db.collection("exams").where("teacher_uid", "==", uid).stream())
    if not exams:
        st.info("No exams to analyze yet.")
        return

    exam_map  = {e.to_dict().get("title", "?"): e.id for e in exams}
    exam_docs = {e.id: e.to_dict() for e in exams}
    selected  = st.selectbox("Select Exam", list(exam_map.keys()))
    eid       = exam_map[selected]
    questions = exam_docs[eid].get("questions", [])
    subject   = exam_docs[eid].get("subject", "—")
    attempts  = list(db.collection("attempts").where("exam_id", "==", eid).stream())

    if not attempts:
        st.info("No attempts for this exam yet.")
        return

    # ── Auto-grade MCQ + T/F ──────────────────────────────────
    data = []
    for a in attempts:
        d       = a.to_dict()
        answers = d.get("answers", {})
        answers = {str(k): str(v) for k, v in answers.items()} if answers else {}

        if questions:
            graded_score, graded_total, q_results = _auto_grade(answers, questions)
            d["score"]      = graded_score
            d["total"]      = graded_total
            d["q_results"]  = q_results
        d["attempt_id"] = a.id
        data.append(d)

    df = pd.DataFrame(data)

    # ── Metrics ───────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        avg_score = df["score"].mean() if "score" in df else 0
        st.markdown(f'<div class="metric-card"><div class="metric-num">{avg_score:.1f}</div>'
                    f'<div class="metric-label">Avg Score</div></div>', unsafe_allow_html=True)
    with c2:
        flagged = int((df["flags"] > 0).sum()) if "flags" in df else 0
        st.markdown(f'<div class="metric-card"><div class="metric-num">{flagged}</div>'
                    f'<div class="metric-label">Flagged Students</div></div>', unsafe_allow_html=True)
    with c3:
        avg_time = df["time_spent"].mean() if "time_spent" in df else 0
        st.markdown(f'<div class="metric-card"><div class="metric-num">{int(avg_time)}s</div>'
                    f'<div class="metric-label">Avg Time Spent</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────
    col_left, col_right = st.columns(2)
    with col_left:
        if "score" in df:
            fig = px.histogram(df, x="score", nbins=10, title="Score Distribution",
                               color_discrete_sequence=["#00e5ff"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#e8eaf0")
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        if "flags" in df:
            flag_counts = df["flags"].value_counts().reset_index()
            flag_counts.columns = ["Flags", "Count"]
            flag_counts = flag_counts.sort_values("Flags")
            flag_counts["Color"] = flag_counts["Flags"].apply(
                lambda x: "🟢 Clean" if x == 0 else "🔴 Flagged"
            )
            fig2 = px.bar(flag_counts, x="Count", y="Flags", title="Flag Distribution",
              color="Color",
              orientation="h",
              color_discrete_map={"🟢 Clean": "#2ed573", "🔴 Flagged": "#ff4757"})
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font_color="#e8eaf0",
                   yaxis=dict(tickmode="linear", dtick=1))
            st.plotly_chart(fig2, use_container_width=True)

    # ── Student Results Table ─────────────────────────────────
    st.markdown("### 🧑‍💻 Student Results")
    display_cols = [c for c in
                    ["student_name", "score", "total", "flags", "time_spent", "submitted_at"]
                    if c in df.columns]
    if display_cols:
        st.dataframe(df[display_cols], use_container_width=True)

    # ─────────────────────────────────────────────────────────
    # PER-STUDENT PROCTORING REPORTS
    # ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📄 Proctoring Reports")
    st.caption(
        "Download a full .docx proctoring report for any student. "
        "Each report includes the 10-second evaluation timeline (why flagged / why clean), "
        "session summary, and question-by-question results."
    )

    for d in data:
        name       = d.get("student_name", "Unknown")
        flags_n    = d.get("flags", 0)
        score_n    = d.get("score", 0)
        total_n    = d.get("total", 0)
        attempt_id = d.get("attempt_id", "")

        flag_badge = "🔴 Flagged" if flags_n > 0 else "🟢 Clean"

        col_info, col_btn = st.columns([4, 1])
        with col_info:
            st.markdown(
                f"**{name}** &nbsp;|&nbsp; Score: `{score_n}/{total_n}` "
                f"&nbsp;|&nbsp; {flag_badge} ({flags_n} flag{'s' if flags_n != 1 else ''})",
                unsafe_allow_html=True,
            )

        with col_btn:
            btn_key = f"gen_report_{attempt_id}"

            # Generate on first click and cache in session_state
            if st.button("📥 Download", key=btn_key, use_container_width=True):
                with st.spinner(f"Generating report for {name}…"):
                    report_payload = {
                        "student_name": name,
                        "exam_title":   selected,
                        "subject":      subject,
                        "score":        score_n,
                        "total":        total_n,
                        "flags":        flags_n,
                        "time_spent":   d.get("time_spent", 0),
                        "submitted_at": d.get("submitted_at", None),
                        # 10-second evaluation log saved by the student client
                        "evaluations":  d.get("evaluations", []),
                        "q_results":    d.get("q_results", []),
                    }
                    docx_bytes = _generate_proctoring_report(report_payload)
                    if docx_bytes:
                        st.session_state[f"report_bytes_{attempt_id}"] = docx_bytes

            # Show download widget if bytes are ready
            cached = st.session_state.get(f"report_bytes_{attempt_id}")
            if cached:
                safe_name = "".join(c if c.isalnum() or c in "_ " else "_" for c in name)
                filename  = f"Proctoring_{safe_name}_{selected.replace(' ','_')}.docx"
                st.download_button(
                    label     = "💾 Save .docx",
                    data      = cached,
                    file_name = filename,
                    mime      = "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key       = f"dl_{attempt_id}",
                    use_container_width=True,
                )

        st.markdown("---")

    # ── Short Answer Manual Grading ───────────────────────────
    short_answer_qs = [(i, q) for i, q in enumerate(questions)
                       if q.get("type") == "Short Answer"]

    if short_answer_qs:
        st.markdown("### ✍️ Short Answer Grading")
        st.caption("Read each student's answer and award marks manually. "
                   "Marks are added on top of auto-graded MCQ/T-F score.")

        for d in data:
            name          = d.get("student_name", "Unknown")
            answers       = {str(k): str(v) for k, v in d.get("answers", {}).items()}
            attempt_id    = d.get("attempt_id", "")
            current_score = int(d.get("score", 0))
            total         = int(d.get("total", 0))

            with st.expander(f"📄 {name}  —  Auto-graded score: {current_score}/{total}"):
                extra_marks = 0

                for q_idx, q in short_answer_qs:
                    student_ans = answers.get(str(q_idx), "").strip()
                    max_marks   = int(q.get("marks", 1))

                    st.markdown(f"**Q{q_idx + 1}: {q.get('text', '')}**")
                    st.markdown(
                        f"<div style='background:#1e293b; padding:10px; border-radius:6px;"
                        f"border-left:3px solid #00e5ff; margin-bottom:10px;'>"
                        f"📝 {student_ans if student_ans else '<em>No answer provided</em>'}"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                    awarded = st.number_input(
                        f"Award marks (0 – {max_marks})",
                        min_value=0,
                        max_value=max_marks,
                        value=0,
                        step=1,
                        key=f"sa_{attempt_id}_{q_idx}"
                    )
                    extra_marks += awarded
                    st.markdown("---")

                final_score = current_score + extra_marks
                st.markdown(f"**Final Score: `{final_score} / {total}`**")

                if st.button(f"💾 Save Score for {name}", key=f"save_{attempt_id}"):
                    db.collection("attempts").document(attempt_id).update(
                        {"score": final_score}
                    )
                    st.success(f"✅ Score saved: {final_score}/{total}")
                    st.rerun()