import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict
import plotly.express as px
import plotly.graph_objects as go
import base64
import io
import re
import requests
from pathlib import Path


def show(db):
    st.header("🛡️ **ExamShield Admin Dashboard**", divider="blue")
    st.sidebar.title("👨‍💼 Admin Panel")
    st.sidebar.markdown(
        f"👤 **{st.session_state.get('user_name', 'Admin')}**  \n"
        f"📧 {st.session_state.get('user_email', '')}"
    )
    if st.sidebar.button("🚪 Log Out", use_container_width=True, type="primary"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
    st.sidebar.divider()

    admin_tab = st.sidebar.selectbox(
        "Choose Action",
        ["📊 Dashboard", "👥 Manage Users", "📋 Manage Exams",
         "📈 Analytics", "📄 Proctoring Reports", "⚙️ Settings"],
    )

    if admin_tab == "📊 Dashboard":           _show_dashboard(db)
    elif admin_tab == "👥 Manage Users":      _manage_users(db)
    elif admin_tab == "📋 Manage Exams":      _manage_exams(db)
    elif admin_tab == "📈 Analytics":         _show_analytics(db)
    elif admin_tab == "📄 Proctoring Reports":_show_proctoring_reports()
    elif admin_tab == "⚙️ Settings":          _show_settings(db)


# ══════════════════════════════════════════════════════════════════════════════
#  PROCTORING REPORTS
# ══════════════════════════════════════════════════════════════════════════════

# ── Log parser ────────────────────────────────────────────────────────────────

def _parse_cheating_log(filepath: str) -> list[dict]:
    """
    Parse cheating_log.txt — each event spans TWO separator blocks:
        === TIMESTAMP / RISK / FLAGGED / CONFIDENCE ===
        [CAUTIOUS] reasons... FEATURES... SHAP...
    So we merge pairs of blocks to get the full event data.
    """
    p = Path(filepath)
    if not p.exists():
        return []

    text   = p.read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"={40,}", text) if b.strip()]

    events = []
    i = 0
    while i < len(blocks):
        meta   = blocks[i]
        detail = blocks[i + 1] if i + 1 < len(blocks) else ""
        full   = meta + "\n" + detail

        ts_match = re.search(r"TIMESTAMP[:\s]+(.+)", meta)
        if not ts_match:
            i += 1
            continue

        risk_match = re.search(r"RISK(?:\s+LEVEL)?[:\s]+(\w+)", meta)
        flag_match = re.search(r"FLAGGED[:\s]+(True|False)",      meta)
        conf_match = re.search(r"CONFIDENCE[:\s]+([\d.]+)%",      meta)

        reasons = re.findall(
            r"\[(CAUTIOUS|DANGER|WARNING)\]\s+(\w+)[:\s]*([^\n]*)", full
        )
        features = {}
        for feat in ["head_turns", "gaze_off_screen_sec", "tab_switch_count",
                     "window_focus_loss", "keyboard_idle_sec",
                     "copy_paste_events", "phone_detected", "multiple_faces"]:
            m = re.search(rf"{feat}[:\s]+([\d.]+)", full)
            if m:
                features[feat] = float(m.group(1))

        shap = {}
        for m in re.finditer(
            r"([\w_]+)\s+([-+][\d.]+)\s*[◀▶]*\s*\((toward \w+)\)", full
        ):
            shap[m.group(1)] = {"value": float(m.group(2)), "direction": m.group(3)}

        events.append({
            "timestamp":  ts_match.group(1).strip(),
            "risk":       risk_match.group(1) if risk_match else "UNKNOWN",
            "flagged":    flag_match.group(1) == "True" if flag_match else False,
            "confidence": float(conf_match.group(1)) if conf_match else 0.0,
            "reasons":    [{"level": l, "type": t, "detail": d.strip()}
                           for l, t, d in reasons],
            "features":   features,
            "shap":       shap,
        })
        i += 2      # consume both meta + detail block

    return events


# ── Ollama call ───────────────────────────────────────────────────────────────

OLLAMA_URL = "http://localhost:11434/api/generate"

_SYSTEM = """You are an exam integrity analyst assistant.
Given sensor readings and SHAP values, write:
1. A SHORT plain-English explanation (2-3 sentences) of what the student did.
2. The top 1-2 factors that influenced the decision.
3. A brief supervisor recommendation (1 sentence).
Be factual, fair, concise. No bullet points. Under 100 words."""


def _ask_ollama(event: dict, model: str) -> str:
    shap_lines = "\n".join(
        f"  {k}: {v['value']:+.4f} ({v['direction']})"
        for k, v in sorted(event["shap"].items(),
                           key=lambda x: abs(x[1]["value"]), reverse=True)[:4]
    ) or "  (none)"

    feat_lines = "\n".join(f"  {k}: {v}"
                           for k, v in event["features"].items()) or "  (none)"

    reasons_text = "\n".join(
        f"  [{r['level']}] {r['type']}: {r['detail']}"
        for r in event["reasons"]
    ) or "  None"

    prompt = (
        f"Event: {event['timestamp']} | "
        f"{'FLAGGED' if event['flagged'] else 'SAFE'} | "
        f"Risk: {event['risk']} | Confidence: {event['confidence']}%\n\n"
        f"Alerts:\n{reasons_text}\n\n"
        f"Features:\n{feat_lines}\n\n"
        f"SHAP drivers:\n{shap_lines}\n\n"
        f"Write your explanation and recommendation now."
    )
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": f"{_SYSTEM}\n\n{prompt}",
                  "stream": False, "options": {"temperature": 0.3, "num_predict": 180}},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return "[ERROR] Ollama not running — start with: ollama serve"
    except requests.exceptions.Timeout:
        return "[ERROR] Ollama timed out — try phi3 or gemma2:2b"
    except Exception as e:
        return f"[ERROR] {e}"


# ── PDF builder ───────────────────────────────────────────────────────────────

def _build_pdf_bytes(events: list[dict], ai_responses: dict, model: str) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable)

    BRAND_DARK   = colors.HexColor("#1a1a2e")
    BRAND_ACCENT = colors.HexColor("#e94560")
    BRAND_SAFE   = colors.HexColor("#16c79a")
    BRAND_WARN   = colors.HexColor("#f5a623")
    LIGHT_BG     = colors.HexColor("#f0f4f8")
    TEXT_DARK    = colors.HexColor("#1a1a2e")
    TEXT_MUTED   = colors.HexColor("#6b7280")
    RISK_HEX     = {"HIGH": "#e94560", "MEDIUM": "#f5a623",
                    "DANGER": "#e94560", "CAUTIOUS": "#f5a623",
                    "WARNING": "#f5a623", "LOW": "#16c79a", "SAFE": "#16c79a"}

    PAGE_W, _ = A4
    MARGIN    = 2 * cm
    AVAIL_W   = PAGE_W - 2 * MARGIN

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=MARGIN,
                            title="Exam Integrity Report")
    styles = getSampleStyleSheet()

    s_title = ParagraphStyle("T", parent=styles["Title"], fontSize=22,
                             textColor=colors.white, alignment=TA_CENTER,
                             fontName="Helvetica-Bold")
    s_hdr   = ParagraphStyle("H", parent=styles["Heading2"], fontSize=11,
                             textColor=TEXT_DARK, fontName="Helvetica-Bold",
                             spaceBefore=6, spaceAfter=2)
    s_body  = ParagraphStyle("B", parent=styles["Normal"], fontSize=9,
                             textColor=TEXT_DARK, leading=14)
    s_meta  = ParagraphStyle("M", parent=styles["Normal"], fontSize=8,
                             textColor=TEXT_MUTED, leading=12)
    s_resp  = ParagraphStyle("R", parent=styles["Normal"], fontSize=9,
                             textColor=TEXT_DARK, leading=14, leftIndent=8)
    s_badge = ParagraphStyle("badge", parent=styles["Normal"], fontSize=8,
                             textColor=colors.white, alignment=TA_CENTER)

    story = []

    # Header
    hdr = Table([[Paragraph("SHAP + GenAI Exam Integrity Report", s_title)]],
                colWidths=[AVAIL_W])
    hdr.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,-1), BRAND_DARK),
        ("TOPPADDING",    (0,0),(-1,-1), 18),
        ("BOTTOMPADDING", (0,0),(-1,-1), 18),
        ("LEFTPADDING",   (0,0),(-1,-1), 16),
        ("RIGHTPADDING",  (0,0),(-1,-1), 16),
    ]))
    story.append(hdr)
    story.append(Spacer(1, 6))

    n_flagged = sum(1 for e in events if e["flagged"])
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp; "
        f"Model: <b>{model}</b> &nbsp;|&nbsp; "
        f"Events: <b>{len(events)}</b> &nbsp;|&nbsp; "
        f"Flagged: <b>{n_flagged}</b>",
        s_meta
    ))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1,
                            color=colors.HexColor("#dde3eb")))
    story.append(Spacer(1, 10))

    # Summary table
    story.append(Paragraph("Summary Overview", s_hdr))
    risks = {}
    for e in events:
        risks[e["risk"]] = risks.get(e["risk"], 0) + 1
    risk_str = "  ".join(f"{k}: {v}" for k, v in sorted(risks.items()))

    sum_tbl = Table([
        ["Metric", "Value"],
        ["Total events",   str(len(events))],
        ["Flagged events", str(n_flagged)],
        ["Safe events",    str(len(events) - n_flagged)],
        ["Risk breakdown", risk_str or "—"],
    ], colWidths=[8*cm, AVAIL_W - 8*cm])
    sum_tbl.setStyle(TableStyle([
        ("BACKGROUND",     (0,0),(-1, 0), BRAND_DARK),
        ("TEXTCOLOR",      (0,0),(-1, 0), colors.white),
        ("FONTNAME",       (0,0),(-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",       (0,0),(-1,-1), 9),
        ("ROWBACKGROUNDS", (0,1),(-1,-1), [colors.white, LIGHT_BG]),
        ("GRID",           (0,0),(-1,-1), 0.5, colors.HexColor("#dde3eb")),
        ("TOPPADDING",     (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",  (0,0),(-1,-1), 5),
        ("LEFTPADDING",    (0,0),(-1,-1), 8),
    ]))
    story.append(sum_tbl)
    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", thickness=1,
                            color=colors.HexColor("#dde3eb")))
    story.append(Spacer(1, 10))

    # Per-event cards
    story.append(Paragraph("Detailed Event Analysis", s_hdr))
    story.append(Spacer(1, 6))

    for idx, entry in enumerate(events, 1):
        flagged     = entry["flagged"]
        risk        = entry["risk"]
        confidence  = entry["confidence"]
        ts          = entry["timestamp"]
        badge_color = BRAND_ACCENT if flagged else BRAND_SAFE
        badge_text  = "FLAGGED" if flagged else "SAFE"
        risk_hex    = RISK_HEX.get(risk.upper(), "#6b7280")

        # Alert summary line
        alert_text = " | ".join(
            f"[{r['level']}] {r['type']}: {r['detail']}"
            for r in entry.get("reasons", [])
        ) or "No specific alerts"

        # AI explanation
        ai_text = ai_responses.get(idx, "")

        ev_head = Table([[
            Paragraph(f"<b>#{idx}</b>", s_body),
            Paragraph(f"<font color='#6b7280'>{ts}</font>", s_meta),
            Paragraph(f"<b>&nbsp;{badge_text}&nbsp;</b>",
                      ParagraphStyle("bg", parent=s_badge, backColor=badge_color)),
            Paragraph(f"Risk: <b><font color='{risk_hex}'>{risk}</font></b>", s_meta),
            Paragraph(f"Confidence: <b>{confidence}%</b>", s_meta),
        ]], colWidths=[1.2*cm, 5.5*cm, 2*cm, 3.5*cm, 3.5*cm])
        ev_head.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,-1), LIGHT_BG),
            ("TOPPADDING",    (0,0),(-1,-1), 6),
            ("BOTTOMPADDING", (0,0),(-1,-1), 6),
            ("LEFTPADDING",   (0,0),(-1,-1), 6),
            ("RIGHTPADDING",  (0,0),(-1,-1), 6),
            ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
        ]))
        story.append(ev_head)
        story.append(Spacer(1, 4))

        # Detail box: alerts + AI explanation
        detail_content = f"<b>Alerts:</b> {alert_text}"
        if ai_text and not ai_text.startswith("[ERROR]"):
            detail_content += f"<br/><br/><b>AI Analysis:</b> {ai_text}"
        elif ai_text.startswith("[ERROR]"):
            detail_content += (f"<br/><font color='#e94560'>"
                               f"<b>AI Error:</b> {ai_text[7:].strip()}</font>")

        detail_tbl = Table(
            [[Paragraph(detail_content, s_resp)]],
            colWidths=[AVAIL_W]
        )
        detail_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,-1), colors.white),
            ("LEFTPADDING",   (0,0),(-1,-1), 10),
            ("RIGHTPADDING",  (0,0),(-1,-1), 10),
            ("TOPPADDING",    (0,0),(-1,-1), 8),
            ("BOTTOMPADDING", (0,0),(-1,-1), 8),
            ("BOX",           (0,0),(-1,-1), 1, colors.HexColor("#dde3eb")),
            ("LINEBEFORE",    (0,0),(0, -1), 3, badge_color),
        ]))
        story.append(detail_tbl)
        story.append(Spacer(1, 10))

    # Footer
    story.append(HRFlowable(width="100%", thickness=1,
                            color=colors.HexColor("#dde3eb")))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"ExamShield AI &nbsp;|&nbsp; Model: {model} &nbsp;|&nbsp; "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        s_meta
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()


# ── Main UI ───────────────────────────────────────────────────────────────────

def _show_proctoring_reports() -> None:
    st.header("📄 Proctoring Reports")
    st.caption("Reads the cheating log, gets AI explanations from Ollama, and generates a PDF.")

    col1, col2 = st.columns(2)
    with col1:
        log_path = st.text_input("📁 Cheating log file path", value="cheating_log.txt")
    with col2:
        model = st.text_input("🤖 Ollama model", value="phi3",
                              help="Must match a model you've pulled: phi3, mistral, llama3.2:3b …")

    use_ollama = st.toggle("✨ Include AI explanations (requires Ollama running)", value=True)

    if use_ollama:
        st.info("ℹ️ Make sure Ollama is running: `ollama serve`  |  "
                "Model pulled: `ollama pull phi3`", icon="🟡")

    if st.button("⚙️ Generate PDF Report", type="primary", use_container_width=True):
        if not Path(log_path).exists():
            st.error(f"❌ File not found: `{log_path}`")
            return

        events = _parse_cheating_log(log_path)
        if not events:
            st.warning("⚠️ No events found in the log file.")
            return

        # ── Optionally call Ollama for each event ─────────────────────────
        ai_responses = {}
        if use_ollama:
            progress = st.progress(0, text="Getting AI explanations…")
            for idx, event in enumerate(events, 1):
                ai_responses[idx] = _ask_ollama(event, model)
                progress.progress(idx / len(events),
                                  text=f"AI analysis: event {idx}/{len(events)}")
            progress.empty()

            errors = [r for r in ai_responses.values() if r.startswith("[ERROR]")]
            if errors:
                st.warning(f"⚠️ {len(errors)} event(s) had Ollama errors — "
                           f"check that Ollama is running and model '{model}' is pulled.")

        # ── Build PDF ─────────────────────────────────────────────────────
        with st.spinner("Building PDF…"):
            try:
                pdf_bytes = _build_pdf_bytes(events, ai_responses, model)
            except Exception as e:
                st.error(f"❌ PDF generation failed: {e}")
                return

        st.success(
            f"✅ Report ready — {len(events)} events, "
            f"{sum(1 for e in events if e['flagged'])} flagged."
        )

        # ── Download button ───────────────────────────────────────────────
        fname = f"proctoring_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        st.download_button(
            label="📥 Download PDF Report",
            data=pdf_bytes,
            file_name=fname,
            mime="application/pdf",
            use_container_width=True,
            type="primary",
        )

        # ── Inline viewer ─────────────────────────────────────────────────
        st.markdown("### 👁️ Preview")
        b64 = base64.b64encode(pdf_bytes).decode("utf-8")
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64}" '
            f'width="100%" height="800px" '
            f'style="border:1px solid #dde3eb;border-radius:8px;" '
            f'type="application/pdf"></iframe>',
            unsafe_allow_html=True,
        )

        # ── Summary table ─────────────────────────────────────────────────
        st.markdown("### 📊 Event Summary")
        st.dataframe(pd.DataFrame([{
            "Timestamp":  e["timestamp"],
            "Status":     "🔴 FLAGGED" if e["flagged"] else "🟢 SAFE",
            "Risk":       e["risk"],
            "Confidence": f"{e['confidence']}%",
            "Alerts":     len(e.get("reasons", [])),
            "AI Summary": (ai_responses.get(i+1, "—")[:80] + "…")
                          if ai_responses.get(i+1) else "—",
        } for i, e in enumerate(events)]),
            use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

def _show_dashboard(db) -> None:
    col1, col2, col3, col4 = st.columns(4)
    try:
        total_users = int(db.collection("users").count().get()[0][0].value)
    except Exception:
        total_users = 0
    col1.metric("👥 Total Users", total_users)

    try:
        total_exams = int(db.collection("exams").count().get()[0][0].value)
    except Exception:
        total_exams = 0
    col2.metric("📋 Total Exams", total_exams)

    try:
        all_attempts = [a.to_dict() for a in db.collection("attempts").stream()]
    except Exception:
        all_attempts = []

    violation_count = sum(1 for a in all_attempts if a.get("flags", 0) > 0)
    col3.metric("🚨 Recent Violations", violation_count)

    times    = [a.get("time_spent") for a in all_attempts if a.get("time_spent")]
    avg_time = sum(times) / len(times) if times else None
    col4.metric("⏱️ Avg Time Spent", f"{int(avg_time)}s" if avg_time else "N/A")

    st.subheader("📈 Recent Activity (Last 24h)")
    _recent_activity_chart(db)


# ══════════════════════════════════════════════════════════════════════════════
#  USER MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

def _manage_users(db) -> None:
    st.header("👥 User Management")
    col1, col2 = st.columns([2, 1])
    with col1:
        search_term = st.text_input("🔍 Search users", placeholder="email, name, uid...")
    with col2:
        role_filter = st.selectbox("Role", ["All", "student", "teacher", "admin"])

    try:
        query = db.collection("users")
        if search_term:
            query = (query.where("email", ">=", search_term)
                         .where("email", "<=", search_term + "\uf8ff"))
        if role_filter != "All":
            query = query.where("role", "==", role_filter.lower())
        user_list = []
        for doc in query.stream():
            d = doc.to_dict(); d["uid"] = doc.id; user_list.append(d)
    except Exception as e:
        st.error(f"❌ Failed to load users: {e}"); return

    if user_list:
        df = pd.DataFrame(user_list)
        df["created"]    = pd.to_datetime(df.get("created_at",  pd.NaT), unit="s", errors="coerce")
        df["last_login"] = pd.to_datetime(df.get("last_login",  pd.NaT), unit="s", errors="coerce")
        for col in ["email", "name", "role"]:
            if col not in df.columns: df[col] = ""
        st.dataframe(df[["email","name","role","created","last_login"]],
                     use_container_width=True, hide_index=True,
                     column_config={
                         "role":  st.column_config.SelectboxColumn(
                             "Role", options=["student","teacher","admin"], required=True),
                         "email": st.column_config.TextColumn("Email", disabled=True),
                         "name":  st.column_config.TextColumn("Name",  disabled=True),
                     })
        selected_uids = st.multiselect(
            "Select users for bulk action", options=df["uid"].tolist(),
            format_func=lambda uid: df.loc[df["uid"]==uid,"email"].values[0]
                if not df.loc[df["uid"]==uid,"email"].empty else uid)
        ca, cb = st.columns(2)
        with ca:
            if selected_uids and st.button("🚫 Suspend Selected", type="primary"):
                for uid in selected_uids:
                    db.collection("users").document(uid).update({"suspended": True})
                st.success(f"Suspended {len(selected_uids)} users"); st.rerun()
        with cb:
            if selected_uids and st.button("✅ Unsuspend Selected"):
                for uid in selected_uids:
                    db.collection("users").document(uid).update({"suspended": False})
                st.success(f"Unsuspended {len(selected_uids)} users"); st.rerun()
    else:
        st.info("No users found matching criteria")


# ══════════════════════════════════════════════════════════════════════════════
#  EXAM MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

def _manage_exams(db) -> None:
    st.header("📋 Exam Management")
    st.caption("Active = teacher published · Inactive = teacher closed. Admins can override.")
    status_filter = st.selectbox("Filter by status", ["All","active","inactive"], index=0)
    try:
        exams = list(db.collection("exams").order_by("created_at",direction="DESCENDING").stream())
    except Exception as e:
        st.error(f"❌ {e}"); return
    if not exams:
        st.info("No exams found."); return

    filtered = []
    for doc in exams:
        exam = doc.to_dict(); exam["id"] = doc.id
        if status_filter == "All" or exam.get("status","inactive") == status_filter:
            filtered.append(exam)
    if not filtered:
        st.info(f"No exams with status '{status_filter}'."); return

    for exam in filtered:
        status = exam.get("status","inactive")
        icon   = "🟢" if status == "active" else "🔴"
        try:
            enrolled = (db.collection("attempts").where("exam_id","==",exam["id"])
                          .count().get()[0][0].value)
        except Exception:
            enrolled = 0
        with st.expander(f"{icon} {exam.get('title','Untitled')} — {status.capitalize()}"):
            c1, c2, c3 = st.columns([3,1,1])
            with c1:
                st.write(f"**Subject:** {exam.get('subject','N/A')}")
                st.write(f"**Duration:** {exam.get('duration',0)} min")
                st.write(f"**Students enrolled:** {enrolled}")
                st.write(f"**Max attempts:** {exam.get('max_attempts',1)}")
                st.write(f"**Created by:** `{exam.get('teacher_uid','—')}`")
                last = exam.get("last_status_change")
                if last:
                    st.caption(f"Last changed by **{last.get('by','—')}** at {last.get('at','—')}")
            with c2:
                if status == "inactive" and st.button("▶️ Force Activate", key=f"act_{exam['id']}"):
                    db.collection("exams").document(exam["id"]).update({
                        "status": "active",
                        "last_status_change": {
                            "by": f"admin:{st.session_state.get('user_uid','unknown')}",
                            "at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        }})
                    st.success("Activated"); st.rerun()
            with c3:
                if status == "active" and st.button("🚫 Force Close", key=f"deact_{exam['id']}"):
                    db.collection("exams").document(exam["id"]).update({
                        "status": "inactive",
                        "last_status_change": {
                            "by": f"admin:{st.session_state.get('user_uid','unknown')}",
                            "at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        }})
                    st.success("Closed"); st.rerun()
    if "edit_exam" in st.session_state:
        st.divider()
        _edit_exam_form(db, st.session_state["edit_exam"])


# ══════════════════════════════════════════════════════════════════════════════
#  ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════

def _show_analytics(db) -> None:
    st.header("📈 Analytics")
    tab1, tab2, tab3 = st.tabs(["📊 Activity","🚨 Violations","👥 Users"])
    with tab1:
        st.subheader("Activity Over Last 24 Hours")
        _recent_activity_chart(db)
    with tab2:
        st.subheader("Violation Types Breakdown")
        try:
            types_data: Dict[str,int] = {}
            for doc in db.collection("attempts").stream():
                flags = doc.to_dict().get("flags",0)
                if flags and int(flags) > 0:
                    bucket = f"{int(flags)} flag(s)"
                    types_data[bucket] = types_data.get(bucket,0) + 1
            if types_data:
                st.plotly_chart(px.pie(values=list(types_data.values()),
                                       names=list(types_data.keys()),
                                       title="Attempts by Violation Flag Count"),
                                use_container_width=True)
            else:
                st.info("No violation data found.")
        except Exception as e:
            st.error(f"❌ {e}")
    with tab3:
        st.subheader("User Role Distribution")
        try:
            role_data: Dict[str,int] = {}
            for doc in db.collection("users").stream():
                role = doc.to_dict().get("role","unknown")
                role_data[role] = role_data.get(role,0) + 1
            if role_data:
                st.plotly_chart(px.bar(x=list(role_data.keys()),
                                       y=list(role_data.values()),
                                       labels={"x":"Role","y":"Count"},
                                       title="Users by Role",
                                       color=list(role_data.keys())),
                                use_container_width=True)
            else:
                st.info("No user data found.")
        except Exception as e:
            st.error(f"❌ {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  SETTINGS
# ══════════════════════════════════════════════════════════════════════════════

def _show_settings(db) -> None:
    st.header("⚙️ System Settings")
    st.info("🔧 Settings management coming soon...")


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _recent_activity_chart(db):
    cutoff = datetime.now() - timedelta(hours=24)
    try:
        records = []
        for doc in db.collection("attempts").stream():
            ts = doc.to_dict().get("submitted_at")
            if ts is None: continue
            if hasattr(ts,"timestamp"):       dt = datetime.fromtimestamp(ts.timestamp())
            elif isinstance(ts,(int,float)):  dt = datetime.fromtimestamp(float(ts))
            elif isinstance(ts,datetime):     dt = ts
            else: continue
            if dt >= cutoff: records.append(dt)

        if not records:
            st.warning("⚠️ No submissions in the last 24 hours."); return

        df = pd.DataFrame({"timestamp": records})
        df["hour"] = df["timestamp"].dt.floor("h")
        hourly = df.groupby("hour").size().reset_index(name="events")
        all_hours = pd.date_range(
            start=cutoff.replace(minute=0,second=0,microsecond=0),
            end=datetime.now().replace(minute=0,second=0,microsecond=0), freq="h")
        full_df = pd.DataFrame({"hour":all_hours}).merge(hourly,on="hour",how="left").fillna(0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=full_df["hour"], y=full_df["events"],
                                 mode="lines+markers", name="Submissions",
                                 line=dict(color="#5ba3d9",width=2), marker=dict(size=6),
                                 fill="tozeroy", fillcolor="rgba(91,163,217,0.15)"))
        fig.update_layout(title="Exam Submissions Over Last 24 Hours",
                          xaxis_title="Time", yaxis_title="Submissions",
                          xaxis=dict(tickformat="%H:%M\n%b %d"),
                          hovermode="x unified",
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"❌ {e}")


def _edit_exam_form(db, exam):
    st.info("ℹ️ You can only override the exam status here.")
    c1, c2 = st.columns(2)
    with c1:
        st.text_input("Exam Title", value=exam.get("title",""), disabled=True)
        st.text_input("Subject",    value=exam.get("subject",""), disabled=True)
    with c2:
        st.number_input("Duration (min)",  value=int(exam.get("duration",60)),     disabled=True)
        st.number_input("Max Attempts",    value=int(exam.get("max_attempts",1)),  disabled=True)
    with st.form("admin_override_status"):
        opts    = ["active","inactive"]
        current = exam.get("status","active")
        new_status = st.selectbox("Override Status", opts,
                                  index=opts.index(current) if current in opts else 0)
        cs, cc = st.columns(2)
        with cs:
            if st.form_submit_button("💾 Apply Override", type="primary"):
                try:
                    db.collection("exams").document(exam["id"]).update({
                        "status": new_status,
                        "last_status_change": {
                            "by": f"admin:{st.session_state.get('user_uid','unknown')}",
                            "at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        }})
                    st.success(f"✅ Status → '{new_status}'")
                    del st.session_state["edit_exam"]; st.rerun()
                except Exception as e:
                    st.error(f"❌ {e}")
        with cc:
            if st.form_submit_button("❌ Cancel"):
                del st.session_state["edit_exam"]; st.rerun()