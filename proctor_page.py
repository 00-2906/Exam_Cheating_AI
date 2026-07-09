"""
proctor_page.py
────────────────────────────────────────────────────────────────────────────
Drop-in Streamlit proctoring page.
Call  show_proctor_page()  from your main app.

Requires:
    pip install streamlit streamlit-autorefresh opencv-python mediapipe
                ultralytics pynput
"""

import time
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import proctor_engine as engine


# ══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════

def _angle_color(val, caution=15, danger=25):
    a = abs(val)
    if a >= danger:  return "#ff4757"
    if a >= caution: return "#ffa502"
    return "#2ed573"


def _metric_card(label, value, unit="", color="#2ed573", sub="", big=False):
    size = "2rem" if big else "1.6rem"
    return f"""
    <div style="background:rgba(0,0,0,0.28);border:1px solid rgba(255,255,255,0.07);
                border-radius:12px;padding:14px;text-align:center;height:100%;">
        <div style="color:#6b7280;font-size:0.7rem;font-weight:700;
                    text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px;">
            {label}
        </div>
        <div style="color:{color};font-size:{size};font-weight:800;line-height:1.1;">
            {value}
            <span style="font-size:0.75rem;color:#9ca3af;font-weight:400;"> {unit}</span>
        </div>
        <div style="color:#6b7280;font-size:0.72rem;margin-top:4px;">{sub}</div>
    </div>"""


def _risk_banner(state):
    level = state["risk_level"]
    color = state["risk_color"]
    pct   = int(state["risk_score"] * 100)
    icon  = {"Safe": "✅", "Caution": "⚠️", "Danger": "🚨"}.get(level, "✅")
    alert_txt = state["alerts"][0] if state["alerts"] else "All clear"
    bg = {"Safe":   "rgba(46,213,115,0.08)",
          "Caution":"rgba(255,165,2,0.12)",
          "Danger": "rgba(255,71,87,0.15)"}.get(level, "rgba(46,213,115,0.08)")

    st.markdown(f"""
    <div style="background:{bg};border:2px solid {color};border-radius:14px;
                padding:16px 22px;margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <div>
                <span style="color:{color};font-size:1.7rem;font-weight:800;">
                    {icon} {level.upper()}
                </span><br>
                <span style="color:#9ca3af;font-size:.84rem;">
                    Risk score: {pct}% &nbsp;•&nbsp; {alert_txt}
                </span>
            </div>
            <div style="color:#2ed573;font-weight:700;">● LIVE</div>
        </div>
        <div style="background:rgba(255,255,255,0.08);border-radius:6px;
                    height:7px;margin-top:10px;">
            <div style="background:{color};width:{pct}%;height:7px;
                        border-radius:6px;transition:width .4s;"></div>
        </div>
    </div>""", unsafe_allow_html=True)


def _head_pose_row(state):
    c1, c2, c3 = st.columns(3)
    yaw, pitch, roll = state["yaw"], state["pitch"], state["roll"]
    with c1:
        st.markdown(_metric_card(
            "Head Yaw", f"{yaw:+.1f}", "°",
            _angle_color(yaw, 15, 30), "Left ← → Right"
        ), unsafe_allow_html=True)
    with c2:
        st.markdown(_metric_card(
            "Head Pitch", f"{pitch:+.1f}", "°",
            _angle_color(pitch, 15, 25), "Up ↑ ↓ Down"
        ), unsafe_allow_html=True)
    with c3:
        st.markdown(_metric_card(
            "Head Roll", f"{roll:+.1f}", "°",
            _angle_color(roll, 20, 35), "Tilt"
        ), unsafe_allow_html=True)


def _sensor_row(state):
    c1, c2, c3 = st.columns(3)
    gr  = state.get("gaze_ratio", 0)
    gd  = state.get("gaze_dir", "Center")
    nf  = state.get("num_faces", 0)
    kps = state.get("keys_per_sec", 0)
    gc  = "#ff4757" if gr > .28 else "#ffa502" if gr > .15 else "#2ed573"
    fc  = "#ff4757" if nf != 1  else "#2ed573"
    kc  = "#ff4757" if kps > 8  else "#ffa502" if kps > 4 else "#2ed573"
    fs  = "Normal" if nf == 1 else ("No face!" if nf == 0 else f"{nf} faces!")
    total_keys = state.get("total_keys", 0)
    with c1:
        st.markdown(_metric_card("Gaze",     gd,         "", gc, f"deviation {gr:.2f}"), unsafe_allow_html=True)
    with c2:
        st.markdown(_metric_card("Faces",    str(nf),    "detected", fc, fs),             unsafe_allow_html=True)
    with c3:
        st.markdown(_metric_card("Keys/sec", f"{kps:.1f}", "kps", kc,
                                 f"{total_keys} total"),                          unsafe_allow_html=True)


def _cumulative_row(state):
    st.markdown("#### 📈 Cumulative Session Stats")
    cols = st.columns(7)
    
    # Safely extract values with defaults
    head_turns = int(state.get("head_turns", 0))
    gaze_off_sec = float(state.get("gaze_off_sec", 0))
    copy_paste = int(state.get("copy_paste", 0))
    tab_switches = int(state.get("tab_switches", 0))
    window_losses = int(state.get("window_losses", 0))
    phone_detected = bool(state.get("phone_detected", False))
    head_roll = float(state.get("roll", 0))  # Add head roll from current state
    
    items = [
        ("Head Turns",   head_turns,          8,  3,  ""),
        ("Gaze Away",    f"{gaze_off_sec:.0f}", 30, 5, "sec"),
        ("Copy/Paste",   copy_paste,           3,  1,  ""),
        ("Tab Switches", tab_switches,         3,  1,  ""),
        ("Head Roll",    f"{abs(head_roll):.1f}", 30, 15, "°"),  # New metric
        ("Win. Losses",  window_losses,        3,  1,  ""),
        ("Phone",        "YES" if phone_detected else "NO", 1, 0, ""),
    ]
    for col, (label, val, d_thresh, c_thresh, unit) in zip(cols, items):
        try:
            n = int(float(str(val).replace("YES","1").replace("NO","0")))
        except Exception:
            n = 0
        color = "#ff4757" if n >= d_thresh else "#ffa502" if n >= c_thresh else "#2ed573"
        if label == "Phone":
            color = "#ff4757" if phone_detected else "#2ed573"
        if label == "Gaze Away":
            try:
                gaze_val = float(str(val).split()[0])
                color = "#ff4757" if gaze_val >= 30 else "#ffa502" if gaze_val >= 5 else "#2ed573"
            except Exception:
                color = "#2ed573"
        if label == "Head Roll":
            try:
                roll_val = float(str(val).split()[0])
                color = "#ff4757" if roll_val >= 30 else "#ffa502" if roll_val >= 15 else "#2ed573"
            except Exception:
                color = "#2ed573"
        with col:
            st.markdown(
                f"<div style='text-align:center;background:rgba(0,0,0,0.22);"
                f"border-radius:10px;padding:10px 4px;'>"
                f"<div style='color:#6b7280;font-size:.68rem;font-weight:700;"
                f"text-transform:uppercase;'>{label}</div>"
                f"<div style='color:{color};font-size:1.7rem;font-weight:800;'>"
                f"{val}<span style='font-size:.75rem;color:#9ca3af;'> {unit}</span></div>"
                f"</div>",
                unsafe_allow_html=True
            )


def _alerts_panel(state):
    alerts = state["alerts"]
    if not alerts:
        return
    for a in alerts:
        st.markdown(
            f"<div style='background:rgba(255,71,87,0.10);border-left:3px solid #ff4757;"
            f"padding:7px 14px;margin:3px 0;border-radius:5px;"
            f"color:#ff4757;font-size:.85rem;'>🚨 {a}</div>",
            unsafe_allow_html=True
        )


def _mini_chart(label, history, color="#2ed573"):
    """Simple ASCII-style sparkline using st.line_chart."""
    if not history:
        return
    import pandas as pd
    df = pd.DataFrame({label: history})
    st.markdown(f"<div style='color:#6b7280;font-size:.72rem;margin-top:4px;'>{label}</div>",
                unsafe_allow_html=True)
    st.line_chart(df, height=60, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  MAIN PAGE
# ══════════════════════════════════════════════════════════════════════════

def show_proctor_page(exam_title: str = "Exam",
                      on_flag=None,
                      show_camera: bool = True,
                      refresh_ms: int = 1000):
    """
    Render the full proctoring dashboard.

    Parameters
    ----------
    exam_title  : str   — shown at the top
    on_flag     : callable(flag_dict) | None
                  called (in the main thread) each time a new flag is raised
    show_camera : bool  — whether to show the annotated camera feed
    refresh_ms  : int   — Streamlit autorefresh interval in milliseconds
    """

    # ── Auto-refresh (drives the live updates) ────────────────────────────
    st_autorefresh(interval=refresh_ms, key="proctor_autorefresh")

    # ── Start engine once ─────────────────────────────────────────────────
    if "proctor_started" not in st.session_state:
        engine.reset_counts()
        engine.start(camera_index=0)
        st.session_state.proctor_started     = True
        st.session_state.proctor_flags       = []
        st.session_state.proctor_last_flag_t = 0.0

    # ── Read current state ────────────────────────────────────────────────
    s = engine.get_state()

    # ── Error guard ───────────────────────────────────────────────────────
    if s["error"]:
        st.error(f"❌ Proctoring error: {s['error']}")
        return

    if not s["running"]:
        st.info("⏳ Proctoring engine starting…")
        return

    # ── Flag generation (main thread, safe) ──────────────────────────────
    now = time.time()
    suspicious = (
        s["num_faces"] != 1 or
        abs(s["yaw"])   > 35 or
        s["gaze_ratio"] > 0.35
    )
    if suspicious and (now - st.session_state.proctor_last_flag_t > 5):
        reason = (
            f"No face detected"            if s["num_faces"] == 0 else
            f"Multiple faces ({s['num_faces']})" if s["num_faces"] > 1 else
            f"Head turned {s['yaw']:+.1f}°" if abs(s["yaw"]) > 35 else
            "Looking away from screen"
        )
        flag = {
            "timestamp":   time.strftime("%H:%M:%S"),
            "reason":      reason,
            "yaw":         s["yaw"],
            "pitch":       s["pitch"],
            "gaze_ratio":  s["gaze_ratio"],
            "num_faces":   s["num_faces"],
            "risk_score":  s["risk_score"],
        }
        st.session_state.proctor_flags.append(flag)
        st.session_state.proctor_last_flag_t = now
        if callable(on_flag):
            on_flag(flag)

    # ══════════════════════════════════════════════════════════════════════
    #  RENDER
    # ══════════════════════════════════════════════════════════════════════

    st.markdown(f"## 🎥 Live Proctoring — {exam_title}")

    # ── Camera feed + risk banner side by side ────────────────────────────
    if show_camera and s["frame_jpeg"]:
        cam_col, dash_col = st.columns([1, 1.6])
        with cam_col:
            st.image(s["frame_jpeg"], channels="BGR",
                     caption=f"📷 Live feed  •  {s['fps']} fps",
                     use_column_width=True)
        with dash_col:
            _risk_banner(s)
            _alerts_panel(s)
    else:
        _risk_banner(s)
        _alerts_panel(s)

    st.markdown("---")

    # ── Head pose row ─────────────────────────────────────────────────────
    _head_pose_row(s)
    st.markdown("<div style='margin-top:8px'></div>", unsafe_allow_html=True)

    # ── Sensors row ───────────────────────────────────────────────────────
    _sensor_row(s)
    st.markdown("---")

    # ── Cumulative stats ──────────────────────────────────────────────────
    _cumulative_row(s)
    st.markdown("---")

    # ── Mini angle charts ─────────────────────────────────────────────────
    with st.expander("📊 Angle History (last 60 samples)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1: _mini_chart("Yaw °",        s["yaw_history"])
        with c2: _mini_chart("Pitch °",      s["pitch_history"])
        with c3: _mini_chart("Gaze ratio",   s["gaze_history"])

    # ── Flags log ─────────────────────────────────────────────────────────
    flags = st.session_state.proctor_flags
    if flags:
        with st.expander(f"⚠️ Proctoring Flags ({len(flags)})", expanded=True):
            for f in reversed(flags[-20:]):   # newest first, max 20
                st.markdown(
                    f"<div style='background:rgba(255,71,87,0.10);"
                    f"border-left:3px solid #ff4757;padding:7px 14px;"
                    f"margin:3px 0;border-radius:5px;font-size:.84rem;'>"
                    f"🚨 <strong>{f['timestamp']}</strong> — {f['reason']} "
                    f"&nbsp;|&nbsp; Yaw {f['yaw']:+.1f}° "
                    f"Gaze {f['gaze_ratio']:.2f} "
                    f"Faces {f['num_faces']}"
                    f"</div>",
                    unsafe_allow_html=True
                )

    return flags   # caller can use this to save to DB


# ══════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST  —  run:  streamlit run proctor_page.py
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    st.set_page_config(
        page_title="ExamShield Proctoring",
        page_icon="🛡️",
        layout="wide",
    )
    st.markdown("""
    <style>
    body, .stApp { background:#0f0f13; color:#e5e7eb; }
    </style>
    """, unsafe_allow_html=True)

    show_proctor_page(exam_title="Test Session")