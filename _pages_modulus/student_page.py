import sys, os, io

from proctor_engine import detect_with_model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Windows UTF-8 fix
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "buffer") and not isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "buffer") and not isinstance(sys.stderr, io.TextIOWrapper):
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass

import streamlit as st
from streamlit_autorefresh import st_autorefresh
from firebase_admin import firestore
from google.cloud.firestore_v1.base_query import FieldFilter
import time
import pandas as pd
import cv2
import joblib
import numpy as np
import warnings
import threading
import streamlit.components.v1 as components

# ── Safe print ────────────────────────────────────────────────────────────
def _safe_print(*args, **kwargs):
    try:
        print(*args, **kwargs)
    except (ValueError, OSError):
        pass


# ── Import exam_monitor ───────────────────────────────────────────────────
try:
    from exam_monitor import CameraMonitor, KeyboardMonitor, get_all_features, MODEL_FEATURES
    HAS_EXAM_MONITOR = True
except ImportError as e:
    st.error(f"exam_monitor import failed: {e}")
    HAS_EXAM_MONITOR = False
    CameraMonitor    = None
    KeyboardMonitor  = None
    MODEL_FEATURES   = []

# ── Load AI Model ─────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models", "model.pkl"
)
model     = None
THRESHOLD = 0.5
FEATURES  = MODEL_FEATURES if HAS_EXAM_MONITOR else []

if os.path.exists(MODEL_PATH):
    try:
        bundle = joblib.load(MODEL_PATH)
        if isinstance(bundle, dict):
            for _key in ("model", "estimator", "classifier", "clf"):
                if _key in bundle and hasattr(bundle[_key], "predict"):
                    model = bundle[_key]
                    break
            THRESHOLD = bundle.get("threshold", 0.5)
            FEATURES  = bundle.get("features",  FEATURES)
        elif hasattr(bundle, "predict"):
            model = bundle
        if model:
            _safe_print(f"AI model loaded | threshold={THRESHOLD}")
    except Exception as e:
        _safe_print(f"Model load error: {e}")
else:
    _safe_print(f"Model not found at {MODEL_PATH} — using rule-based detection only.")

QUERY_TIMEOUT = 60

# ── Thread-safe shared state ──────────────────────────────────────────────
_SHARED: dict = {
    "flags":          [],
    "last_flag_time": 0.0,
    "lock":           threading.Lock(),
}

def _add_flag(timestamp: str, probability: float, reason: str) -> None:
    with _SHARED["lock"]:
        _SHARED["flags"].append({
            "timestamp":   timestamp,
            "probability": probability,
            "cheating":    True,
            "reason":      reason,
        })

def _get_flags() -> list:
    with _SHARED["lock"]:
        return list(_SHARED["flags"])

def _reset_shared() -> None:
    with _SHARED["lock"]:
        _SHARED["flags"]          = []
        _SHARED["last_flag_time"] = 0.0


# ── Background camera thread ──────────────────────────────────────────────
def _camera_loop(cam, kbd, ml_model, stop_event):
    """
    Continuously captures frames from webcam and runs proctoring logic.
    Runs in a daemon thread — completely independent of Streamlit reruns.
    Stops only when stop_event.set() is called (on Submit or Logout).
    Writes logs continuously during runtime to prevent data loss on crashes.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        _safe_print("Background thread: camera could not be opened.")
        return

    from exam_monitor import CheatingLogger, detect_with_model
    logger    = CheatingLogger("cheating_log.txt")
    LOG_EVERY = 10
    last_log  = time.time()

    EVAL_EVERY = 5
    last_eval  = time.time()

    RISK_ORDER = {"SAFE": 0, "CAUTIOUS": 1, "WARNING": 2, "DANGER": 3}

    session = {
        "flagged":    False,
        "confidence": 0.0,
        "risk_level": "SAFE",
        "reasons":    [],
        "shap":       {},
        "features": {
            "head_turns":          0,
            "gaze_off_screen_sec": 0.0,
            "tab_switch_count":    0,
            "window_focus_loss":   0,
            "keyboard_idle_sec":   0.0,
            "copy_paste_events":   0,
            "phone_detected":      0,
            "multiple_faces":      0,
        }
    }

    def update_session(flag, confidence, reason, features, risk_level, reasons, shap):
        if flag:
            session["flagged"] = True
        if confidence > session["confidence"]:
            session["confidence"] = confidence
        if RISK_ORDER.get(risk_level, 0) > RISK_ORDER.get(session["risk_level"], 0):
            session["risk_level"] = risk_level
        for r in reasons:
            if r not in session["reasons"]:
                session["reasons"].append(r)
                
        # 1. Try standard update from the model's features dictionary
        if isinstance(features, dict):
            for k in session["features"]:
                val = features.get(k, 0)
                if val > session["features"][k]:
                    session["features"][k] = val

        # 2. DIRECT SYNC MAP: Force-map your verified working camera stats directly into session features
        try:
            detailed = cam.get_detailed_stats() if hasattr(cam, 'get_detailed_stats') else {}
            
            if "head_turn_count" in detailed:
                session["features"]["head_turns"] = max(session["features"]["head_turns"], detailed["head_turn_count"])
            if "gaze_off_count" in detailed:
                session["features"]["gaze_off_screen_sec"] = max(session["features"]["gaze_off_screen_sec"], detailed["gaze_off_count"])
            if "phone_detected" in detailed:
                session["features"]["phone_detected"] = max(session["features"]["phone_detected"], int(detailed["phone_detected"]))
        except Exception as e:
            _safe_print(f"Sync error in update_session mapping: {e}")

        for k, v in shap.items():
            if k not in session["shap"] or abs(v) > abs(session["shap"][k]):
                session["shap"][k] = v

    _safe_print("Background camera thread started.")

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        try:
            cam.process_frame(frame)
            live = cam.live
            now  = time.time()

            # 1. Rule-based flagging (Checked every frame)
            suspicious = (
                live.num_faces != 1 or
                abs(live.yaw) > 35 or
                live.gaze_ratio > 0.35
            )
            with _SHARED["lock"]:
                last_t = _SHARED["last_flag_time"]

            if suspicious and (now - last_t > 5):
                with _SHARED["lock"]:
                    _SHARED["last_flag_time"] = now
                _add_flag(
                    timestamp=time.strftime("%H:%M:%S"),
                    probability=0.9,
                    reason=(
                        "No face detected"                   if live.num_faces == 0 else
                        f"Multiple faces ({live.num_faces})" if live.num_faces > 1 else
                        f"Head turned {live.yaw:+.1f}°"      if abs(live.yaw) > 35 else
                        "Gaze away from screen"
                    )
                )

            # 2. ML-based flagging (Evaluated every 5 seconds)
            if ml_model and kbd and (now - last_eval >= EVAL_EVERY):
                last_eval = now
                try:
                    all_feat = get_all_features(cam, kbd)
                    row = pd.DataFrame(
                        [{f: all_feat.get(f, 0) for f in FEATURES}]
                    )[FEATURES]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        prob = ml_model.predict_proba(row)[0][1]

                    if prob >= THRESHOLD:
                        with _SHARED["lock"]:
                            last_t2 = _SHARED["last_flag_time"]
                        if now - last_t2 > 5:
                            with _SHARED["lock"]:
                                _SHARED["last_flag_time"] = now
                            _add_flag(
                                timestamp=time.strftime("%H:%M:%S"),
                                probability=round(prob, 3),
                                reason=f"ML model detected cheating ({prob:.0%} confidence)"
                            )
                except Exception as e:
                    _safe_print(f"ML eval error in thread: {e}")

            # 3. Periodic log check updates (Runs every 10 seconds)
            if now - last_log >= LOG_EVERY:
                last_log = now
                try:
                    # FIXED
                    flag, confidence, reason, features, risk_level, reasons, shap, lime = detect_with_model(cam, kbd)
                    update_session(flag, confidence, reason, features, risk_level, reasons, shap)
                    
                    logger.log_detection(
                        session["flagged"],
                        session["confidence"],
                        reason if reason else "Periodic log interval",
                        session["features"],
                        session["risk_level"],
                        session["reasons"],
                        cam.get_detailed_stats(),
                        session["shap"]
                    )
                    if hasattr(logger, "flush"):
                        logger.flush()
                except Exception as e:
                    _safe_print(f"Periodic log intermediate write error: {e}")

        except Exception as e:
            _safe_print(f"Frame processing error in thread: {e}")

        time.sleep(0.033)  # Maintain ~30 fps rate limit

    # ── OUTSIDE LOOP: Final wrap-up run record saved when stop_event is flagged ──
    try:
        # FIXED
        flag, confidence, reason, features, risk_level, reasons, shap, lime = detect_with_model(cam, kbd)
        update_session(flag, confidence, reason, features, risk_level, reasons, shap)
        
        logger.log_detection(
            session["flagged"],
            session["confidence"],
            "Final Session Summary",
            session["features"],
            session["risk_level"],
            session["reasons"],
            cam.get_detailed_stats(),
            session["shap"]
        )
        _safe_print(
            f"Final wrap-up summary written: {session['risk_level']} | flagged={session['flagged']}"
        )
    except Exception as e:
        _safe_print(f"Final summary log write error: {e}")

    # Safe resource cleanup
    cap.release()
    try:
        logger.close()
    except AttributeError:
        if hasattr(logger, "flush"):
            logger.flush()
    except Exception:
        pass

# ── Session state init ────────────────────────────────────────────────────
def init_monitor_state() -> None:
    defaults = {
        "camera_monitor":    None,
        "keyboard_monitor":  None,
        "monitoring_active": False,
        "window_start_time": None,
        "eval_history":      [],
        "last_eval_time":    time.time(),
        "stop_event":        None,
        "cam_thread":        None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Sidebar ───────────────────────────────────────────────────────────────
def sidebar() -> str:
    with st.sidebar:
        st.markdown("""
        <div class='logo-row'>
            <span class='logo-icon'>🛡️</span>
            <span class='logo-text'>ExamShield AI</span>
        </div>""", unsafe_allow_html=True)
        st.markdown(
            f"<div style='color:#6b7280;font-size:0.8rem;margin-bottom:1rem;'>"
            f"👤 {st.session_state.user_name}<br>"
            f"<span style='color:#2ed573;font-size:0.7rem;text-transform:uppercase;"
            f"font-weight:700;'>Student</span></div>",
            unsafe_allow_html=True
        )
        choice = st.radio("Navigation",
            ["🏠 Home", "🔑 Join Exam", "📝 Take Exam", "📊 My Results"],
            label_visibility="collapsed")
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            stop_monitor()
            _reset_shared()
            st.session_state.clear()
            st.rerun()
    return choice  # type: ignore[return-value]


# ── Stop monitor ─────────────────────────────────────────────────────────
def stop_monitor() -> None:
    stop_event = st.session_state.get("stop_event")
    if stop_event and not stop_event.is_set():
        stop_event.set()

    cam_thread = st.session_state.get("cam_thread")
    if cam_thread and cam_thread.is_alive():
        cam_thread.join(timeout=3)

    try:
        cam = st.session_state.get("camera_monitor")
        if cam:
            t = threading.Thread(target=cam.reset, daemon=True)
            t.start()
            t.join(timeout=2)
    except Exception as e:
        _safe_print(f"Camera stop error: {e}")

    try:
        kbd = st.session_state.get("keyboard_monitor")
        if kbd:
            t = threading.Thread(target=kbd.stop_logging, daemon=True)
            t.start()
            t.join(timeout=2)
    except Exception as e:
        _safe_print(f"Keyboard stop error: {e}")

    st.session_state.monitoring_active = False
    st.session_state.camera_monitor    = None
    st.session_state.keyboard_monitor  = None
    st.session_state.stop_event        = None
    st.session_state.cam_thread        = None


# ── Firestore query with timeout ──────────────────────────────────────────
def _firestore_query_with_timeout(query_func, timeout=QUERY_TIMEOUT):
    result_holder: list = [None]
    error_holder:  list = [None]

    def query_thread():
        try:
            result_holder[0] = list(query_func())
        except Exception as e:
            error_holder[0] = str(e)

    t = threading.Thread(target=query_thread, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if t.is_alive():
        return None, f"Query timed out after {timeout} seconds."
    if error_holder[0]:
        return None, error_holder[0]
    return result_holder[0] or [], None


# ── Live dashboard ────────────────────────────────────────────────────────
def _render_dashboard(live, kbd, cam=None) -> None:
    level = live.risk_level
    color = live.risk_color
    pct   = int(live.risk_score * 100)

    st.markdown(f"""
    <div style="background:{'rgba(255,71,87,0.15)' if level=='Danger'
                             else 'rgba(255,165,2,0.12)' if level=='Caution'
                             else 'rgba(46,213,115,0.1)'};
                border:2px solid {color};border-radius:12px;
                padding:16px 20px;margin:10px 0;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <div>
                <span style="color:#9ca3af;font-size:0.85rem;">
                    Risk score: {pct}%
                    {"  •  " + live.alerts[0] if live.alerts else "  •  All clear"}
                </span>
            </div>
            <div style="text-align:right;">
                <div style="color:#2ed573;font-weight:700;font-size:1rem;">● LIVE</div>
            </div>
        </div>
        <div style="background:rgba(255,255,255,0.1);border-radius:4px;
                    height:6px;margin-top:10px;">
            <div style="background:{color};width:{pct}%;height:6px;
                        border-radius:4px;transition:width 0.3s;"></div>
        </div>
    </div>""", unsafe_allow_html=True)

    def _angle_color(val, caution, danger):
        a = abs(val)
        if a >= danger:  return "#ff4757"
        if a >= caution: return "#ffa502"
        return "#2ed573"

    def _metric_box(label, value, unit, color, sub=""):
        return f"""
        <div style="background:rgba(0,0,0,0.25);border:1px solid rgba(255,255,255,0.08);
                    border-radius:10px;padding:12px 14px;text-align:center;">
            <div style="color:#6b7280;font-size:0.72rem;font-weight:700;
                        text-transform:uppercase;letter-spacing:0.05em;">{label}</div>
            <div style="color:{color};font-size:1.6rem;font-weight:800;
                        margin:4px 0;line-height:1;">{value}<span
                style="font-size:0.8rem;font-weight:400;color:#9ca3af;"> {unit}</span>
            </div>
            <div style="color:#6b7280;font-size:0.75rem;">{sub}</div>
        </div>"""

    pitch_col = _angle_color(live.pitch, 15, 25)
    roll_col  = _angle_color(live.roll,  20, 35)
    gaze_col  = "#ff4757" if live.gaze_ratio > 0.28 else \
                "#ffa502" if live.gaze_ratio > 0.15 else "#2ed573"
    face_col  = "#ff4757" if live.num_faces != 1 else "#2ed573"

    burst_kps  = kbd.get_burst_kps() if kbd else 0.0
    kbd_col    = "#ff4757" if burst_kps > 8 else \
                 "#ffa502" if burst_kps > 4 else "#2ed573"
    total_keys = len(kbd.key_logs) if kbd else 0

    phone_detected = bool(getattr(cam, 'phone_detected', 0)) if cam else False
    phone_col      = "#ff4757" if phone_detected else "#2ed573"

    cols = st.columns(2)
    with cols[0]:
        st.markdown(_metric_box("Head Pitch", f"{live.pitch:+.1f}", "°",
                                pitch_col, "Up ^ v Down"), unsafe_allow_html=True)
    with cols[1]:
        st.markdown(_metric_box("Head Roll", f"{live.roll:+.1f}", "°",
                                roll_col, "Tilt"), unsafe_allow_html=True)

    st.markdown("<div style='margin-top:8px'></div>", unsafe_allow_html=True)
    cols2 = st.columns(4)
    with cols2[0]:
        st.markdown(_metric_box("Gaze", live.gaze_dir, "", gaze_col,
                                f"deviation {live.gaze_ratio:.2f}"), unsafe_allow_html=True)
    with cols2[1]:
        st.markdown(_metric_box("Faces", str(live.num_faces), "detected", face_col,
                                "Normal"   if live.num_faces == 1 else
                                "Missing"  if live.num_faces == 0 else
                                "Multiple!"), unsafe_allow_html=True)
    with cols2[2]:
        st.markdown(_metric_box("Keys/sec", f"{burst_kps:.1f}", "kps", kbd_col,
                                f"{total_keys} total keys"), unsafe_allow_html=True)
    with cols2[3]:
        st.markdown(_metric_box("Phone", "YES" if phone_detected else "NO", "",
                                phone_col,
                                "⚠️ Detected!" if phone_detected else "Not detected"),
                    unsafe_allow_html=True)

    if live.alerts:
        for a in live.alerts:
            st.markdown(
                f"<div style='background:rgba(255,71,87,0.1);border-left:3px solid #ff4757;"
                f"padding:6px 12px;margin:4px 0;border-radius:4px;"
                f"color:#ff4757;font-size:0.85rem;'>{a}</div>",
                unsafe_allow_html=True)


# ── Cumulative stats panel ────────────────────────────────────────────────
def _render_cumulative_stats(cam, kbd) -> None:
    if cam is None:
        return
    cam_feat = cam.get_camera_features()
    kbd_feat = kbd.get_keyboard_features() if kbd else {}

    st.markdown("#### 📈 Cumulative Session Stats")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        ht    = cam_feat.get("head_turns", 0)
        color = "#ff4757" if ht >= 8 else "#ffa502" if ht >= 3 else "#2ed573"
        st.markdown(
            f"<div style='text-align:center;padding:8px;background:rgba(0,0,0,0.2);"
            f"border-radius:8px;'><div style='color:#6b7280;font-size:0.75rem;'>Head Turns</div>"
            f"<div style='color:{color};font-size:1.8rem;font-weight:800;'>{ht}</div></div>",
            unsafe_allow_html=True)
    with c2:
        gs    = round(cam_feat.get("gaze_off_screen_sec", 0))
        color = "#ff4757" if gs >= 30 else "#ffa502" if gs >= 5 else "#2ed573"
        st.markdown(
            f"<div style='text-align:center;padding:8px;background:rgba(0,0,0,0.2);"
            f"border-radius:8px;'><div style='color:#6b7280;font-size:0.75rem;'>Gaze Away (s)</div>"
            f"<div style='color:{color};font-size:1.8rem;font-weight:800;'>{gs}</div></div>",
            unsafe_allow_html=True)
    with c3:
        ts    = kbd_feat.get("tab_switch_count", 0)
        color = "#ff4757" if ts >= 3 else "#ffa502" if ts >= 1 else "#2ed573"
        st.markdown(
            f"<div style='text-align:center;padding:8px;background:rgba(0,0,0,0.2);"
            f"border-radius:8px;'><div style='color:#6b7280;font-size:0.75rem;'>Tab Switches</div>"
            f"<div style='color:{color};font-size:1.8rem;font-weight:800;'>{ts}</div></div>",
            unsafe_allow_html=True)
    with c4:
        phone = cam_feat.get("phone_detected", 0)
        color = "#ff4757" if phone else "#2ed573"
        st.markdown(
            f"<div style='text-align:center;padding:8px;background:rgba(0,0,0,0.2);"
            f"border-radius:8px;'><div style='color:#6b7280;font-size:0.75rem;'>Phone Detected</div>"
            f"<div style='color:{color};font-size:1.8rem;font-weight:800;'>{'YES' if phone else 'NO'}</div></div>",
            unsafe_allow_html=True)

# ── Copy/paste JS blocker ─────────────────────────────────────────────────
def _inject_copy_paste_blocker() -> None:
    components.html(
        """
        <script>
        (function() {
            var target = window;
            try { target = window.top; } catch(e) {}

            function blockEvent(e) {
                e.preventDefault();
                e.stopPropagation();
                alert("Copying and pasting is strictly prohibited during this exam!");
            }

            function attachTo(doc) {
                try {
                    ['copy', 'cut', 'paste'].forEach(function(evt) {
                        doc.addEventListener(evt, blockEvent, true);
                    });
                } catch(e) {}
            }

            attachTo(target.document);

            try {
                target.document.querySelectorAll('iframe').forEach(function(f) {
                    try { attachTo(f.contentDocument); } catch(e) {}
                });
            } catch(e) {}

            try {
                new MutationObserver(function(mutations) {
                    mutations.forEach(function(m) {
                        m.addedNodes.forEach(function(node) {
                            if (node.nodeName === 'IFRAME') {
                                node.addEventListener('load', function() {
                                    try { attachTo(node.contentDocument); } catch(e) {}
                                });
                            }
                        });
                    });
                }).observe(target.document.body, { childList: true, subtree: true });
            } catch(e) {}
        })();
        </script>
        """,
        height=0,
    )


# ── Home ──────────────────────────────────────────────────────────────────
def _home(db) -> None:
    name = st.session_state.user_name
    st.markdown(f"""
    <div class='page-header'>
        <h1>👋 Welcome, {name}</h1>
        <p>Your ExamShield AI student portal</p>
    </div>""", unsafe_allow_html=True)

    uid = st.session_state.user_uid
    attempts = []
    try:
        with st.spinner("Loading your stats…"):
            query_func = lambda: (
                db.collection("attempts")
                .where("student_uid", "==", uid)
                .limit(50)
                .stream()
            )
            results, error = _firestore_query_with_timeout(query_func)
            if error:
                st.warning(f"⚠️ {error}")
            else:
                attempts = list(results or [])
    except Exception as e:
        st.warning(f"Could not load stats: {e}")

    scores         = [a.to_dict().get("score", 0) for a in attempts]
    avg_score      = f"{sum(scores)/len(scores):.1f}" if scores else "—"
    clean_sessions = sum(1 for a in attempts if a.to_dict().get("flags", 0) == 0)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-num">{len(attempts)}</div>'
                    f'<div class="metric-label">Exams Taken</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-num">{avg_score}</div>'
                    f'<div class="metric-label">Avg Score</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-num">{clean_sessions}</div>'
                    f'<div class="metric-label">Clean Sessions</div></div>', unsafe_allow_html=True)

    st.markdown("""
    <br>
    <div class='shield-card'>
        <h3>📌 How to take an exam</h3>
        <ol style='color:#9ca3af;line-height:2.2;'>
            <li><strong>Join Exam</strong> — Enter your exam code</li>
            <li><strong>Take Exam</strong> — Start when ready</li>
            <li><strong>Allow Access</strong> — Camera monitoring starts</li>
            <li><strong>Complete Test</strong> — Answer all questions</li>
            <li><strong>Submit</strong> — Monitoring stops on submit</li>
        </ol>
    </div>""", unsafe_allow_html=True)


# ── Join Exam ─────────────────────────────────────────────────────────────
def _join(db) -> None:
    st.markdown("""
    <div class='page-header'>
        <h1>🔑 Join Exam</h1>
        <p>Enter the exam code provided by your teacher</p>
    </div>""", unsafe_allow_html=True)

    if st.session_state.get("exam_submitted"):
        st.warning("⚠️ This exam has already been submitted and cannot be taken again.")
        st.markdown(
            "<div style='background:rgba(255,71,87,0.1);border-left:4px solid #ff4757;"
            "padding:16px;border-radius:6px;margin-top:12px;color:#ff4757;'>"
            "🔒 Your answers have been recorded. Please check <strong>My Results</strong> "
            "for your score.</div>",
            unsafe_allow_html=True
        )
        return

    code = st.text_input("Exam Join Code", placeholder="e.g. ABC123", max_chars=10).strip().upper()

    if st.button("🔍 Find Exam", use_container_width=True):
        if not code:
            st.warning("⚠️ Please enter an exam code.")
            return
        try:
            with st.spinner("Searching for exam…"):
                query_func = lambda: db.collection("exams").where(
                    filter=FieldFilter("join_code", "==", code)
                ).limit(1).stream()
                results, error = _firestore_query_with_timeout(query_func, timeout=QUERY_TIMEOUT)
                if error:
                    st.error(f"❌ Database error: {error}")
                    return
                results = results or []
        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")
            return

        if not results:
            st.error("❌ Invalid code. Please check and try again.")
        else:
            exam_doc = results[0]
            d        = exam_doc.to_dict()
            if not d.get("active", True):
                st.error("❌ Exam is closed. Contact your instructor.")
            else:
                st.session_state.active_exam       = {"id": exam_doc.id, **d}
                st.session_state.exam_answers      = {}
                st.session_state.exam_submitted    = False
                st.session_state.exam_start        = time.time()
                st.session_state.eval_history      = []
                st.session_state.monitoring_active = False
                _reset_shared()
                st.markdown(f"""
                <div style='background:rgba(46,213,115,0.1);border-left:4px solid #2ed573;
                            padding:12px;border-radius:4px;'>
                    ✅ <strong>Exam found!</strong><br><br>
                    <strong>{d.get('title', 'Exam')}</strong><br>
                    Subject: {d.get('subject','—')} | Duration: {d.get('duration')} minutes<br><br>
                    👉 Go to <strong>Take Exam</strong> to begin.
                </div>""", unsafe_allow_html=True)


# ── Submit Exam ───────────────────────────────────────────────────────────
def _submit_exam(db, exam: dict) -> None:
    questions     = exam.get("questions", [])
    answers       = st.session_state.exam_answers
    elapsed       = int(time.time() - (st.session_state.exam_start or time.time()))
    current_flags = _get_flags()

    score = 0
    total = sum(q.get("marks", 1) for q in questions)
    for i, q in enumerate(questions):
        if q.get("type") in ["MCQ", "True/False"]:
            if (str(answers.get(str(i), "")).strip().upper() ==
                    str(q.get("correct", "")).strip().upper()):
                score += q.get("marks", 1)

    cheating_count = sum(1 for f in current_flags if f["cheating"])

    try:
        db.collection("attempts").add({
            "exam_id":            exam["id"],
            "exam_title":         exam.get("title", ""),
            "student_uid":        st.session_state.user_uid,
            "student_name":       st.session_state.user_name,
            "answers":            {str(k): v for k, v in answers.items()},
            "score":              score,
            "total":              total,
            "flags":              cheating_count,
            "flag_details":       current_flags,
            "evaluation_history": st.session_state.eval_history,
            "time_spent":         elapsed,
            "submitted_at":       firestore.SERVER_TIMESTAMP,
        })
    except Exception as e:
        st.session_state.exam_submitted = False  
        st.error(f"❌ Failed to save result: {e}")
        return

    st.session_state.active_exam = None
    _reset_shared()

    pct   = (score / total * 100) if total > 0 else 0
    grade = ("A" if pct >= 90 else "B" if pct >= 75 else
             "C" if pct >= 60 else "D" if pct >= 50 else "F")

    st.markdown(f"""
    <div class='shield-card' style='text-align:center;border-color:rgba(0,229,255,0.5);
                                     background:rgba(0,229,255,0.05);'>
        <h2 style='color:#00e5ff;'>🎉 Submitted!</h2>
        <div style='font-size:3.5rem;font-weight:800;color:#00e5ff;margin:20px 0;'>
            {score}/{total}
        </div>
        <div style='color:#6b7280;font-size:1.1rem;'>
            {pct:.1f}% • Grade: <strong style='color:#00e5ff;'>{grade}</strong>
        </div><br>
        <div style='color:#9ca3af;line-height:1.8;'>
            Time: <strong>{elapsed//60}m {elapsed%60}s</strong><br>
            Flags: <strong style='color:{"#ff4757" if cheating_count>0 else "#2ed573"};'>
                {cheating_count}</strong>
        </div>
    </div>""", unsafe_allow_html=True)


def _take_exam(db) -> None:
    exam: dict | None = st.session_state.get("active_exam")

    if not exam:
        st.warning("⚠️ No active exam. Join one first.")
        return
    if st.session_state.get("exam_submitted"):
        st.success("✅ Already submitted. Check My Results.")
        return
    if not HAS_EXAM_MONITOR:
        st.error("❌ exam_monitor.py not found.")
        return

    assert exam is not None

    st_autorefresh(interval=2000, key="proctor_refresh")

    if "exam_answers" not in st.session_state:
        st.session_state.exam_answers = {}

    elapsed    = int(time.time() - (st.session_state.exam_start or time.time()))
    remaining  = max(0, exam.get("duration", 60) * 60 - elapsed)
    mins, secs = divmod(remaining, 60)

    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(f"## {exam.get('title', 'Exam')}")
    with c2:
        t_color = "#ff4757" if remaining < 300 else "#00e5ff"
        st.markdown(f"""
        <div style='border:2px solid {t_color};padding:10px;border-radius:10px;text-align:center;'>
            <div style='color:{t_color};font-size:1.5rem;font-weight:800;'>{mins:02d}:{secs:02d}</div>
            <div style='font-size:0.7rem;'>TIME LEFT</div>
        </div>""", unsafe_allow_html=True)

    if remaining <= 0:
        st.error("⏰ Time's up! Auto-submitting…")
        st.session_state.exam_submitted = True
        stop_monitor()
        _submit_exam(db, exam)
        st.stop()

    st.markdown("---")
    st.markdown("### 🎥 Live Proctoring")

    if not st.session_state.monitoring_active:
        try:
            cam        = CameraMonitor()
            kbd        = KeyboardMonitor()
            stop_event = threading.Event()
            kbd.start_logging()

            cam_thread = threading.Thread(
                target=_camera_loop,
                args=(cam, kbd, model, stop_event),
                daemon=True,
                name="ExamProctorThread"
            )
            cam_thread.start()

            st.session_state.camera_monitor    = cam
            st.session_state.keyboard_monitor  = kbd
            st.session_state.stop_event        = stop_event
            st.session_state.cam_thread        = cam_thread
            st.session_state.monitoring_active = True
            st.success("✅ Monitoring started — camera is active")

        except Exception as e:
            st.error(f"❌ Monitor failed to start: {e}")
            return
    else:
        cam_thread = st.session_state.get("cam_thread")
        if cam_thread and not cam_thread.is_alive():
            st.warning("⚠️ Monitoring thread stopped unexpectedly. Please refresh.")
        else:
            st.info("🟢 Monitoring active — camera running in background")

    cam = st.session_state.camera_monitor
    kbd = st.session_state.keyboard_monitor

    current_flags = _get_flags()

    if cam:
        _render_dashboard(cam.live, kbd, cam)        
        _render_cumulative_stats(cam, kbd)

    if current_flags:
        st.markdown("### ⚠️ Proctoring Alerts")
        for f in current_flags[-10:]:
            st.error(f"🚨 {f['timestamp']} | {f['reason']} ({f['probability']:.0%})")

    if cam and getattr(cam, 'phone_detected', 0):
        st.error("📱 Phone detected in frame!")

    _inject_copy_paste_blocker()

    st.markdown("---")
    st.markdown("### 📝 Questions")

    questions = exam.get("questions", [])
    for i in range(len(questions)):
        q   = questions[i]
        key = f"q_{exam['id']}_{i}"
        st.markdown(f"**Q{i+1}: {q.get('text', '')}**")

        if q.get("type") == "MCQ":
            opts    = q.get("options", {})
            choices = [f"{k}) {v}" for k, v in sorted(opts.items())]
            ans = st.radio("", choices, key=key, index=None)
            if ans:
                st.session_state.exam_answers[str(i)] = ans[0]

        elif q.get("type") == "True/False":
            ans = st.radio("", ["True", "False"], key=key, index=None)
            if ans:
                st.session_state.exam_answers[str(i)] = ans

        else:
            ans = st.text_area("Your answer:", key=key,
                               placeholder="Type your answer here…")
            if ans:
                st.session_state.exam_answers[str(i)] = ans

    st.markdown("---")
    if st.button("🚀 Submit Exam", type="primary", use_container_width=True):
        if st.session_state.get("exam_submitted"):
            st.warning("⚠️ You have already submitted this exam.")
            st.stop()
        st.session_state.exam_submitted = True
        stop_monitor()
        _submit_exam(db, exam)
        st.stop()


# ── Results ───────────────────────────────────────────────────────────────
def _results(db) -> None:
    st.markdown("""
    <div class='page-header'>
        <h1>📊 My Results</h1>
        <p>Your exam history and proctoring reports</p>
    </div>""", unsafe_allow_html=True)

    uid      = st.session_state.user_uid
    attempts = []
    try:
        with st.spinner("Loading results…"):
            query_func = lambda: (
                db.collection("attempts")
                .where("student_uid", "==", uid)
                .limit(50)
                .stream()
            )
            results, error = _firestore_query_with_timeout(query_func)
            if error:
                st.error(f"❌ {error}")
                return
            attempts = list(results or [])
    except Exception as e:
        st.error(f"Could not load results: {e}")
        return

    if not attempts:
        st.info("No exams taken yet.")
        return

    for a in attempts:
        d     = a.to_dict()
        total = d.get("total", 1) or 1  
        pct   = (d.get("score", 0) / total) * 100
        grade = ("A" if pct >= 90 else "B" if pct >= 75 else
                 "C" if pct >= 60 else "D" if pct >= 50 else "F")
        flags = d.get("flags", 0)
        badge = (
            f'<span style="background:#ff4757;color:white;padding:4px 8px;'
            f'border-radius:4px;">⚠️ {flags} Flag(s)</span>'
            if flags > 0 else
            '<span style="background:#2ed573;color:white;padding:4px 8px;'
            'border-radius:4px;">✅ Clean</span>'
        )
        with st.expander(
            f"📄 {d.get('exam_title','Exam')} — "
            f"{d.get('score',0)}/{d.get('total',0)} ({grade})"
        ):
            c1, c2, c3 = st.columns(3)
            with c1: st.metric("Score",      f"{d.get('score',0)}/{d.get('total',0)}")
            with c2: st.metric("Percentage", f"{pct:.1f}%")
            with c3: st.metric("Duration",   f"{int(d.get('time_spent',0))//60}m")
            st.markdown(f"**Proctoring:** {badge}", unsafe_allow_html=True)


# ── Main entry point ──────────────────────────────────────────────────────
def show(db) -> None:
    init_monitor_state()
    for k, v in {"active_exam": None, "exam_answers": {},
                 "exam_start": None, "exam_submitted": False}.items():
        if k not in st.session_state:
            st.session_state[k] = v
    choice = sidebar()
    if   "Home"      in choice: _home(db)
    elif "Join"      in choice: _join(db)
    elif "Take Exam" in choice: _take_exam(db)
    elif "Results"   in choice: _results(db)