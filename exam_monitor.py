import sys, io, os

from proctor_engine import LiveState

# ============================================================
# WINDOWS UTF-8 FIX — must be FIRST, before every other import
# ============================================================
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "buffer") and not isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "buffer") and not isinstance(sys.stderr, io.TextIOWrapper):
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass
    os.system("chcp 65001 >nul 2>&1")

import cv2
import time
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import threading
import platform

# =========================
# MODEL CONFIG
# =========================
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models", "model.pkl"
)

MODEL_FEATURES = [
    'head_turns',
    'gaze_off_screen_sec',
    'tab_switch_count',
    'window_focus_loss',
    'keyboard_idle_sec',
    'copy_paste_events',
    'phone_detected',
    'multiple_faces',
]

FACE_LANDMARKER_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models", "face_landmarker.task"
)

# FIX #7: include both COCO phone class IDs used across different YOLO weight files
PHONE_CLASS_IDS      = [67, 77]
PHONE_CONF_THRESHOLD = 0.35   # FIX: lowered from 0.45 — catches partially-visible phones

# =========================
# 3D FACE MODEL FOR solvePnP HEAD POSE
# =========================
FACE_3D_MODEL_POINTS = np.array([
    [ 0.0,    0.0,    0.0  ],
    [ 0.0,  -63.6,  -12.5 ],
    [-43.3,  32.7,  -26.0 ],
    [ 43.3,  32.7,  -26.0 ],
    [-28.9, -28.9,  -24.1 ],
    [ 28.9, -28.9,  -24.1 ],
], dtype=np.float64)

FACE_3D_LANDMARK_IDS = [4, 152, 33, 263, 61, 291]

# =========================
# MODULE-LEVEL LAZY HANDLES
# =========================
_face_mesh      = None
_face_mesh_lock = threading.Lock()
_yolo_model     = None
_ml_model       = None
_shap_explainer = None
_lime_explainer = None          # ← LIME global
_shap_available = False
_init_lock      = threading.Lock()
_init_done      = False


def _ensure_models_loaded():
    global _face_mesh, _face_mesh_lock, _yolo_model
    global _ml_model, _shap_explainer, _lime_explainer, _shap_available, _init_done

    with _init_lock:
        if _init_done:
            return

        # ── MediaPipe ────────────────────────────────────────────────────
        print("Initializing MediaPipe...")
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python.vision import (
                FaceLandmarker, FaceLandmarkerOptions, RunningMode
            )

            if not os.path.exists(FACE_LANDMARKER_MODEL):
                print("Downloading face_landmarker.task model...")
                import urllib.request
                os.makedirs(os.path.dirname(FACE_LANDMARKER_MODEL), exist_ok=True)
                urllib.request.urlretrieve(
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                    "face_landmarker/float16/1/face_landmarker.task",
                    FACE_LANDMARKER_MODEL
                )
                print("Model downloaded")

            options = FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=FACE_LANDMARKER_MODEL
                ),
                running_mode=RunningMode.IMAGE,
                num_faces=5,
                min_face_detection_confidence=0.4,
                min_face_presence_confidence=0.4,
                min_tracking_confidence=0.4,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            _face_mesh = FaceLandmarker.create_from_options(options)
            print("MediaPipe initialized successfully")

        except Exception as e:
            print(f"MediaPipe initialization error: {e}")
            import traceback; traceback.print_exc()
            raise RuntimeError(f"MediaPipe failed to load: {e}") from e

        # ── YOLOv8 ───────────────────────────────────────────────────────
        try:
            from ultralytics import YOLO
            _yolo_weights = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "models", "yolov8n.pt"
            )
            _yolo_model = YOLO(_yolo_weights)
            print("YOLOv8n loaded for phone detection")
        except ImportError:
            print("ultralytics not installed — phone detection disabled")
        except Exception as e:
            print(f"YOLOv8 load error: {e} — phone detection disabled")

        # ── sklearn model ────────────────────────────────────────────────
        try:
            if os.path.exists(MODEL_PATH):
                _loaded = joblib.load(MODEL_PATH)
                if hasattr(_loaded, "predict") and hasattr(_loaded, "predict_proba"):
                    _ml_model = _loaded
                    print("ML Model loaded")
                elif isinstance(_loaded, dict):
                    for _key in ("model", "estimator", "classifier", "clf"):
                        if _key in _loaded and hasattr(_loaded[_key], "predict"):
                            _ml_model = _loaded[_key]
                            print(f"ML Model loaded from dict key '{_key}'")
                            break
            else:
                print(f"Model file not found at {MODEL_PATH} — rule-based only")
        except Exception as e:
            print(f"Model load error: {e}")

        # ── SHAP ─────────────────────────────────────────────────────────
        try:
            import shap
            _shap_available = True
            if _ml_model is not None:
                try:
                    _shap_explainer = shap.TreeExplainer(_ml_model)
                    print("SHAP TreeExplainer ready")
                except Exception:
                    try:
                        bg = pd.DataFrame([[0]*len(MODEL_FEATURES)], columns=MODEL_FEATURES)
                        _shap_explainer = shap.KernelExplainer(_ml_model.predict_proba, bg)
                        print("SHAP KernelExplainer ready")
                    except Exception as e2:
                        print(f"SHAP disabled: {e2}")
        except ImportError:
            print("SHAP not installed — explanations disabled")

        # ── LIME ─────────────────────────────────────────────────────────
        try:
            import lime.lime_tabular
            if _ml_model is not None:
                bg = pd.DataFrame([[0]*len(MODEL_FEATURES)], columns=MODEL_FEATURES)
                _lime_explainer = lime.lime_tabular.LimeTabularExplainer(
                    training_data         = bg.values,
                    feature_names         = MODEL_FEATURES,
                    class_names           = ['safe', 'cheating'],
                    discretize_continuous = True,
                    mode                  = 'classification',
                )
                print("LIME explainer ready")
        except ImportError:
            print("LIME not installed — lime explanations disabled")
        except Exception as e:
            print(f"LIME init error: {e}")

        _init_done = True
        print("All models loaded successfully")


# =========================
# RISK ASSESSMENT CLASS
# =========================
class RiskAssessment:
    SAFE     = "SAFE"
    CAUTIOUS = "CAUTIOUS"
    DANGER   = "DANGER"

    @staticmethod
    def assess_risk(score):
        if score >= 4:   return RiskAssessment.DANGER,   (0, 0, 255)
        elif score >= 2: return RiskAssessment.CAUTIOUS, (0, 165, 255)
        else:            return RiskAssessment.SAFE,     (0, 255, 0)

    @staticmethod
    def get_risk_description(risk_level):
        return {
            RiskAssessment.SAFE:     "Student behavior is normal.",
            RiskAssessment.CAUTIOUS: "Minor suspicious activity. Monitor closely.",
            RiskAssessment.DANGER:   "Critical suspicious activity. Intervention may be required."
        }.get(risk_level, "Unknown")


# =========================
# WINDOW FOCUS MONITOR
# =========================
class WindowFocusMonitor:
    def __init__(self, on_focus_lost, poll_interval=1.0):
        self._on_focus_lost = on_focus_lost
        self._poll_interval = poll_interval
        self._stop_event    = threading.Event()
        self._our_pid       = os.getpid()
        self._system        = platform.system()
        self._was_focused   = True
        self._thread        = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _is_focused(self):
        try:
            if self._system == "Windows":
                import ctypes
                hwnd = ctypes.windll.user32.GetForegroundWindow()
                pid  = ctypes.c_ulong()
                ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                return pid.value == self._our_pid
            elif self._system == "Linux":
                import subprocess
                r = subprocess.run(
                    ["xdotool", "getactivewindow", "getwindowpid"],
                    capture_output=True, text=True, timeout=1
                )
                return int(r.stdout.strip()) == self._our_pid if r.returncode == 0 else True
            elif self._system == "Darwin":
                NSWorkspace = __import__("AppKit").NSWorkspace
                active = NSWorkspace.sharedWorkspace().activeApplication()
                return active["NSApplicationProcessIdentifier"] == self._our_pid
        except Exception:
            pass
        return True

    def _run(self):
        while not self._stop_event.is_set():
            focused = self._is_focused()
            if self._was_focused and not focused:
                self._on_focus_lost()
            self._was_focused = focused
            self._stop_event.wait(self._poll_interval)

    def stop(self):
        self._stop_event.set()


# =========================
# CAMERA MONITOR
# =========================
class CameraMonitor:
    def __init__(self, screen_width=1920, screen_height=1080):
        _ensure_models_loaded()

        self._lock = threading.Lock()

        self.head_turns          = 0
        self.head_turn_threshold = 5
        self.last_head_yaw       = 0.0

        self.gaze_off_sec        = 0.0
        self.gaze_off_start      = None
        self.gaze_threshold      = 0.12
        self.last_frame_time     = time.time()

        self.face_count          = 0
        self._phone_detected_ever  = 0
        self._multiple_faces_ever  = 0
        self.phone_detected        = 0
        self.multiple_faces        = 0
        self.multiple_face_start   = None

        self.screen_width        = screen_width
        self.screen_height       = screen_height

        self.frame_count                = 0
        self.total_frames_with_gaze_off = 0
        self.head_turn_count            = 0
        self.angles_history             = {'yaw': [], 'pitch': [], 'roll': []}
        self.live                       = LiveState()
        self._cam_matrix_cache          = {}

    def check_for_phone(self, frame):
        if _yolo_model is None:
            return False
        try:
            results = _yolo_model(frame, verbose=False, classes=PHONE_CLASS_IDS)[0]
            for box in results.boxes:
                if float(box.conf[0]) >= PHONE_CONF_THRESHOLD:
                    return True
        except Exception as e:
            print(f"YOLO inference error: {e}")
        return False

    def _get_camera_matrix(self, frame_shape):
        h, w = frame_shape[:2]
        key  = (h, w)
        if key not in self._cam_matrix_cache:
            focal_length = w
            center       = (w / 2.0, h / 2.0)
            cam_matrix   = np.array([
                [focal_length, 0,            center[0]],
                [0,            focal_length, center[1]],
                [0,            0,            1        ],
            ], dtype=np.float64)
            self._cam_matrix_cache[key] = (cam_matrix, np.zeros((4, 1)))
        return self._cam_matrix_cache[key]

    def calculate_head_pose(self, face_landmarks, frame_shape):
        h, w = frame_shape[:2]
        image_points = np.array([
            [face_landmarks[idx].x * w, face_landmarks[idx].y * h]
            for idx in FACE_3D_LANDMARK_IDS
        ], dtype=np.float64)

        cam_matrix, dist_coeffs = self._get_camera_matrix(frame_shape)
        success, rvec, tvec = cv2.solvePnP(
            FACE_3D_MODEL_POINTS, image_points,
            cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return 0.0, 0.0, 0.0

        rot_mat, _ = cv2.Rodrigues(rvec)
        pitch = np.degrees(np.arcsin(-rot_mat[2][1]))
        yaw   = np.degrees(np.arctan2(rot_mat[2][0], rot_mat[2][2]))
        roll  = np.degrees(np.arctan2(rot_mat[0][1], rot_mat[1][1]))

        if abs(pitch) > 90: pitch = 0.0
        if abs(yaw)   > 90: yaw   = 0.0
        if abs(roll)  > 90: roll  = 0.0

        return yaw, pitch, roll

    def calculate_gaze_direction(self, face_landmarks, frame_shape, yaw_deg=0.0):
        h, w = frame_shape[:2]

        def px(lm):
            return np.array([lm.x * w, lm.y * h], dtype=np.float64)

        try:
            left_iris  = face_landmarks[468]
            right_iris = face_landmarks[473]

            li  = px(left_iris);  ri  = px(right_iris)
            lei = px(face_landmarks[133]); leo = px(face_landmarks[33])
            rei = px(face_landmarks[362]); reo = px(face_landmarks[263])

            lw = np.linalg.norm(lei - leo)
            rw = np.linalg.norm(rei - reo)

            lr = np.clip(np.linalg.norm(lei - li) / lw, 0, 1) if lw > 0 else 0.5
            rr = np.clip(np.linalg.norm(rei - ri) / rw, 0, 1) if rw > 0 else 0.5

            avg_ratio         = (lr + rr) / 2.0
            compensated_ratio = avg_ratio - yaw_deg * (0.25 / 45.0)
            return float(np.clip(abs(compensated_ratio - 0.5) * 2.0, 0.0, 1.0))

        except (IndexError, AttributeError):
            yaw_ratio = np.clip(abs(yaw_deg) / 45.0, 0.0, 1.0)
            return float(yaw_ratio)

    def process_frame(self, frame):
        if _face_mesh is None:
            return {'yaw': 0, 'pitch': 0, 'roll': 0,
                    'gaze': 0, 'face_detected': False,
                    'landmarks': None, 'face_count': 0}

        now       = time.time()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        import mediapipe as mp
        with _face_mesh_lock:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results  = _face_mesh.detect(mp_image)

        phone_now = self.check_for_phone(frame)

        with self._lock:
            self.frame_count    += 1
            self.last_frame_time = now
            face_count           = len(results.face_landmarks) if results.face_landmarks else 0
            self.face_count      = face_count

            if phone_now:
                self.phone_detected          = 1
                self._phone_detected_ever    = 1

            if face_count > 1:
                self.multiple_faces          = 1
                self._multiple_faces_ever    = 1
                if self.multiple_face_start is None:
                    self.multiple_face_start = now
            else:
                self.multiple_faces          = 0
                self.multiple_face_start     = None

            if results.face_landmarks and face_count > 0:
                landmarks        = results.face_landmarks[0]
                yaw, pitch, roll = self.calculate_head_pose(landmarks, frame.shape)

                self.angles_history['yaw'].append(yaw)
                self.angles_history['pitch'].append(pitch)
                self.angles_history['roll'].append(roll)
                if len(self.angles_history['yaw']) > 300:
                    self.angles_history['yaw'].pop(0)
                    self.angles_history['pitch'].pop(0)
                    self.angles_history['roll'].pop(0)

                if abs(yaw) > self.head_turn_threshold and \
                        abs(self.last_head_yaw) <= self.head_turn_threshold:
                    self.head_turns      += 1
                    self.head_turn_count += 1
                self.last_head_yaw = yaw

                gaze_direction = self.calculate_gaze_direction(
                    landmarks, frame.shape, yaw_deg=yaw
                )

                # FIXED
                if gaze_direction > self.gaze_threshold:
                    if self.gaze_off_start is None:
                        self.gaze_off_start = now
                    self.total_frames_with_gaze_off += 1
                    elapsed = now - self.gaze_off_start
                    if 0 < elapsed < 2.0:   # sanity cap — ignore huge gaps
                        self.gaze_off_sec += elapsed
                    self.gaze_off_start = now
                else:
                    self.gaze_off_start = None

                self.live.update(yaw, pitch, roll, gaze_direction, face_count)
                return {'yaw': yaw, 'pitch': pitch, 'roll': roll,
                        'gaze': gaze_direction, 'face_detected': True,
                        'landmarks': landmarks, 'face_count': face_count}
            else:
                self.live.update(0, 0, 0, 0, face_count)
                return {'yaw': 0, 'pitch': 0, 'roll': 0,
                        'gaze': 0, 'face_detected': False,
                        'landmarks': None, 'face_count': face_count}

    def get_camera_features(self):
        with self._lock:
            return {
                "head_turns":          self.head_turns,
                "gaze_off_screen_sec": round(self.gaze_off_sec, 2),
                "multiple_faces":      self._multiple_faces_ever,
                "phone_detected":      self._phone_detected_ever,
            }

    def get_detailed_stats(self):
        with self._lock:
            if not self.angles_history['yaw']:
                return {}
            return {
                'avg_yaw':         round(np.mean(self.angles_history['yaw']),  2),
                'max_yaw':         round(np.max(np.abs(self.angles_history['yaw'])),   2),
                'avg_pitch':       round(np.mean(self.angles_history['pitch']), 2),
                'max_pitch':       round(np.max(np.abs(self.angles_history['pitch'])), 2),
                'avg_roll':        round(np.mean(self.angles_history['roll']),  2),
                'max_roll':        round(np.max(np.abs(self.angles_history['roll'])),  2),
                'head_turn_count': self.head_turn_count,
                'gaze_off_count':  self.total_frames_with_gaze_off,
                'faces_detected':  self.face_count,
            }

    def reset(self):
        with self._lock:
            self.gaze_off_start             = None
            self.head_turns                 = 0
            self.gaze_off_sec               = 0.0
            self.multiple_faces             = 0
            self._multiple_faces_ever       = 0
            self.multiple_face_start        = None
            self.phone_detected             = 0
            self._phone_detected_ever       = 0
            self.frame_count                = 0
            self.total_frames_with_gaze_off = 0
            self.head_turn_count            = 0
            self.angles_history             = {'yaw': [], 'pitch': [], 'roll': []}


# =========================
# KEYBOARD MONITOR
# =========================
class KeyboardMonitor:
    def __init__(self):
        self._lock             = threading.Lock()
        self.paste_count       = 0
        self.copy_count        = 0
        self.tab_switch_count  = 0
        self.window_focus_loss = 0
        self.last_keystroke    = time.time() - 30.0
        self.idle_threshold    = 40
        self._key_logs         = []
        self._session_start    = time.time()
        self._ctrl_pressed     = False
        self._alt_pressed      = False
        self._listener         = None
        self._start_keyboard_listener()

    def _start_keyboard_listener(self):
        try:
            from pynput import keyboard

            def on_press(key):
                try:
                    if key in (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.ctrl):
                        with self._lock: self._ctrl_pressed = True
                    elif key in (keyboard.Key.alt_l, keyboard.Key.alt_r,
                                 keyboard.Key.alt, keyboard.Key.alt_gr):
                        with self._lock: self._alt_pressed = True
                    elif key == keyboard.Key.tab:
                        with self._lock:
                            if self._ctrl_pressed or self._alt_pressed:
                                self.tab_switch_count += 1
                    elif hasattr(key, 'char') and key.char is not None:
                        if self._ctrl_pressed:
                            if key.char.lower() == 'c':
                                with self._lock: self.copy_count  += 1
                            elif key.char.lower() == 'v':
                                with self._lock: self.paste_count += 1
                    self.log_key_event()
                except Exception:
                    pass

            def on_release(key):
                try:
                    if key in (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.ctrl):
                        with self._lock: self._ctrl_pressed = False
                    elif key in (keyboard.Key.alt_l, keyboard.Key.alt_r,
                                 keyboard.Key.alt, keyboard.Key.alt_gr):
                        with self._lock: self._alt_pressed = False
                except Exception:
                    pass

            self._listener = keyboard.Listener(
                on_press=on_press, on_release=on_release, daemon=True
            )
            self._listener.start()
            print("Keyboard listener started (pynput)")
        except ImportError:
            print("pynput not installed — keyboard monitoring disabled")
        except Exception as e:
            print(f"Keyboard listener error: {e}")

    def record_keystroke(self):
        with self._lock: self.last_keystroke = time.time()

    def record_copy_paste(self):
        with self._lock: self.paste_count += 1

    def record_tab_switch(self):
        with self._lock: self.tab_switch_count += 1

    def record_window_focus_loss(self):
        with self._lock: self.window_focus_loss += 1

    def get_keyboard_features(self):
        with self._lock:
            idle = round(time.time() - self.last_keystroke, 2)
            combined_cp = self.copy_count + self.paste_count
            return {
                "keyboard_idle_sec": idle,
                "copy_paste_events": combined_cp,
                "tab_switch_count":  self.tab_switch_count,
                "window_focus_loss": self.window_focus_loss,
            }

    def start_logging(self):
        with self._lock:
            self._key_logs      = []
            self._session_start = time.time()

    def stop_logging(self):
        if self._listener is not None:
            try: self._listener.stop()
            except Exception: pass

    def get_burst_kps(self):
        with self._lock:
            now    = time.time()
            recent = [t for t in self._key_logs if now - t <= 5.0]
            return round(len(recent) / 5.0, 2) if recent else 0.0

    def log_key_event(self):
        with self._lock:
            now = time.time()
            self._key_logs.append(now)
            self.last_keystroke = now
            self._key_logs = [t for t in self._key_logs if now - t <= 60]

    @property
    def key_logs(self):
        with self._lock: return list(self._key_logs)

    def reset(self):
        with self._lock:
            self.paste_count       = 0
            self.copy_count        = 0
            self.tab_switch_count  = 0
            self.window_focus_loss = 0
            self.last_keystroke    = time.time() - 5.0


# =========================
# MERGE FEATURES
# =========================
def get_all_features(cam, kb):
    feat = {f: 0 for f in MODEL_FEATURES}
    for k, v in cam.get_camera_features().items():
        if k in feat: feat[k] = v
    for k, v in kb.get_keyboard_features().items():
        if k in feat: feat[k] = v

    # TEMP DEBUG — remove after confirming fix
    print(f"[FEATURES] {feat}")

    return feat


# =========================
# SHAP HELPER
# =========================
def get_shap_explanation(df):
    if _shap_explainer is None:
        return []
    try:
        raw = _shap_explainer.shap_values(df)
        if isinstance(raw, list) and len(raw) == 2:
            vals = raw[1][0]
        elif isinstance(raw, np.ndarray) and raw.ndim == 2:
            vals = raw[0]
        else:
            vals = np.array(raw).flatten()
        explanation = [
            {'feature': fn, 'shap_value': round(float(sv), 4),
             'direction': 'toward cheating' if sv > 0 else 'toward safe'}
            for fn, sv in zip(MODEL_FEATURES, vals)
        ]
        explanation.sort(key=lambda x: abs(x['shap_value']), reverse=True)
        return explanation
    except Exception as e:
        print(f"SHAP explanation error: {e}")
        return []


def format_shap_for_log(shap_explanation):
    if not shap_explanation:
        return "  SHAP: unavailable\n"
    lines = ["  SHAP feature contributions:"]
    for item in shap_explanation:
        bar = ('▶' if item['shap_value'] > 0 else '◀') * min(int(abs(item['shap_value']) * 30), 20)
        lines.append(
            f"    {item['feature']:<25} {item['shap_value']:+.4f}  {bar}  ({item['direction']})"
        )
    return "\n".join(lines) + "\n"


# =========================
# LIME HELPER
# =========================
def get_lime_explanation(df, num_features=8):
    """
    Returns top-N LIME feature weights for the 'cheating' class (label=1).

    Returns:
        List of dicts sorted by |lime_weight| descending:
        [{'feature': str, 'lime_weight': float, 'direction': str}, ...]
    """
    if _lime_explainer is None or _ml_model is None:
        return []
    try:
        instance = df.values[0]
        lime_exp = _lime_explainer.explain_instance(
            data_row     = instance,
            predict_fn   = _ml_model.predict_proba,
            num_features = num_features,
            labels       = (1,)
        )
        explanation = [
            {
                'feature':     feat,
                'lime_weight': round(float(weight), 4),
                'direction':   'toward cheating' if weight > 0 else 'toward safe'
            }
            for feat, weight in lime_exp.as_list(label=1)
        ]
        explanation.sort(key=lambda x: abs(x['lime_weight']), reverse=True)
        return explanation
    except Exception as e:
        print(f"LIME explanation error: {e}")
        return []


def format_lime_for_log(lime_explanation):
    if not lime_explanation:
        return "  LIME: unavailable\n"
    lines = ["  LIME feature contributions:"]
    for item in lime_explanation:
        bar = ('▶' if item['lime_weight'] > 0 else '◀') * min(int(abs(item['lime_weight']) * 30), 20)
        lines.append(
            f"    {item['feature']:<25} {item['lime_weight']:+.4f}  {bar}  ({item['direction']})"
        )
    return "\n".join(lines) + "\n"


# =========================
# DETECTION WITH REASONS
# =========================
def detect_with_model(cam, kb):
    features = get_all_features(cam, kb)

    current_pitch = abs(cam.live.pitch)
    _gaze_ratio   = cam.live.gaze_ratio

    try:
        ml_flag, ml_prob, shap_explanation, lime_explanation = False, 0.0, [], []
        if _ml_model is not None:
            try:
                import warnings
                df = pd.DataFrame([[features[f] for f in MODEL_FEATURES]], columns=MODEL_FEATURES)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ml_pred = _ml_model.predict(df)[0]
                    ml_flag = bool(ml_pred == 1)
                    ml_prob = _ml_model.predict_proba(df)[0][1] if hasattr(_ml_model, "predict_proba") else (0.5 if ml_pred == 1 else 0.0)
                shap_explanation = get_shap_explanation(df)
                lime_explanation = get_lime_explanation(df)     # ← LIME called here
            except Exception as e:
                print(f"ML Prediction error: {e}")

        reasons, score = [], 0

        # ── HEAD TURNS ────────────────────────────────────────
        _head = features["head_turns"]
        if   _head >= 6: reasons.append({'type': 'HEAD_MOVEMENT', 'severity': 'DANGER',   'detail': f"Excessive head turning ({_head} turns).",  'score': 3}); score += 3
        elif _head >= 3: reasons.append({'type': 'HEAD_MOVEMENT', 'severity': 'CAUTIOUS', 'detail': f"Repeated head turning ({_head} turns).",   'score': 2}); score += 2
        elif _head >= 1: reasons.append({'type': 'HEAD_MOVEMENT', 'severity': 'CAUTIOUS', 'detail': f"Head turn detected ({_head} turn(s)).",    'score': 1}); score += 1

        # ── HEAD PITCH ────────────────────────────────────────
        if   current_pitch >= 20:
            reasons.append({'type': 'HEAD_PITCH', 'severity': 'DANGER',
                            'detail': f"Head down {current_pitch:.1f}° — looking at notes!",
                            'score': 3}); score += 3
        elif current_pitch >= 12:
            reasons.append({'type': 'HEAD_PITCH', 'severity': 'CAUTIOUS',
                            'detail': f"Suspicious head pitch ({current_pitch:.1f}°).",
                            'score': 2}); score += 2

        # ── GAZE OFF SCREEN (time-based) ──────────────────────
        _gaze = features["gaze_off_screen_sec"]
        if   _gaze >= 20: reasons.append({'type': 'GAZE_TRACKING', 'severity': 'DANGER',   'detail': f"Looked away {_gaze}s total.", 'score': 3}); score += 3
        elif _gaze >= 10: reasons.append({'type': 'GAZE_TRACKING', 'severity': 'CAUTIOUS', 'detail': f"Looked away {_gaze}s total.", 'score': 2}); score += 2
        elif _gaze >=  3: reasons.append({'type': 'GAZE_TRACKING', 'severity': 'CAUTIOUS', 'detail': f"Brief gaze away ({_gaze}s).", 'score': 1}); score += 1

        # ── GAZE DIRECTION (live ratio) ───────────────────────
        if _gaze_ratio > 0.15:
            reasons.append({'type': 'GAZE_DIRECTION', 'severity': 'DANGER',
                            'detail': f"Gaze away from screen! ({_gaze_ratio:.2f})",
                            'score': 2}); score += 2
        elif _gaze_ratio > 0.07:
            reasons.append({'type': 'GAZE_DIRECTION', 'severity': 'CAUTIOUS',
                            'detail': f"Gaze shifted to side ({_gaze_ratio:.2f})",
                            'score': 2}); score += 2

        # ── TAB SWITCHING ─────────────────────────────────────
        _tab = features["tab_switch_count"]
        if   _tab >= 3: reasons.append({'type': 'TAB_SWITCHING', 'severity': 'DANGER',   'detail': f"Repeated tab switching ({_tab}x).", 'score': 3}); score += 3
        elif _tab >= 2: reasons.append({'type': 'TAB_SWITCHING', 'severity': 'CAUTIOUS', 'detail': f"Tab switching ({_tab}x).",          'score': 2}); score += 2
        elif _tab >= 1: reasons.append({'type': 'TAB_SWITCHING', 'severity': 'CAUTIOUS', 'detail': f"Tab switch detected.",              'score': 1}); score += 1

        # ── WINDOW FOCUS ──────────────────────────────────────
        _wfl = features["window_focus_loss"]
        if   _wfl >= 3: reasons.append({'type': 'WINDOW_FOCUS', 'severity': 'DANGER',   'detail': f"Window focus lost {_wfl}x.", 'score': 3}); score += 3
        elif _wfl >= 2: reasons.append({'type': 'WINDOW_FOCUS', 'severity': 'CAUTIOUS', 'detail': f"Window focus lost {_wfl}x.", 'score': 2}); score += 2
        elif _wfl >= 1: reasons.append({'type': 'WINDOW_FOCUS', 'severity': 'CAUTIOUS', 'detail': f"Window focus lost once.",    'score': 1}); score += 1

        # ── COPY PASTE ────────────────────────────────────────
        _cp = features["copy_paste_events"]
        if   _cp >= 4: reasons.append({'type': 'COPY_PASTE', 'severity': 'DANGER',   'detail': f"Heavy copy-paste ({_cp} events).", 'score': 3}); score += 3
        elif _cp >= 2: reasons.append({'type': 'COPY_PASTE', 'severity': 'CAUTIOUS', 'detail': f"Copy-paste ({_cp}x).",             'score': 2}); score += 2
        elif _cp >= 1: reasons.append({'type': 'COPY_PASTE', 'severity': 'CAUTIOUS', 'detail': f"Copy-paste event detected.",       'score': 1}); score += 1

        # ── KEYBOARD IDLE ─────────────────────────────────────
        _idle = features["keyboard_idle_sec"]
        if   _idle >= 120: reasons.append({'type': 'KEYBOARD_IDLE', 'severity': 'DANGER',   'detail': f"Very long idle ({_idle}s).",  'score': 3}); score += 3
        elif _idle >=  60: reasons.append({'type': 'KEYBOARD_IDLE', 'severity': 'CAUTIOUS', 'detail': f"Extended idle ({_idle}s).",   'score': 2}); score += 2
        elif _idle >=  20: reasons.append({'type': 'KEYBOARD_IDLE', 'severity': 'CAUTIOUS', 'detail': f"Keyboard idle ({_idle}s).",   'score': 1}); score += 1

        # ── PHONE / MULTIPLE FACES ────────────────────────────
        if features["phone_detected"] == 1:
            reasons.append({'type': 'PHONE_DETECTED', 'severity': 'DANGER',
                            'detail': "Mobile phone detected!", 'score': 3}); score += 3
        if features["multiple_faces"] == 1:
            reasons.append({'type': 'MULTIPLE_FACES', 'severity': 'DANGER',
                            'detail': "Multiple people detected in frame!", 'score': 3}); score += 3

        print(f"DEBUG pitch={current_pitch:.1f}° gaze={_gaze_ratio:.3f} score={score} flag={score>=2}")

        confidence = round(min(score / 10.0, 1.0), 3)

        effective_score = score
        if _ml_model is not None:
            ml_clipped = float(np.clip(ml_prob, 0.0, 1.0))
            if   ml_clipped >= 0.7: effective_score = max(score, 4)
            elif ml_clipped >= 0.4: effective_score = max(score, 2)

        flag       = ml_flag or (score >= 2)
        risk_level, _ = RiskAssessment.assess_risk(effective_score)
        reason_str = (" | ".join(r['detail'] for r in reasons)
                      if reasons else "No suspicious activity detected.")

        return flag, confidence, reason_str, features, risk_level, reasons, shap_explanation, lime_explanation

    except Exception as e:
        return False, 0.0, f"Detection error: {str(e)}", {}, RiskAssessment.SAFE, [], [], []


# =========================
# LOGGING
# =========================
class CheatingLogger:
    def __init__(self, log_file="cheating_log.txt"):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.log_file = os.path.join(base_dir, log_file)
        if not os.path.exists(self.log_file):
            with open(self.log_file, "w", encoding="utf-8") as f:
                f.write(f"EXAM CHEATING DETECTION LOG - {datetime.now():%Y-%m-%d %H:%M:%S}\n")
                f.write("="*80 + "\n\n")

    def log_detection(self, flag, confidence, reason, features, risk_level,
                      reasons, cam_stats, shap_explanation=None, lime_explanation=None):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*80}\nTIMESTAMP: {ts}\nRISK: {risk_level}\n"
                    f"FLAGGED: {flag}\nCONFIDENCE: {confidence:.1%}\n{'='*80}\n")
            for r in reasons:
                f.write(f"  [{r['severity']}] {r['type']}: {r['detail']}\n")
            f.write("\nFEATURES:\n")
            for k, v in features.items():
                f.write(f"  {k}: {v}\n")
            if cam_stats:
                f.write("\nCAMERA STATS:\n")
                for k, v in cam_stats.items():
                    f.write(f"  {k}: {v}\n")
            if shap_explanation:
                f.write("\n" + format_shap_for_log(shap_explanation))
            if lime_explanation:
                f.write("\n" + format_lime_for_log(lime_explanation))   # ← LIME written to log
            f.write("="*80 + "\n")


# =========================
# VISUALIZATION
# =========================
def draw_status(frame, is_cheating, risk_level, reason, confidence, head_pose=None):
    h, w = frame.shape[:2]
    color, status_text = {
        RiskAssessment.DANGER:   ((0, 0, 255),   "DANGER"),
        RiskAssessment.CAUTIOUS: ((0, 165, 255), "CAUTIOUS"),
    }.get(risk_level, ((0, 255, 0), "SAFE"))

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 200), color, -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.putText(frame, f"STATUS: {status_text}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    cv2.putText(frame, f"Confidence: {confidence:.1%}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    if head_pose:
        cv2.putText(frame,
                    f"Yaw={head_pose[0]:.1f}  Pitch={head_pose[1]:.1f}  Roll={head_pose[2]:.1f}",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, reason[:80], (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return frame


# =========================
# STANDALONE MAIN
# =========================
def main():
    print("Initializing monitors (this may take a few seconds)...")
    cam    = CameraMonitor()
    kb     = KeyboardMonitor()
    logger = CheatingLogger()
    focus_monitor = WindowFocusMonitor(on_focus_lost=kb.record_window_focus_loss)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera"); return

    WINDOW_SEC = 3
    last_eval  = time.time()
    is_cheating, confidence, risk_level = False, 0.0, RiskAssessment.SAFE
    last_detection_reason, last_head_pose = "", None

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break

            res = cam.process_frame(frame)
            if res['face_detected']:
                last_head_pose = (res['yaw'], res['pitch'], res['roll'])

            if time.time() - last_eval >= WINDOW_SEC:
                flag, confidence, reason, features, risk_level, reasons, shap, lime = \
                    detect_with_model(cam, kb)                              # ← unpacks lime too
                logger.log_detection(flag, confidence, reason, features,
                                     risk_level, reasons, cam.get_detailed_stats(), shap, lime)
                is_cheating, last_detection_reason = flag, reason
                last_eval = time.time()

            frame = draw_status(frame, is_cheating, risk_level,
                                last_detection_reason, confidence, last_head_pose)
            cv2.imshow("Exam Monitor", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27: break
            elif key in (ord('s'), ord('S')):
                cv2.imwrite(f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png", frame)

    except KeyboardInterrupt:
        pass
    finally:
        focus_monitor.stop()
        kb.stop_logging()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()