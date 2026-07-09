import sys, io, os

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

PHONE_CLASS_ID       = 67
PHONE_CONF_THRESHOLD = 0.35  # FIX: lowered from 0.45 — was too strict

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
_shap_available = False
_init_lock      = threading.Lock()
_init_done      = False


def _ensure_models_loaded():
    global _face_mesh, _face_mesh_lock, _yolo_model
    global _ml_model, _shap_explainer, _shap_available, _init_done

    with _init_lock:
        if _init_done:
            return

        # ── MediaPipe ────────────────────────────────────────────────────
        print("Initializing MediaPipe 0.10.32...")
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
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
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
        if score >= 6:   return RiskAssessment.DANGER,   (0, 0, 255)
        elif score >= 3: return RiskAssessment.CAUTIOUS, (0, 165, 255)
        else:            return RiskAssessment.SAFE,     (0, 255, 0)

    @staticmethod
    def get_risk_description(risk_level):
        return {
            RiskAssessment.SAFE:     "Student behavior is normal.",
            RiskAssessment.CAUTIOUS: "Minor suspicious activity. Monitor closely.",
            RiskAssessment.DANGER:   "Critical suspicious activity. Intervention may be required."
        }.get(risk_level, "Unknown")


# =========================
# LIVE STATE
# =========================
class LiveState:
    def __init__(self):
        self.yaw        = 0.0
        self.pitch      = 0.0
        self.roll       = 0.0
        self.gaze_ratio = 0.0
        self.gaze_dir   = "Center"
        self.num_faces  = 0
        self.risk_level = "Safe"
        self.risk_color = "#2ed573"
        self.risk_score = 0.0
        self.alerts     = []

    def update(self, yaw, pitch, roll, gaze_ratio, num_faces):
        self.yaw        = yaw
        self.pitch      = pitch
        self.roll       = roll
        self.gaze_ratio = gaze_ratio
        self.num_faces  = num_faces

        # Gaze direction classification
        if gaze_ratio > 0.28:   self.gaze_dir = "Away"
        elif gaze_ratio > 0.15: self.gaze_dir = "Side"
        else:                   self.gaze_dir = "Center"

        alerts = []
        risk_percentage = 0.0  # 0-100% scale

        # ── HEAD YAW (Left-Right) ────────────────────
        if abs(yaw) >= 30:  # Extreme left/right
            alerts.append(f"Extreme head turn {yaw:+.1f}°")
            risk_percentage += 25
        elif abs(yaw) >= 20:  # High head turn
            alerts.append(f"Head turned {yaw:+.1f}°")
            risk_percentage += 15
        elif abs(yaw) >= 10:  # Moderate head turn
            risk_percentage += 8

        # ── HEAD PITCH (Up-Down) ─────────────────────
        if abs(pitch) >= 30:  # Extreme up/down
            alerts.append(f"Extreme head pitch {pitch:+.1f}°")
            risk_percentage += 20
        elif abs(pitch) >= 20:  # High pitch (looking down/up)
            alerts.append(f"Head pitch {pitch:+.1f}°")
            risk_percentage += 12
        elif abs(pitch) >= 12:  # Moderate pitch
            risk_percentage += 5

        # ── HEAD ROLL (Tilt) ────────────────────────
        if abs(roll) >= 35:  # Extreme tilt
            alerts.append(f"Extreme head tilt {roll:+.1f}°")
            risk_percentage += 10
        elif abs(roll) >= 20:  # High tilt
            risk_percentage += 5

        # ── GAZE AWAY ────────────────────────────────
        if gaze_ratio > 0.35:  # Far away
            alerts.append("Looking far away from screen")
            risk_percentage += 20
        elif gaze_ratio > 0.28:  # Away
            alerts.append("Looking away")
            risk_percentage += 12
        elif gaze_ratio > 0.18:  # Moderate gaze shift
            risk_percentage += 5

        # ── FACE DETECTION ───────────────────────────
        if num_faces == 0:
            alerts.append("No face detected!")
            risk_percentage += 25
        elif num_faces > 1:
            alerts.append(f"Multiple faces detected ({num_faces})")
            risk_percentage += 20

        # Clamp risk score to 0-100% and convert to 0-1.0 for internal use
        self.risk_score = min(risk_percentage / 100.0, 1.0)
        self.alerts = alerts

        # Risk level based on percentage
        if risk_percentage >= 75:
            self.risk_level = "Danger"
            self.risk_color = "#ff4757"
        elif risk_percentage >= 40:
            self.risk_level = "Caution"
            self.risk_color = "#ffa502"
        else:
            self.risk_level = "Safe"
            self.risk_color = "#2ed573"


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
        self.head_turn_threshold = 8  # FIX: lowered from 12 to 8 degrees for better detection
        self.last_head_yaw       = 0.0

        self.gaze_off_sec        = 0.0
        self.gaze_off_start      = None
        self.gaze_threshold      = 0.18  # FIX: lowered from 0.3 to 0.18 for better gaze detection
        self.last_frame_time     = time.time()

        self.face_count          = 0
        self.phone_detected      = 0
        self.multiple_faces      = 0
        self.multiple_face_start = None

        self.screen_width        = screen_width
        self.screen_height       = screen_height

        self.frame_count                = 0
        self.total_frames_with_gaze_off = 0
        self.head_turn_count            = 0
        self.angles_history             = {'yaw': [], 'pitch': [], 'roll': []}
        self.live                       = LiveState()
        self._cam_matrix_cache          = {}

    # FIX: resize frame before YOLO + lower threshold
    def check_for_phone(self, frame):
        if _yolo_model is None:
            return False
        try:
            small   = cv2.resize(frame, (640, 480))  # FIX: resize for speed & accuracy
            results = _yolo_model(small, verbose=False, classes=[PHONE_CLASS_ID])[0]
            for box in results.boxes:
                if float(box.conf[0]) >= PHONE_CONF_THRESHOLD:
                    print(f"📱 Phone detected! conf={float(box.conf[0]):.2f}")  # FIX: debug log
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

        # Euler angles in degrees
        pitch = np.degrees(np.arcsin(-rot_mat[2][1]))
        yaw   = np.degrees(np.arctan2(rot_mat[2][0], rot_mat[2][2]))
        roll  = np.degrees(np.arctan2(rot_mat[0][1], rot_mat[1][1]))

        # Clamp to valid range
        pitch = np.clip(pitch, -90, 90)
        yaw   = np.clip(yaw, -90, 90)
        roll  = np.clip(roll, -90, 90)

        return float(yaw), float(pitch), float(roll)

    def calculate_gaze_direction(self, face_landmarks, frame_shape, yaw_deg=0.0):
        h, w = frame_shape[:2]
        try:
            left_iris  = face_landmarks[468]
            right_iris = face_landmarks[473]
        except (IndexError, AttributeError):
            return 0.0

        def px(lm):
            return np.array([lm.x * w, lm.y * h], dtype=np.float64)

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
                self.phone_detected = 1

            if face_count > 1:
                self.multiple_faces = 1
                if self.multiple_face_start is None:
                    self.multiple_face_start = now
            else:
                self.multiple_faces      = 0
                self.multiple_face_start = None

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

                # Track gaze away time - accumulate seconds
                if gaze_direction > self.gaze_threshold:
                    if self.gaze_off_start is None:
                        self.gaze_off_start = now
                else:
                    if self.gaze_off_start is not None:
                        self.gaze_off_sec  += now - self.gaze_off_start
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
            gaze_off_total = self.gaze_off_sec
            if self.gaze_off_start is not None:
                gaze_off_total += time.time() - self.gaze_off_start
            return {
                "head_turns":          self.head_turns,
                "gaze_off_screen_sec": round(gaze_off_total, 2),
                "multiple_faces":      self.multiple_faces,
                "phone_detected":      self.phone_detected,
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
            if self.gaze_off_start is not None:
                self.gaze_off_sec  += time.time() - self.gaze_off_start
                self.gaze_off_start = None
            self.head_turns                 = 0
            self.gaze_off_sec               = 0.0
            self.multiple_faces             = 0
            self.multiple_face_start        = None
            self.phone_detected             = 0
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
        self.tab_switch_count  = 0
        self.window_focus_loss = 0
        self.last_keystroke    = time.time()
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
                    with self._lock:
                        # Track modifier keys
                        if key in (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.ctrl):
                            self._ctrl_pressed = True
                        elif key in (keyboard.Key.alt_l, keyboard.Key.alt_r,
                                     keyboard.Key.alt, keyboard.Key.alt_gr):
                            self._alt_pressed = True
                        
                        # Detect Ctrl+C and Ctrl+V (copy/paste)
                        # Check if key has a char attribute
                        if hasattr(key, 'char') and key.char is not None:
                            key_char = key.char.lower()
                            if self._ctrl_pressed and key_char in ('c', 'v'):
                                self.paste_count += 1
                                print(f"📋 Ctrl+{key_char.upper()} detected (total: {self.paste_count})")
                        
                        # Detect Alt+Tab for window/tab switches
                        if key == keyboard.Key.tab and self._alt_pressed:
                            self.tab_switch_count += 1
                            print(f"🔁 Alt+Tab detected (total: {self.tab_switch_count})")
                    
                    # Record keystroke for idle timer
                    with self._lock:
                        self.last_keystroke = time.time()
                        self._key_logs.append(time.time())
                        if len(self._key_logs) > 600:
                            self._key_logs = self._key_logs[-600:]
                except Exception as e:
                    print(f"Error in keyboard on_press: {e}")

            def on_release(key):
                try:
                    with self._lock:
                        if key in (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.ctrl):
                            self._ctrl_pressed = False
                        elif key in (keyboard.Key.alt_l, keyboard.Key.alt_r,
                                     keyboard.Key.alt, keyboard.Key.alt_gr):
                            self._alt_pressed = False
                except Exception:
                    pass

            self._listener = keyboard.Listener(
                on_press=on_press, on_release=on_release, daemon=True
            )
            self._listener.start()
            print("✅ Keyboard listener started (pynput) - detecting Ctrl+C/V and Alt+Tab")
        except ImportError:
            print("❌ pynput not installed — keyboard monitoring disabled")
        except Exception as e:
            print(f"❌ Keyboard listener error: {e}")

    def record_keystroke(self):
        with self._lock: self.last_keystroke = time.time()

    def record_copy_paste(self):
        with self._lock: self.paste_count += 1

    def record_tab_switch(self):
        with self._lock: self.tab_switch_count += 1

    # FIX: also increment tab_switch_count on window focus loss
    # so OS-level Alt+Tab switches are counted
    def record_window_focus_loss(self):
        with self._lock:
            self.window_focus_loss += 1
            self.tab_switch_count  += 1  # FIX: OS-level switch = tab switch
            print(f"🪟 Window focus lost (focus_loss={self.window_focus_loss}, tab_switches={self.tab_switch_count})")  # FIX: debug

    def get_keyboard_features(self):
        with self._lock:
            return {
                "keyboard_idle_sec": round(time.time() - self.last_keystroke, 2),
                "copy_paste_events": self.paste_count,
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
            self.tab_switch_count  = 0
            self.window_focus_loss = 0
            self.last_keystroke    = time.time()


# =========================
# MERGE FEATURES
# =========================
def get_all_features(cam, kb):
    feat = {f: 0 for f in MODEL_FEATURES}
    for k, v in cam.get_camera_features().items():
        if k in feat: feat[k] = v
    for k, v in kb.get_keyboard_features().items():
        if k in feat: feat[k] = v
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
# DETECTION WITH REASONS
# =========================
def detect_with_model(cam, kb):
    features = get_all_features(cam, kb)
    try:
        ml_flag, ml_prob, shap_explanation = False, 0.0, []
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
            except Exception as e:
                print(f"ML Prediction error: {e}")

        reasons, score = [], 0

        _head = features["head_turns"]
        if   _head >= 8: reasons.append({'type': 'HEAD_MOVEMENT', 'severity': 'DANGER',   'detail': f"Excessive head turning ({_head} turns).",  'score': 3}); score += 3
        elif _head >= 3: reasons.append({'type': 'HEAD_MOVEMENT', 'severity': 'CAUTIOUS', 'detail': f"Repeated head turning ({_head} turns).",   'score': 2}); score += 2
        elif _head >= 1: reasons.append({'type': 'HEAD_MOVEMENT', 'severity': 'CAUTIOUS', 'detail': f"Head turn detected ({_head} turn(s)).",    'score': 1}); score += 1

        _gaze = features["gaze_off_screen_sec"]
        if   _gaze >= 30: reasons.append({'type': 'GAZE_TRACKING', 'severity': 'DANGER',   'detail': f"Looked away {_gaze}s total.", 'score': 3}); score += 3
        elif _gaze >= 15: reasons.append({'type': 'GAZE_TRACKING', 'severity': 'CAUTIOUS', 'detail': f"Looked away {_gaze}s total.", 'score': 2}); score += 2
        elif _gaze >=  5: reasons.append({'type': 'GAZE_TRACKING', 'severity': 'CAUTIOUS', 'detail': f"Brief gaze away ({_gaze}s).", 'score': 1}); score += 1

        _tab = features["tab_switch_count"]
        if   _tab >= 3: reasons.append({'type': 'TAB_SWITCHING', 'severity': 'DANGER',   'detail': f"Repeated tab switching ({_tab}x).", 'score': 3}); score += 3
        elif _tab >= 2: reasons.append({'type': 'TAB_SWITCHING', 'severity': 'CAUTIOUS', 'detail': f"Tab switching ({_tab}x).",          'score': 2}); score += 2
        elif _tab >= 1: reasons.append({'type': 'TAB_SWITCHING', 'severity': 'CAUTIOUS', 'detail': f"Tab switch detected.",              'score': 1}); score += 1

        _wfl = features["window_focus_loss"]
        if   _wfl >= 3: reasons.append({'type': 'WINDOW_FOCUS', 'severity': 'DANGER',   'detail': f"Window focus lost {_wfl}x.", 'score': 3}); score += 3
        elif _wfl >= 2: reasons.append({'type': 'WINDOW_FOCUS', 'severity': 'CAUTIOUS', 'detail': f"Window focus lost {_wfl}x.", 'score': 2}); score += 2
        elif _wfl >= 1: reasons.append({'type': 'WINDOW_FOCUS', 'severity': 'CAUTIOUS', 'detail': f"Window focus lost once.",    'score': 1}); score += 1

        _cp = features["copy_paste_events"]
        if   _cp >= 3: reasons.append({'type': 'COPY_PASTE', 'severity': 'DANGER',   'detail': f"Heavy copy-paste ({_cp} events).", 'score': 3}); score += 3
        elif _cp >= 2: reasons.append({'type': 'COPY_PASTE', 'severity': 'CAUTIOUS', 'detail': f"Copy-paste ({_cp}x).",             'score': 2}); score += 2
        elif _cp >= 1: reasons.append({'type': 'COPY_PASTE', 'severity': 'CAUTIOUS', 'detail': f"Copy-paste event detected.",       'score': 1}); score += 1

        _idle = features["keyboard_idle_sec"]
        if   _idle >= 120: reasons.append({'type': 'KEYBOARD_IDLE', 'severity': 'DANGER',   'detail': f"Very long idle ({_idle}s).",      'score': 3}); score += 3
        elif _idle >=  60: reasons.append({'type': 'KEYBOARD_IDLE', 'severity': 'CAUTIOUS', 'detail': f"Extended idle ({_idle}s).",        'score': 2}); score += 2
        elif _idle >=  20: reasons.append({'type': 'KEYBOARD_IDLE', 'severity': 'CAUTIOUS', 'detail': f"Keyboard idle for {_idle}s.",      'score': 1}); score += 1

        if features["phone_detected"]  == 1: reasons.append({'type': 'PHONE_DETECTED',  'severity': 'DANGER', 'detail': "Mobile phone detected!",             'score': 3}); score += 3
        if features["multiple_faces"]  == 1: reasons.append({'type': 'MULTIPLE_FACES',  'severity': 'DANGER', 'detail': "Multiple people detected in frame!", 'score': 3}); score += 3

        flag       = ml_flag or (score >= 3)
        risk_level, _ = RiskAssessment.assess_risk(score)
        reason_str = (" | ".join(r['detail'] for r in reasons)
                      if reasons else "No suspicious activity detected.")
        confidence = max(ml_prob, min(score / 10.0, 1.0))
        return flag, confidence, reason_str, features, risk_level, reasons, shap_explanation

    except Exception as e:
        return False, 0.0, f"Detection error: {str(e)}", {}, RiskAssessment.SAFE, [], []


# =========================
# LOGGING
# =========================
class CheatingLogger:
    def __init__(self, log_file="cheating_log.txt"):
        self.log_file = log_file
        if not os.path.exists(log_file):
            with open(log_file, "w", encoding="utf-8") as f:
                f.write(f"EXAM CHEATING DETECTION LOG - {datetime.now():%Y-%m-%d %H:%M:%S}\n")
                f.write("="*80 + "\n\n")

    def log_detection(self, flag, confidence, reason, features, risk_level,
                      reasons, cam_stats, shap_explanation=None):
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
                flag, confidence, reason, features, risk_level, reasons, shap = \
                    detect_with_model(cam, kb)
                logger.log_detection(flag, confidence, reason, features,
                                     risk_level, reasons, cam.get_detailed_stats(), shap)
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


# =========================
# GLOBAL STATE MANAGEMENT
# =========================
_global_state = {
    "running":         False,
    "error":           "",
    "frame_jpeg":      None,
    "fps":             0,
    "yaw":             0.0,
    "pitch":           0.0,
    "roll":            0.0,
    "gaze_ratio":      0.0,
    "gaze_dir":        "Center",
    "num_faces":       0,
    "risk_level":      "Safe",
    "risk_color":      "#2ed573",
    "risk_score":      0.0,
    "alerts":          [],
    "keys_per_sec":    0.0,
    "total_keys":      0,
    "head_turns":      0,
    "gaze_off_sec":    0.0,
    "copy_paste":      0,
    "tab_switches":    0,
    "window_losses":   0,
    "phone_detected":  False,
    "yaw_history":     [],
    "pitch_history":   [],
    "gaze_history":    [],
}
_global_state_lock = threading.Lock()
_global_cam = None
_global_kbd = None
_global_logger = None
_global_focus_monitor = None
_global_cap = None
_global_thread = None


def reset_counts():
    """Reset all counters."""
    global _global_state
    with _global_state_lock:
        _global_state["head_turns"]     = 0
        _global_state["gaze_off_sec"]   = 0.0
        _global_state["copy_paste"]     = 0
        _global_state["tab_switches"]   = 0
        _global_state["window_losses"]  = 0
        _global_state["phone_detected"] = False


def get_state():
    """Return a copy of the current global state."""
    with _global_state_lock:
        return dict(_global_state)


def start(camera_index=0):
    """Start the proctoring engine in a background thread."""
    global _global_cam, _global_kbd, _global_logger, _global_focus_monitor, _global_cap, _global_thread, _global_state
    
    if _global_thread is not None and _global_thread.is_alive():
        return  # Already running
    
    def _run_proctor():
        try:
            global _global_cam, _global_kbd, _global_logger, _global_focus_monitor, _global_cap, _global_state
            print("Initializing proctoring monitors...")
            _ensure_models_loaded()
            
            _global_cam = CameraMonitor()
            _global_kbd = KeyboardMonitor()
            _global_logger = CheatingLogger()
            _global_focus_monitor = WindowFocusMonitor(on_focus_lost=_global_kbd.record_window_focus_loss)
            
            _global_cap = cv2.VideoCapture(camera_index)
            if not _global_cap.isOpened():
                with _global_state_lock:
                    _global_state["error"] = "Cannot open camera"
                    _global_state["running"] = False
                return
            
            _global_kbd.start_logging()
            
            with _global_state_lock:
                _global_state["running"] = True
                _global_state["error"] = ""
            
            frame_count = 0
            last_eval = time.time()
            last_fps_time = time.time()
            frame_count_for_fps = 0
            
            print("Proctoring engine started successfully")
            
            while True:
                ret, frame = _global_cap.read()
                if not ret:
                    break
                
                frame_count += 1
                frame_count_for_fps += 1
                now = time.time()
                
                # Process frame through camera monitor
                res = _global_cam.process_frame(frame)
                
                # Update FPS
                if now - last_fps_time >= 1.0:
                    fps = frame_count_for_fps / (now - last_fps_time)
                    last_fps_time = now
                    frame_count_for_fps = 0
                else:
                    fps = 0
                
                # Evaluate every 3 seconds
                if now - last_eval >= 3.0:
                    last_eval = now
                    flag, confidence, reason, features, risk_level, reasons, shap = \
                        detect_with_model(_global_cam, _global_kbd)
                    _global_logger.log_detection(flag, confidence, reason, features,
                                                 risk_level, reasons, _global_cam.get_detailed_stats(), shap)
                
                # Encode frame to JPEG for display
                ret, jpeg_data = cv2.imencode('.jpg', frame)
                
                # Update global state
                with _global_state_lock:
                    _global_state["fps"] = fps
                    if ret:
                        _global_state["frame_jpeg"] = jpeg_data.tobytes()
                    _global_state["yaw"] = _global_cam.live.yaw
                    _global_state["pitch"] = _global_cam.live.pitch
                    _global_state["roll"] = _global_cam.live.roll
                    _global_state["gaze_ratio"] = _global_cam.live.gaze_ratio
                    _global_state["gaze_dir"] = _global_cam.live.gaze_dir
                    _global_state["num_faces"] = _global_cam.live.num_faces
                    _global_state["risk_level"] = _global_cam.live.risk_level
                    _global_state["risk_color"] = _global_cam.live.risk_color
                    _global_state["risk_score"] = _global_cam.live.risk_score
                    _global_state["alerts"] = _global_cam.live.alerts
                    
                    # Keyboard metrics
                    kbd_feat = _global_kbd.get_keyboard_features()
                    _global_state["copy_paste"] = kbd_feat.get("copy_paste_events", 0)
                    _global_state["tab_switches"] = kbd_feat.get("tab_switch_count", 0)
                    _global_state["window_losses"] = kbd_feat.get("window_focus_loss", 0)
                    _global_state["keys_per_sec"] = _global_kbd.get_burst_kps()
                    _global_state["total_keys"] = len(_global_kbd.key_logs)
                    
                    # Camera metrics
                    cam_feat = _global_cam.get_camera_features()
                    _global_state["head_turns"] = cam_feat.get("head_turns", 0)
                    _global_state["gaze_off_sec"] = cam_feat.get("gaze_off_screen_sec", 0.0)
                    _global_state["phone_detected"] = bool(_global_cam.phone_detected)
                    
                    # History for charts
                    _global_state["yaw_history"].append(_global_cam.live.yaw)
                    _global_state["pitch_history"].append(_global_cam.live.pitch)
                    _global_state["gaze_history"].append(_global_cam.live.gaze_ratio)
                    
                    # Keep only last 60 samples
                    if len(_global_state["yaw_history"]) > 60:
                        _global_state["yaw_history"] = _global_state["yaw_history"][-60:]
                    if len(_global_state["pitch_history"]) > 60:
                        _global_state["pitch_history"] = _global_state["pitch_history"][-60:]
                    if len(_global_state["gaze_history"]) > 60:
                        _global_state["gaze_history"] = _global_state["gaze_history"][-60:]
                
                time.sleep(0.033)  # ~30 fps
        
        except Exception as e:
            with _global_state_lock:
                _global_state["error"] = str(e)
                _global_state["running"] = False
            print(f"Proctoring engine error: {e}")
        finally:
            # Cleanup
            if _global_cap:
                _global_cap.release()
            if _global_focus_monitor:
                _global_focus_monitor.stop()
            if _global_kbd:
                _global_kbd.stop_logging()
            with _global_state_lock:
                _global_state["running"] = False
            print("Proctoring engine stopped")
    
    # Start in background thread
    _global_thread = threading.Thread(target=_run_proctor, daemon=True)
    _global_thread.start()


if __name__ == "__main__":
    main()