# ExamShield AI - Sensor Parameters Guide

## 📊 Understanding the Dashboard Metrics

This guide explains what each parameter measures, where it comes from, and **how much movement is needed** to trigger detection.

---

## 🔴 REAL-TIME SENSOR METRICS (Top Section)

These metrics update **in real-time** as the camera captures frames (30 FPS).

### 1️⃣ HEAD YAW (Left ↔ Right)
**What it measures**: Horizontal head rotation  
**Where it comes from**: MediaPipe Face Landmarker 3D pose estimation  
**Current value**: +0.0° (looking straight ahead)  
**Range**: -90° (far left) to +90° (far right)

**How much movement triggers detection**:
| Angle Range | Severity | Trigger |
|-------------|----------|---------|
| ±8° - ±14° | CAUTIOUS | ⚠️ Minor flag (small head turn detected) |
| ±15° or more | DANGER | 🔴 Major flag (extreme head turn) |

**Example**: Turn your head ~8° left/right = **head turn counted**

---

### 2️⃣ HEAD PITCH (Up ↑ Down)
**What it measures**: Vertical head tilt (looking up/down)  
**Where it comes from**: MediaPipe Face Landmarker 3D pose estimation  
**Current value**: -13.8° (looking down ~14 degrees)  
**Range**: -90° (looking down) to +90° (looking up)

**How much movement triggers detection**:
| Angle Range | Severity | Trigger |
|-------------|----------|---------|
| 10° - 19° | CAUTIOUS | ⚠️ Looking down/up noticeably |
| ±20° or more | DANGER | 🔴 Excessive downward/upward gaze |

**Example**: Look down 15° = **CAUTIOUS flag** (might be copying from desk)

---

### 3️⃣ HEAD ROLL (Tilt)
**What it measures**: Head tilt left/right (tilting ear toward shoulder)  
**Where it comes from**: MediaPipe Face Landmarker 3D pose estimation  
**Current value**: +0.0° (head upright)  
**Range**: -90° (tilted right) to +90° (tilted left)

**How much movement triggers detection**:
| Angle Range | Severity | Trigger |
|-------------|----------|---------|
| 15° - 29° | WARNING | ⚠️ Head tilt detected |
| ≥30° | DANGER | 🔴 Extreme head tilt |

**Example**: Tilt head 20° toward shoulder = **WARNING** (possible shoulder-checking behavior)

---

### 4️⃣ GAZE (Eye Direction)
**What it measures**: Where eyes are looking relative to face center  
**Where it comes from**: MediaPipe Face Landmarks (iris position vs face bounds)  
**Display Options**: 
- **Center**: Eyes looking straight ahead (deviation < 0.10)
- **Side**: Eyes looking left/right (deviation 0.10 - 0.20)
- **Away**: Eyes looking far off-screen (deviation > 0.20)

**Deviation values**:
| Deviation | Status | Meaning |
|-----------|--------|---------|
| 0.00 - 0.09 | ✅ Center | Eyes on exam |
| 0.10 - 0.20 | ⚠️ Side | Eyes glancing away |
| > 0.20 | 🔴 Away | Eyes off-screen (flagged) |

**Example**: 
- Deviation 0.06 = Looking straight at screen ✅
- Deviation 0.18 = Glancing to the side ⚠️
- Deviation 0.25 = Looking away at neighbor 🔴

---

### 5️⃣ FACES (Face Detection Count)
**What it measures**: Number of faces detected in camera frame  
**Where it comes from**: MediaPipe Face Landmarker  
**Normal**: **1 detected** = Just you taking exam  
**Flag trigger**: 
- **> 1 face detected** = 🔴 **DANGER** (someone else in frame)
- **0 faces detected** = ⚠️ Not facing camera

---

### 6️⃣ KEYS/SEC (Keyboard Activity)
**What it measures**: Key presses per second  
**Where it comes from**: Windows keyboard monitoring via `pynput`  
**Current value**: 0.2 kps (1 total key)  
**Idle threshold**: 40 seconds of no keystrokes

**Activity levels**:
| KPS | Activity | Meaning |
|-----|----------|---------|
| 0.0 - 0.5 | 🟡 Low | Paused/thinking or cheating via mouse |
| 0.5 - 2.0 | 🟢 Normal | Regular typing during exam |
| 2.0 - 5.0+ | 🟠 High | Rapid typing (copy-pasting, rushing) |
| Idle > 40s | 🔴 Flagged | Haven't typed in 40+ seconds |

---

## 📈 CUMULATIVE SESSION STATS (Bottom Section)

These metrics **accumulate over the entire exam session** (bottom 4 columns).

### 🔷 Head Turns
**What it measures**: Total count of distinct head rotation events  
**How it's counted**: Each time head crosses ±8° threshold from previous state, it counts as 1 turn

**Example progression**:
- Start: 0 turns
- Turn head left (cross ±8°): 1 turn
- Turn back to center: 1 turn (no new count)
- Turn head right (cross ±8°): 2 turns ← **new** crossing detected

**Flag thresholds**:
| Count | Severity | Trigger |
|-------|----------|---------|
| 1 | ⚠️ CAUTIOUS | Minor suspicion |
| 3-5 | ⚠️ CAUTIOUS | Repeated turning |
| ≥6 | 🔴 DANGER | Excessive head movement |

---

### 🔷 Gaze Away (seconds)
**What it measures**: Total time eyes spent looking away (deviation > 0.20)  
**How it's counted**: Accumulated seconds where gaze_ratio > 0.20  
**Example**: 5 different 2-second glances = 10 seconds total

**Flag thresholds**:
| Time | Severity | Trigger |
|------|----------|---------|
| 5-10s | ⚠️ CAUTIOUS | Some off-screen looking |
| 15-20s | ⚠️ WARNING | Suspicious off-screen time |
| ≥30s | 🔴 DANGER | Extreme off-screen behavior |

---

### 🔷 Tab Switches
**What it measures**: Number of times student switched to different application/tab  
**How it's counted**: Monitored via Windows API (WinEventHook)  
**Example**:
- Focus on Exam App: 0
- Switch to Chrome: 1
- Switch to Notes App: 2
- Back to Exam App: 2 (still counts as 2 total switches)

**Flag thresholds**:
| Count | Severity | Trigger |
|-------|----------|---------|
| 1-2 | ⚠️ CAUTIOUS | Minor app switching |
| 3-5 | ⚠️ WARNING | Multiple app switches |
| ≥6 | 🔴 DANGER | Excessive context switching |

---

### 🔷 Copy/Paste
**What it measures**: Number of copy or paste operations detected  
**How it's counted**: Windows keyboard monitoring for Ctrl+C and Ctrl+V  
**Example**:
- Ctrl+C (copy): 1 event
- Ctrl+V (paste): 1 event
- Ctrl+C again: 2 events
- **Total: 2 events**

**Flag thresholds**:
| Count | Severity | Trigger |
|-------|----------|---------|
| 1-2 | ⚠️ CAUTIOUS | Some clipboard usage |
| 3-5 | ⚠️ WARNING | Multiple copy/paste |
| ≥6 | 🔴 DANGER | Excessive clipboard operations |

---

## 🎯 RISK SCORE CALCULATION

The **"Risk score: 50%"** at the top combines all metrics:

```
Risk Score = (Sum of all violation scores) / 10 × 100%
```

**Score breakdown**:
| Score | Risk Level | Color | Meaning |
|-------|-----------|-------|---------|
| 0-20% | 🟢 SAFE | Green | No suspicious behavior |
| 21-40% | 🟡 CAUTIOUS | Yellow | Minor concerns |
| 41-60% | 🟠 WARNING | Orange | Moderate cheating indicators |
| 61%+ | 🔴 DANGER | Red | High cheating probability |

**Example**: 
- 1 head turn = +1 point
- 2 tab switches = +2 points  
- 5 seconds gaze away = +1 point
- Total: 4/10 = 40% (CAUTIOUS)

---

## 🔧 How Movement Gets Tracked

### Real-Time Processing Loop (30 FPS)
```
1. Camera captures frame (33ms per frame)
   ↓
2. MediaPipe detects face landmarks
   ↓
3. Calculate head angles (Yaw, Pitch, Roll) using solvePnP
   ↓
4. Calculate gaze ratio from eye landmarks
   ↓
5. Count faces in frame
   ↓
6. Check if angles cross thresholds:
   - Head turn: |yaw| crosses 8° boundary? → count++
   - Gaze away: gaze_ratio > 0.20? → add to timer
   - Excessive angles: pitch >= 20°? → raise flag
   ↓
7. Update cumulative metrics
   ↓
8. Display on dashboard
```

---

## 💡 Tips for Students

**To pass proctoring checks**:
- ✅ Keep eyes on screen (deviation < 0.10)
- ✅ Keep head still (minimize yaw/pitch/roll)
- ✅ Don't switch tabs/apps (stay on exam)
- ✅ Don't copy/paste answers (type them)
- ✅ Don't look around (especially at others)
- ✅ Maintain upright posture (pitch < 10°)

**What's being monitored**:
- 🎥 Face detection via webcam (30 FPS)
- 👀 Eye gaze direction (continuous)
- 🔄 Head rotation (8° threshold sensitivity)
- ⌨️ Keyboard activity (keystroke monitoring)
- 🖱️ Application switching (window focus monitoring)
- 📋 Clipboard activity (Ctrl+C/Ctrl+V detection)

---

## 🔬 Technical Details

### MediaPipe Face Landmarker
- **Input**: Webcam video frame (640x480 or higher)
- **Output**: 468 facial landmarks + head pose (yaw, pitch, roll)
- **Accuracy**: ±2-3° for angles
- **Speed**: ~10-15ms per frame

### Head Pose Calculation
Uses **solvePnP** algorithm:
- Maps 3D face model to 2D image landmarks
- Solves for camera rotation matrix
- Extracts Euler angles (Yaw, Pitch, Roll)
- Filters using running average (smoothing)

### Gaze Direction Calculation
```
gaze_ratio = |iris_x - face_center_x| / face_width
- 0.0 = iris exactly at face center
- 0.5 = iris at edge of face
- > 0.20 = iris outside normal range (looking away)
```

---

## ⚠️ False Positives

Some behaviors might trigger flags incorrectly:
- **Wearing glasses**: May affect iris detection (deviation slightly higher)
- **Looking down to take notes**: Counts as pitch-down detection
- **Adjusting posture**: Might register as head turn
- **Low lighting**: Harder to detect iris position accurately

**Solution**: These are typically **minor flags** that don't alone trigger failure. Multiple simultaneous flags raise overall risk score.

---

## 📞 Need Help?

If you see unexpected flags:
1. Check lighting (make sure face is well-lit)
2. Ensure camera is at eye level
3. Verify no reflections on glasses
4. Keep head relatively still during exam
5. Check that only 1 person is in frame

---

**Last Updated**: 2026  
**System**: ExamShield AI v1.0
