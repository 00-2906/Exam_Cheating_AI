# Quick Reference - Metrics System

## 🎯 Risk Score Guide

```
0% ────────────── 40% ────────────── 75% ────────────── 100%
│                │                  │                  │
🟢 SAFE          🟠 CAUTION         🔴 DANGER
```

## 📊 Scoring Points

| Violation | Threshold | Points |
|-----------|-----------|--------|
| **Head Yaw** ±30° | Extreme | 40 |
| **Head Yaw** ±20° | High | 25 |
| **Head Yaw** ±10° | Moderate | 10 |
| **Head Pitch** ±30° | Extreme | 35 |
| **Head Pitch** ±20° | High | 20 |
| **Head Pitch** ±12° | Moderate | 8 |
| **Head Roll** ±35° | Extreme | 15 |
| **Head Roll** ±20° | High | 8 |
| **Gaze Away** >0.35 | Extreme | 30 |
| **Gaze Away** >0.28 | High | 20 |
| **Gaze Away** >0.18 | Moderate | 8 |
| **No Face** | Critical | 50 |
| **Multiple Faces** | Critical | 45 |

## 📈 Examples

**Perfect Exam Session**
- All metrics normal → 0 points → 0% SAFE ✅

**Checking Notes (Head Down)**
- Pitch -18° (8) + Gaze 0.25 (20) = 28 points → 28% SAFE ✅

**Looking at Neighbor (Extreme)**
- Yaw +45° (40) + Pitch +15° (8) + Gaze 0.35 (30) = 78 points → 78% DANGER 🔴

**Critical Situation**
- No face (50) or Multiple faces (45) → Automatic 45-50% → DANGER/CAUTION

## 🔍 What Gets Measured

| Metric | Normal | Caution | Danger |
|--------|--------|---------|--------|
| **Head Yaw** | ±0-10° | ±10-30° | ±30°+ |
| **Head Pitch** | ±0-12° | ±12-30° | ±30°+ |
| **Gaze Direction** | Center | Side | Away |
| **Gaze Deviation** | 0.0-0.18 | 0.18-0.28 | 0.28+ |
| **Face Count** | 1 | 0 | 2+ |

## ✅ Live Metrics in Dashboard

- **HEAD YAW**: Left ←→ Right (±90°)
- **HEAD PITCH**: Up ↑↓ Down (±90°)
- **HEAD ROLL**: Tilt (±90°)
- **GAZE**: Center/Side/Away with deviation
- **FACES**: Count of detected faces
- **KEYS/SEC**: Typing speed (keys per second)

## 📊 Cumulative Session Stats

These accumulate over the entire exam:
- **Head Turns**: Count of distinct head turns (±8° threshold)
- **Gaze Away Time**: Total seconds looking away (cumulative)
- **Tab Switches**: Number of application switches
- **Copy/Paste Events**: Number of Ctrl+C or Ctrl+V
- **Head Roll**: Maximum tilt observed
- **Window Focus Loss**: Times app lost focus
- **Phone Detection**: If phone detected in frame

## 🚨 What Triggers Flags

| Violation | Points | Severity | Action |
|-----------|--------|----------|--------|
| Moderate head turn | 10-25 | ⚠️ | Monitor |
| Looking at notes | 8-20 | ⚠️ | Monitor |
| Extreme head turn | 40 | 🚨 | Alert |
| No face detected | 50 | 🚨 | Alert |
| Multiple faces | 45 | 🚨 | Alert |
| Any 75%+ | N/A | 🚨 | Flag exam |

## 💡 Student Tips

**To maintain LOW risk score:**
- ✅ Look straight at exam (deviation < 0.18)
- ✅ Keep head still (yaw/pitch < ±10°)
- ✅ Don't look around (no > ±30°)
- ✅ Ensure good lighting (face detection)
- ✅ Only you in frame (1 face)
- ✅ Type naturally (consistent keys/sec)
- ✅ Stay focused (minimal tab switches)

**Activities that trigger flags:**
- ❌ Looking down repeatedly (notes)
- ❌ Looking away from screen (neighbors)
- ❌ Tilting head (phone cheating)
- ❌ Turning extreme angles
- ❌ Switching applications
- ❌ Copying answers
- ❌ Multiple people in frame

## 🔧 Diagnostic Test

Run: `python test_metrics.py`

Tests:
- ✅ Risk score calculations
- ✅ Head angle measurements
- ✅ Gaze accumulation
- ✅ All thresholds verified

## 📞 Support

**Issue**: Risk score not updating
- Check: Camera can detect face
- Check: Lighting is adequate
- Check: Engine is running (`engine.start()`)

**Issue**: Head yaw always 0°
- Check: Face is visible to camera
- Check: Face landmarks detected
- Run: `test_metrics.py` diagnostic

**Issue**: Gaze away not accumulating
- Check: Face is clearly visible
- Check: Eye landmarks detected
- Check: Session still running

---

**All metrics tested and validated** ✅  
**System ready for production** 🚀
