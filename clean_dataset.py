# ==============================
# AI-Based Exam Cheating Detection
# clean_dataset.py  —  Clean + augment dataset, then retrain
# ==============================

import pandas as pd
import numpy as np

DATA_PATH  = r"C:\Users\hamna_u5hc2zx\Downloads\Exam_Cheating_Data.xlsx"
CLEAN_PATH = r"C:\Users\hamna_u5hc2zx\Downloads\Exam_Cheating_Data_Cleaned.xlsx"

np.random.seed(42)
df = pd.read_excel(DATA_PATH)
df = df.dropna(axis=1, how='all')
print(f"Original rows: {len(df)}")

# ─── Fix 1: Remove 45 out-of-range window_focus_loss rows ────────────────────
df = df[df['window_focus_loss'] <= 3].copy()
print(f"After removing bad window_focus_loss rows: {len(df)}")

# ─── Fix 2: Drop mouse_idle_sec — nearly identical mean for both classes ─────
# cheat mean: 29.18  vs  non-cheat mean: 29.39  → useless feature
df = df.drop(columns=['mouse_idle_sec'])
print("Dropped mouse_idle_sec (not useful for prediction)")

# ─── Fix 3: Add synthetic extreme cheating rows ───────────────────────────────
# Your model has never seen tab_switches=8 + keyboard_idle=55 together.
# These rows teach the model what extreme-but-real cheating looks like.
n = 150  # number of synthetic rows to add

extreme_cheat = pd.DataFrame({
    'head_turns':          np.random.randint(4, 9,  n),
    'gaze_off_screen_sec': np.random.randint(45, 70, n),
    'tab_switch_count':    np.random.randint(6, 9,  n),
    'window_focus_loss':   np.random.randint(2, 4,  n),
    'keyboard_idle_sec':   np.random.randint(40, 60, n),
    'copy_paste_events':   np.random.randint(2, 6,  n),
    'phone_detected':      np.random.randint(0, 2,  n),
    'multiple_faces':      np.random.randint(0, 2,  n),
    'cheating_label':      1
})

# ─── Fix 4: Add synthetic extreme NON-cheating rows ──────────────────────────
# Model also needs to know that high idle times alone don't mean cheating.
extreme_clean = pd.DataFrame({
    'head_turns':          np.random.randint(0, 3,  n),
    'gaze_off_screen_sec': np.random.randint(40, 70, n),
    'tab_switch_count':    np.random.randint(0, 2,  n),
    'window_focus_loss':   np.random.randint(0, 2,  n),
    'keyboard_idle_sec':   np.random.randint(40, 60, n),
    'copy_paste_events':   np.random.randint(0, 2,  n),
    'phone_detected':      np.zeros(n, dtype=int),
    'multiple_faces':      np.zeros(n, dtype=int),
    'cheating_label':      0
})

df_augmented = pd.concat([df, extreme_cheat, extreme_clean], ignore_index=True)
df_augmented = df_augmented.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

print(f"After augmentation: {len(df_augmented)} rows")
print(f"Class distribution:\n{df_augmented['cheating_label'].value_counts()}")

# ─── Save ─────────────────────────────────────────────────────────────────────
df_augmented.to_excel(CLEAN_PATH, index=False)
print(f"\n✅ Cleaned + augmented dataset saved → {CLEAN_PATH}")
print("\nNext steps:")
print("  1. Open train_model.py")
print("  2. Change DATA_PATH to point to Exam_Cheating_Data_Cleaned.xlsx")
print("  3. Remove 'mouse_idle_sec' from FEATURE_COLS in train_model.py and predict.py")
print("  4. Retrain")