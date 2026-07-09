#!/usr/bin/env python
"""Test that risk score is properly capped at 100% after fix."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from proctor_engine import LiveState

print("=" * 70)
print("RISK SCORE FIX TEST - Verifying 0-100% Cap")
print("=" * 70)

# Create a LiveState instance
live = LiveState()

test_cases = [
    # (yaw, pitch, roll, gaze_ratio, num_faces, expected_max_percentage)
    (0, 0, 0, 0.0, 1, 0),
    (35, 0, 0, 0.0, 1, 25),  # Extreme yaw only
    (0, 35, 0, 0.0, 1, 20),  # Extreme pitch only  
    (35, 35, 0, 0.0, 1, 45), # Yaw + Pitch
    (35, 35, 40, 0.40, 0, 100),  # ALL FLAGS - should max at 100%
    (35, 35, 40, 0.40, 2, 100),  # ALL FLAGS with multiple faces - should max at 100%
]

print("\nTest Cases:")
print("-" * 70)

all_passed = True
for i, (yaw, pitch, roll, gaze, faces, expected_max) in enumerate(test_cases, 1):
    live.update(yaw, pitch, roll, gaze, faces)
    displayed_pct = int(live.risk_score * 100)
    
    # Check that score doesn't exceed expected max
    passed = displayed_pct <= expected_max
    status = "✅ PASS" if passed else "❌ FAIL"
    
    print(f"\n#{i}: {status}")
    print(f"  Input: yaw={yaw:+.0f}° pitch={pitch:+.0f}° roll={roll:+.0f}° gaze={gaze:.2f} faces={faces}")
    print(f"  Score: {displayed_pct}%")
    print(f"  Status: {live.risk_level}")
    print(f"  Max allowed: {expected_max}%")
    
    if not passed:
        all_passed = False
        print(f"  ❌ ERROR: {displayed_pct}% exceeds max {expected_max}%")

print("\n" + "=" * 70)
if all_passed:
    print("✅ ALL TESTS PASSED - Risk score properly capped at 100%")
else:
    print("❌ SOME TESTS FAILED - Risk score still exceeding limits")
print("=" * 70)
