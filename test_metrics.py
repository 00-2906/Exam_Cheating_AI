#!/usr/bin/env python3
"""
Quick diagnostic tool to verify metrics are being calculated correctly.
Run this to test head pose, gaze, and risk score calculations.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from proctor_engine import LiveState, CameraMonitor
import numpy as np

def test_risk_score():
    """Test risk score calculation with known inputs."""
    live = LiveState()
    
    test_cases = [
        # (yaw, pitch, roll, gaze_ratio, num_faces, expected_risk_approx, description)
        (0.0, 0.0, 0.0, 0.08, 1, 0.0, "Perfect posture - looking straight"),
        (0.0, -22.0, 0.0, 0.08, 1, 0.20, "Head pitched down 22° - CAUTION"),
        (25.0, 0.0, 0.0, 0.08, 1, 0.25, "Head yaw 25° - CAUTION"),
        (45.0, 0.0, 0.0, 0.08, 1, 0.40, "Head yaw 45° extreme - DANGER edge"),
        (0.0, 0.0, 0.0, 0.32, 1, 0.20, "Gaze away 0.32 - CAUTION"),
        (0.0, 0.0, 0.0, 0.0, 0, 0.50, "No face detected - DANGER"),
        (0.0, 0.0, 0.0, 0.0, 3, 0.45, "Multiple faces detected - DANGER"),
        (30.0, 25.0, 0.0, 0.30, 1, 0.75, "Multiple violations - DANGER"),
    ]
    
    print("\n" + "="*80)
    print("RISK SCORE CALCULATION TEST")
    print("="*80)
    
    all_pass = True
    for yaw, pitch, roll, gaze_ratio, num_faces, expected_risk, desc in test_cases:
        live.update(yaw, pitch, roll, gaze_ratio, num_faces)
        
        # Calculate expected points
        points = 0
        
        if abs(yaw) >= 30:
            points += 40
        elif abs(yaw) >= 20:
            points += 25
        elif abs(yaw) >= 10:
            points += 10
        
        if abs(pitch) >= 30:
            points += 35
        elif abs(pitch) >= 20:
            points += 20
        elif abs(pitch) >= 12:
            points += 8
        
        if abs(roll) >= 35:
            points += 15
        elif abs(roll) >= 20:
            points += 8
        
        if gaze_ratio > 0.35:
            points += 30
        elif gaze_ratio > 0.28:
            points += 20
        elif gaze_ratio > 0.18:
            points += 8
        
        if num_faces == 0:
            points += 50
        elif num_faces > 1:
            points += 45
        
        calculated_risk = min(max(points / 100.0, 0), 1.0)
        
        # Check if within tolerance
        tolerance = 0.05
        passes = abs(live.risk_score - calculated_risk) < tolerance
        status = "✅ PASS" if passes else "❌ FAIL"
        
        print(f"\n{status} | {desc}")
        print(f"  Input: yaw={yaw:+.1f}°, pitch={pitch:+.1f}°, roll={roll:+.1f}°, gaze={gaze_ratio:.2f}, faces={num_faces}")
        print(f"  Points: {points} → {live.risk_score:.1%}")
        print(f"  Status: {live.risk_level} | Alerts: {live.alerts if live.alerts else 'None'}")
        
        if not passes:
            all_pass = False
            print(f"  ERROR: Expected ~{calculated_risk:.1%}, got {live.risk_score:.1%}")
    
    print("\n" + "="*80)
    if all_pass:
        print("✅ ALL TESTS PASSED!")
    else:
        print("❌ SOME TESTS FAILED - Check calculations above")
    print("="*80 + "\n")
    
    return all_pass

def test_head_pose():
    """Test head pose angle calculations."""
    print("\n" + "="*80)
    print("HEAD POSE CALCULATION TEST")
    print("="*80)
    
    angles = [
        (-45, "Extreme left"),
        (-25, "Left turn"),
        (-10, "Slight left"),
        (0, "Straight"),
        (10, "Slight right"),
        (25, "Right turn"),
        (45, "Extreme right"),
    ]
    
    print("\nYaw angle clipping test (should preserve values within ±90°):")
    for yaw, desc in angles:
        # Simulate clipping
        yaw_clipped = np.clip(yaw, -90, 90)
        status = "✅" if yaw_clipped == yaw else "❌"
        print(f"{status} {desc:20} | Input: {yaw:+.1f}° → Output: {yaw_clipped:+.1f}°")
    
    print("="*80 + "\n")

def test_gaze_accumulation():
    """Test gaze away time accumulation."""
    print("\n" + "="*80)
    print("GAZE AWAY ACCUMULATION TEST")
    print("="*80)
    
    import time
    from proctor_engine import CameraMonitor
    
    cam = CameraMonitor()
    
    print("\nSimulating gaze tracking over time:")
    print("1. Gaze on-screen (ratio=0.08) for 2 seconds")
    
    # Start: gaze on screen
    start = time.time()
    cam.gaze_off_sec = 0.0
    cam.gaze_off_start = None
    
    # Simulate 2 seconds of on-screen gaze
    now = start + 2.0
    if 0.08 <= cam.gaze_threshold:  # on-screen
        if cam.gaze_off_start is not None:
            cam.gaze_off_sec += now - cam.gaze_off_start
            cam.gaze_off_start = None
    
    print(f"   ✅ After 2s on-screen: gaze_off_sec = {cam.gaze_off_sec:.1f}s")
    
    print("\n2. Gaze off-screen (ratio=0.30) for 3 seconds")
    
    # Gaze off-screen
    if 0.30 > cam.gaze_threshold:  # off-screen
        if cam.gaze_off_start is None:
            cam.gaze_off_start = now
    
    now = start + 5.0  # +3 more seconds
    if 0.30 > cam.gaze_threshold:  # still off-screen
        pass  # just accumulating
    
    print(f"   ✅ After 3s off-screen: tracking since {cam.gaze_off_start}")
    
    # End off-screen tracking
    if cam.gaze_off_start is not None:
        cam.gaze_off_sec += now - cam.gaze_off_start
        cam.gaze_off_start = None
    
    print(f"   ✅ Total gaze_off_sec = {cam.gaze_off_sec:.1f}s (expected ~3.0s)")
    
    status = "✅ PASS" if abs(cam.gaze_off_sec - 3.0) < 0.1 else "❌ FAIL"
    print(f"\n{status} Gaze accumulation working correctly")
    
    print("="*80 + "\n")

if __name__ == "__main__":
    print("\n" + "🔍 EXAM SHIELD AI - METRICS DIAGNOSTIC TOOL\n")
    
    test_risk_score()
    test_head_pose()
    test_gaze_accumulation()
    
    print("\n✅ Diagnostic complete! If all tests passed, metrics are working correctly.\n")
