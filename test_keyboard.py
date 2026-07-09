#!/usr/bin/env python3
"""
Keyboard Event Diagnostic Tool
Test if copy/paste and tab switch detection is working
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
from proctor_engine import KeyboardMonitor

def test_keyboard_events():
    """Test keyboard monitoring for copy/paste and tab switches."""
    
    print("\n" + "="*80)
    print("⌨️  KEYBOARD EVENT DIAGNOSTIC TEST")
    print("="*80)
    
    print("\nInitializing keyboard monitor...")
    kbd = KeyboardMonitor()
    
    print("\n" + "-"*80)
    print("INSTRUCTIONS:")
    print("-"*80)
    print("""
1. Ctrl+C and Ctrl+V test (10 seconds):
   - Press Ctrl+C 3 times
   - Press Ctrl+V 2 times
   - Current count will display below

2. Alt+Tab test (5 seconds):
   - Press Alt+Tab 2 times to switch windows
   - Watch for detection

3. Regular typing test:
   - Type some text normally
   - Keys per second should update

Starting in 3 seconds... Press Ctrl+C or Alt+Tab now!
""")
    
    print("-"*80)
    
    # Test loop - 20 seconds
    start_time = time.time()
    last_report = start_time
    
    try:
        while time.time() - start_time < 20:
            now = time.time()
            
            # Report every 2 seconds
            if now - last_report >= 2:
                last_report = now
                feat = kbd.get_keyboard_features()
                
                elapsed = int(now - start_time)
                print(f"\n[{elapsed}s] Current metrics:")
                print(f"  📋 Copy/Paste Events: {feat['copy_paste_events']}")
                print(f"  🔁 Tab Switches: {feat['tab_switch_count']}")
                print(f"  ⌨️  Keys logged: {len(kbd.key_logs)}")
                print(f"  ⏱️  Idle time: {feat['keyboard_idle_sec']:.1f}s")
                print(f"  📊 Typing rate: {kbd.get_burst_kps():.2f} kps")
                
                # Detect if Ctrl/Alt pressed
                ctrl_status = "PRESSED" if kbd._ctrl_pressed else "not pressed"
                alt_status = "PRESSED" if kbd._alt_pressed else "not pressed"
                print(f"  🔧 Ctrl: {ctrl_status}, Alt: {alt_status}")
            
            time.sleep(0.5)
    
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    
    print("\n" + "-"*80)
    print("FINAL RESULTS:")
    print("-"*80)
    
    final_feat = kbd.get_keyboard_features()
    
    print(f"\n📋 Copy/Paste Events: {final_feat['copy_paste_events']}")
    print(f"🔁 Tab Switches: {final_feat['tab_switch_count']}")
    print(f"⌨️  Total Keys Pressed: {len(kbd.key_logs)}")
    print(f"📊 Average Typing Rate: {kbd.get_burst_kps():.2f} kps")
    print(f"⏱️  Idle Time: {final_feat['keyboard_idle_sec']:.1f}s")
    
    print("\n" + "="*80)
    
    # Validation
    if final_feat['copy_paste_events'] >= 1:
        print("✅ Copy/Paste Detection: WORKING")
    else:
        print("❌ Copy/Paste Detection: NOT WORKING - No Ctrl+C/V events detected")
    
    if final_feat['tab_switch_count'] >= 1:
        print("✅ Tab Switch Detection: WORKING")
    else:
        print("⚠️  Tab Switch Detection: Not tested (no Alt+Tab)")
    
    if len(kbd.key_logs) >= 1:
        print("✅ Keystroke Logging: WORKING")
    else:
        print("❌ Keystroke Logging: NOT WORKING - No keys detected")
    
    print("="*80 + "\n")
    
    # Cleanup
    kbd.stop_logging()

if __name__ == "__main__":
    test_keyboard_events()
