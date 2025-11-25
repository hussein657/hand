"""
Test SignASL Download - Quick Test Script

This tests downloading a few words from SignASL.org to verify the scraper works.
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

# Import the main download functions
from download_from_signasl import *

# Test with just a few words
TEST_WORDS = ['hello', 'thanks', 'yes', 'no', 'help']

print("\n" + "="*80)
print("🧪 TESTING SignASL.org DOWNLOAD")
print("="*80 + "\n")

print(f"Testing with {len(TEST_WORDS)} words: {', '.join(TEST_WORDS)}\n")

total_downloaded = 0
successful = 0

for word in TEST_WORDS:
    print(f"\n{'='*80}")
    print(f"Testing: {word}")
    print('='*80)
    
    try:
        count = download_sign_videos(word)
        total_downloaded += count
        if count > 0:
            successful += 1
        
        # Small delay
        time.sleep(1)
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")

print("\n" + "="*80)
print("📊 TEST RESULTS")
print("="*80)
print(f"Words tested: {len(TEST_WORDS)}")
print(f"Successful: {successful}")
print(f"Videos downloaded: {total_downloaded}")
print("="*80 + "\n")

if total_downloaded > 0:
    print("✅ Test successful! Videos downloaded.")
    print(f"📁 Check: {Config.RAW_DIR}")
else:
    print("⚠️  No videos downloaded. Possible reasons:")
    print("1. SignASL.org structure changed")
    print("2. Videos are embedded (YouTube/Vimeo)")
    print("3. Network or permission issues")
    print("\n📄 Check debug HTML files in:", Config.METADATA_DIR)
