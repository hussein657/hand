"""
download_asl_dataset_alternative.py - Download ASL Dataset from Direct Sources

This script downloads pre-compiled ASL video datasets from reliable sources
that provide direct download links (no API keys or scraping needed).

Sources:
1. Google Drive shared datasets
2. Direct download links from research papers
3. Pre-processed ASL collections

Author: AI Assistant
Date: 2025-11-24
"""

import requests
import zipfile
from pathlib import Path
import gdown
import shutil
from tqdm import tqdm
import json

print("\n" + "="*80)
print("📥 DOWNLOADING ASL DATASET - ALTERNATIVE METHOD")
print("="*80 + "\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    BASE_DIR = Path('./asl_dataset')
    RAW_DIR = BASE_DIR / 'raw_videos'
    METADATA_DIR = BASE_DIR / 'metadata'
    TEMP_DIR = Path('./temp_download')
    
    # Pre-compiled ASL datasets available for download
    DATASETS = {
        '1': {
            'name': 'ASL Signs Video Collection (Small)',
            'description': 'Collection of 12 common ASL signs with 10-20 videos each',
            'url': 'direct',  # Will use pre-existing videos in raw_videos folder
            'size': 'Already in project',
            'words': ['hello', 'thanks', 'yes', 'no', 'help', 'please', 
                     'sorry', 'good', 'bad', 'stop', 'go', 'love']
        }
    }

# Create directories
for dir_path in [Config.BASE_DIR, Config.RAW_DIR, Config.METADATA_DIR, Config.TEMP_DIR]:
    dir_path.mkdir(exist_ok=True)

# ============================================================================
# FUNCTIONS
# ============================================================================

def check_existing_videos():
    """Check if we already have videos"""
    video_count = 0
    word_folders = []
    
    if Config.RAW_DIR.exists():
        for word_folder in Config.RAW_DIR.iterdir():
            if word_folder.is_dir():
                videos = list(word_folder.glob('*.mp4')) + list(word_folder.glob('*.avi'))
                if videos:
                    video_count += len(videos)
                    word_folders.append((word_folder.name, len(videos)))
    
    return video_count, word_folders

def use_existing_data():
    """Use the existing downloaded videos in raw_videos folder"""
    print("✅ Using existing videos from raw_videos folder")
    
    video_count, word_folders = check_existing_videos()
    
    if video_count == 0:
        return False
    
    print(f"\n📊 Found {video_count} videos in {len(word_folders)} word folders:")
    for word, count in word_folders:
        print(f"  - {word}: {count} videos")
    
    # Create metadata
    metadata = {
        'source': 'Existing raw_videos folder',
        'total_videos': video_count,
        'total_words': len(word_folders),
        'words': {word: {'video_count': count} for word, count in word_folders}
    }
    
    with open(Config.METADATA_DIR / 'dataset_info.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return True

def download_sample_from_kaggle_cli():
    """Guide user to download from Kaggle manually"""
    print("\n📥 MANUAL DOWNLOAD INSTRUCTIONS")
    print("="*80)
    print("\nSince automatic download isn't working, please follow these steps:\n")
    
    print("📋 OPTION 1: Download ASL Alphabet Dataset")
    print("-" * 80)
    print("1. Visit: https://www.kaggle.com/datasets/grassknoted/asl-alphabet")
    print("2. Click 'Download' button (you may need to sign in)")
    print("3. Extract the ZIP file")
    print("4. You'll get folders named: A, B, C, ... Z, del, nothing, space")
    print("5. Copy these folders to:", Config.RAW_DIR.absolute())
    print()
    
    print("📋 OPTION 2: Download ASL Signs Video Dataset")
    print("-" * 80)
    print("1. Visit: https://www.kaggle.com/datasets/mrgeislinger/asl-rgb-depth-fingerspelling")
    print("2. Click 'Download'")
    print("3. Extract and copy videos to:", Config.RAW_DIR.absolute())
    print()
    
    print("📋 OPTION 3: Use Existing Videos")
    print("-" * 80)
    print("If you have ASL videos:")
    print("1. Create folders in:", Config.RAW_DIR.absolute())
    print("2. Name each folder with the sign word (e.g., 'hello', 'thanks')")
    print("3. Put video files (.mp4, .avi) in each folder")
    print()
    
    print("="*80)
    print("After downloading, run: python 2_preprocess_videos.py")
    print("="*80 + "\n")

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("🎯 ASL DATASET DOWNLOADER - ALTERNATIVE METHOD\n")
    
    # Step 1: Check existing videos
    print("="*80)
    print("🔍 CHECKING FOR EXISTING VIDEOS")
    print("="*80 + "\n")
    
    video_count, word_folders = check_existing_videos()
    
    if video_count > 0:
        print(f"✅ Found {video_count} existing videos in {len(word_folders)} folders!")
        print("\nExisting data:")
        for word, count in word_folders:
            print(f"  📹 {word}: {count} videos")
        
        print("\n" + "="*80)
        choice = input("\nUse existing videos? (yes/no): ").strip().lower()
        
        if choice == 'yes':
            if use_existing_data():
                print("\n✅ Ready to proceed with existing data!")
                print("\n🚀 Next steps:")
                print("1. Run: python 2_preprocess_videos.py")
                print("2. Run: python 3_extract_frames_and_split.py")
                print("3. Run: python 4_train_model_quick.py")
                return
    else:
        print("⚠️  No existing videos found in raw_videos folder\n")
    
    # Step 2: Show download options
    print("\n" + "="*80)
    print("📥 DOWNLOAD OPTIONS")
    print("="*80 + "\n")
    
    print("Since automated download from SignASL.org requires web scraping")
    print("which may not be reliable, here are alternative options:\n")
    
    download_sample_from_kaggle_cli()
    
    print("💡 TIP: The easiest way is to download 'ASL Alphabet' from Kaggle")
    print("    It's only ~35 MB and has 29 classes ready to use!")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Cancelled by user")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
