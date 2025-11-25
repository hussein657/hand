"""
1_download_wlasl_dataset.py
============================
Download and organize the WLASL (Word-Level American Sign Language) dataset.
This script handles downloading from Kaggle or directly from YouTube.

Dataset: WLASL - 2,000+ words, 21,000+ videos
Source: https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed
GitHub: https://github.com/dxli94/WLASL
"""

import os
import json
import requests
import subprocess
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import sys

# ========================
# CONFIGURATION
# ========================
DATASET_DIR = "./asl_dataset"
RAW_VIDEO_DIR = f"{DATASET_DIR}/raw_videos"
METADATA_DIR = f"{DATASET_DIR}/metadata"
PROCESSED_DIR = f"{DATASET_DIR}/processed"

# WLASL configuration
WLASL_JSON_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
KAGGLE_DATASET = "risangbaskoro/wlasl-processed"

# Target words (you can expand this list)
TARGET_WORDS = [
    'hello', 'thanks', 'help', 'stop', 'yes', 'no', 'please', 'sorry',
    'water', 'food', 'love', 'family', 'friend', 'work', 'school', 'home',
    'good', 'bad', 'happy', 'sad', 'eat', 'drink', 'go', 'come', 'want',
    'need', 'like', 'know', 'understand', 'learn', 'teach', 'read', 'write',
    'see', 'hear', 'speak', 'think', 'feel', 'thank', 'welcome', 'goodbye',
    'morning', 'afternoon', 'night', 'today', 'tomorrow', 'yesterday', 'now',
    'later', 'before', 'after', 'when', 'where', 'why', 'how', 'what', 'who',
    'this', 'that', 'here', 'there', 'big', 'small', 'hot', 'cold', 'open', 'close'
]

# ========================
# 1. SETUP DIRECTORIES
# ========================
def setup_directories():
    """Create necessary directory structure."""
    print("\n" + "="*80)
    print("📁 SETTING UP DIRECTORY STRUCTURE")
    print("="*80)
    
    directories = [
        DATASET_DIR,
        RAW_VIDEO_DIR,
        METADATA_DIR,
        PROCESSED_DIR,
        f"{DATASET_DIR}/train",
        f"{DATASET_DIR}/val",
        f"{DATASET_DIR}/test",
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}")
    
    print("\n✅ Directory structure ready!")

# ========================
# 2. DOWNLOAD WLASL METADATA
# ========================
def download_wlasl_metadata():
    """Download WLASL JSON metadata file."""
    print("\n" + "="*80)
    print("📥 DOWNLOADING WLASL METADATA")
    print("="*80)
    
    metadata_file = f"{METADATA_DIR}/WLASL_v0.3.json"
    
    if os.path.exists(metadata_file):
        print(f"✅ Metadata already exists: {metadata_file}")
        return metadata_file
    
    try:
        print(f"🔄 Downloading from: {WLASL_JSON_URL}")
        response = requests.get(WLASL_JSON_URL, timeout=30)
        response.raise_for_status()
        
        with open(metadata_file, 'w') as f:
            json.dump(response.json(), f, indent=2)
        
        print(f"✅ Metadata downloaded: {metadata_file}")
        return metadata_file
    
    except Exception as e:
        print(f"❌ Error downloading metadata: {e}")
        return None

# ========================
# 3. PARSE WLASL METADATA
# ========================
def parse_wlasl_metadata(metadata_file):
    """
    Parse WLASL metadata and extract video information.
    
    Returns:
        DataFrame with columns: word, gloss, video_id, bbox, fps, frame_start, frame_end, url
    """
    print("\n" + "="*80)
    print("📊 PARSING WLASL METADATA")
    print("="*80)
    
    try:
        with open(metadata_file, 'r') as f:
            data = json.load(f)
        
        print(f"✅ Loaded metadata with {len(data)} entries")
        
        # Parse data
        records = []
        for entry in data:
            gloss = entry['gloss'].lower()
            
            # Filter by target words if specified
            if TARGET_WORDS and gloss not in TARGET_WORDS:
                continue
            
            # Extract video instances
            for instance in entry.get('instances', []):
                video_id = instance.get('video_id')
                if not video_id:
                    continue
                
                record = {
                    'word': gloss,
                    'video_id': video_id,
                    'bbox': instance.get('bbox', None),
                    'fps': instance.get('fps', 30),
                    'frame_start': instance.get('frame_start', 0),
                    'frame_end': instance.get('frame_end', -1),
                    'url': f"https://www.youtube.com/watch?v={video_id}",
                    'split': instance.get('split', 'train')  # Some versions include split
                }
                records.append(record)
        
        df = pd.DataFrame(records)
        
        print(f"\n✅ Parsed {len(df)} video instances")
        print(f"📊 Unique words: {df['word'].nunique()}")
        print(f"📊 Videos per word (mean): {df.groupby('word').size().mean():.1f}")
        
        # Show word distribution
        print("\n📈 Top 20 words by video count:")
        print(df['word'].value_counts().head(20).to_string())
        
        # Save parsed metadata
        csv_file = f"{METADATA_DIR}/wlasl_parsed.csv"
        df.to_csv(csv_file, index=False)
        print(f"\n💾 Saved parsed metadata: {csv_file}")
        
        return df
    
    except Exception as e:
        print(f"❌ Error parsing metadata: {e}")
        return None

# ========================
# 4. DOWNLOAD FROM KAGGLE (ALTERNATIVE)
# ========================
def download_from_kaggle():
    """
    Download pre-processed WLASL dataset from Kaggle.
    This is faster than downloading from YouTube.
    """
    print("\n" + "="*80)
    print("📥 DOWNLOADING FROM KAGGLE (RECOMMENDED)")
    print("="*80)
    
    # Check Kaggle credentials
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("❌ Kaggle credentials not found!")
        print(f"📝 Please set up Kaggle API:")
        print("   1. Go to https://www.kaggle.com/account")
        print("   2. Create API token")
        print(f"   3. Place kaggle.json in {kaggle_dir}")
        return False
    
    try:
        print(f"🔄 Downloading dataset: {KAGGLE_DATASET}")
        print("⚠️  This may take 10-30 minutes depending on your connection...")
        
        import kaggle
        
        kaggle.api.dataset_download_files(
            KAGGLE_DATASET,
            path=RAW_VIDEO_DIR,
            unzip=True,
            quiet=False
        )
        
        print("✅ Dataset downloaded from Kaggle!")
        return True
    
    except Exception as e:
        print(f"❌ Error downloading from Kaggle: {e}")
        return False

# ========================
# 5. DOWNLOAD FROM YOUTUBE (ADVANCED)
# ========================
def download_video_from_youtube(video_id, output_path, max_retries=3):
    """
    Download a single video from YouTube using yt-dlp or pytube.
    """
    try:
        from pytube import YouTube
        
        url = f"https://www.youtube.com/watch?v={video_id}"
        output_file = f"{output_path}/{video_id}.mp4"
        
        if os.path.exists(output_file):
            return True
        
        yt = YouTube(url)
        stream = yt.streams.filter(progressive=True, file_extension='mp4').first()
        
        if stream:
            stream.download(output_path=output_path, filename=f"{video_id}.mp4")
            return True
        return False
    
    except Exception as e:
        # Fallback to yt-dlp
        try:
            cmd = [
                'yt-dlp',
                '-f', 'best[ext=mp4]',
                '-o', f'{output_path}/{video_id}.mp4',
                f'https://www.youtube.com/watch?v={video_id}'
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            return result.returncode == 0
        except:
            return False

def download_videos_from_youtube(df, max_videos=100):
    """
    Download videos from YouTube (use sparingly - prefer Kaggle dataset).
    """
    print("\n" + "="*80)
    print("📥 DOWNLOADING VIDEOS FROM YOUTUBE")
    print("="*80)
    print("⚠️  WARNING: This is slow and may fail due to YouTube restrictions.")
    print("⚠️  Recommended: Use Kaggle dataset instead (download_from_kaggle)")
    print("="*80)
    
    proceed = input("\nDo you want to proceed with YouTube download? (yes/no): ").lower()
    if proceed != 'yes':
        print("❌ YouTube download cancelled")
        return
    
    # Check if yt-dlp or pytube is available
    try:
        import pytube
        print("✅ Using pytube for downloads")
    except ImportError:
        print("❌ pytube not installed. Install: pip install pytube")
        return
    
    # Limit number of videos
    df_sample = df.head(max_videos)
    
    print(f"\n🔄 Downloading {len(df_sample)} videos...")
    
    success_count = 0
    failed_videos = []
    
    for idx, row in tqdm(df_sample.iterrows(), total=len(df_sample)):
        word = row['word']
        video_id = row['video_id']
        
        # Create word directory
        word_dir = f"{RAW_VIDEO_DIR}/{word}"
        Path(word_dir).mkdir(parents=True, exist_ok=True)
        
        # Download video
        if download_video_from_youtube(video_id, word_dir):
            success_count += 1
        else:
            failed_videos.append(video_id)
    
    print(f"\n✅ Downloaded: {success_count}/{len(df_sample)} videos")
    print(f"❌ Failed: {len(failed_videos)} videos")
    
    if failed_videos:
        failed_file = f"{METADATA_DIR}/failed_downloads.txt"
        with open(failed_file, 'w') as f:
            f.write('\n'.join(failed_videos))
        print(f"📝 Failed video IDs saved: {failed_file}")

# ========================
# 6. ORGANIZE DATASET
# ========================
def organize_dataset():
    """
    Organize downloaded videos into word-based folders.
    """
    print("\n" + "="*80)
    print("📂 ORGANIZING DATASET")
    print("="*80)
    
    # Check if videos exist
    video_files = list(Path(RAW_VIDEO_DIR).rglob("*.mp4"))
    
    if not video_files:
        print("❌ No video files found in raw_videos directory")
        return
    
    print(f"✅ Found {len(video_files)} video files")
    
    # Create index file
    index_data = []
    
    for video_path in tqdm(video_files, desc="Indexing videos"):
        # Extract word from path
        parts = video_path.parts
        
        # Try to find word in path
        word = None
        for part in parts:
            if part in TARGET_WORDS or any(w in part.lower() for w in TARGET_WORDS):
                word = part.lower()
                break
        
        if not word:
            word = "unknown"
        
        index_data.append({
            'video_path': str(video_path),
            'word': word,
            'filename': video_path.name
        })
    
    # Save index
    index_df = pd.DataFrame(index_data)
    index_file = f"{METADATA_DIR}/video_index.csv"
    index_df.to_csv(index_file, index=False)
    
    print(f"\n✅ Index created: {index_file}")
    print(f"📊 Videos per word:")
    print(index_df['word'].value_counts().head(20).to_string())

# ========================
# MAIN EXECUTION
# ========================
def main():
    """Main execution pipeline."""
    print("\n" + "="*80)
    print("🤖 WLASL DATASET DOWNLOADER")
    print("="*80)
    print("📋 This script will help you download the WLASL dataset")
    print("="*80)
    
    # Setup directories
    setup_directories()
    
    # Download metadata
    metadata_file = download_wlasl_metadata()
    if not metadata_file:
        print("❌ Failed to download metadata")
        return
    
    # Parse metadata
    df = parse_wlasl_metadata(metadata_file)
    if df is None or df.empty:
        print("❌ Failed to parse metadata")
        return
    
    # Choose download method
    print("\n" + "="*80)
    print("📥 DOWNLOAD OPTIONS")
    print("="*80)
    print("1. Download from Kaggle (RECOMMENDED - Fast, pre-processed)")
    print("2. Download from YouTube (Slow, may fail)")
    print("3. Skip download (use existing videos)")
    print("="*80)
    
    choice = input("\nEnter your choice (1/2/3): ").strip()
    
    if choice == '1':
        success = download_from_kaggle()
        if success:
            organize_dataset()
    elif choice == '2':
        download_videos_from_youtube(df, max_videos=100)
    elif choice == '3':
        print("⏭️  Skipping download")
        organize_dataset()
    else:
        print("❌ Invalid choice")
        return
    
    print("\n" + "="*80)
    print("✅ DATASET DOWNLOAD COMPLETE!")
    print("="*80)
    print(f"📁 Dataset location: {DATASET_DIR}")
    print(f"📁 Metadata: {METADATA_DIR}")
    print(f"📁 Raw videos: {RAW_VIDEO_DIR}")
    print("\n🚀 Next step: Run 2_preprocess_videos.py")

if __name__ == "__main__":
    main()
