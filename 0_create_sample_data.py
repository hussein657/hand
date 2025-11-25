"""
0_create_sample_data.py
========================
Create synthetic sample data for testing the ASL recognition pipeline.
This generates fake videos/frames so you can test the system without downloading real data.
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json

# ========================
# CONFIGURATION
# ========================
DATASET_DIR = "./asl_dataset"
RAW_VIDEO_DIR = f"{DATASET_DIR}/raw_videos"
PROCESSED_VIDEO_DIR = f"{DATASET_DIR}/processed_videos"
METADATA_DIR = f"{DATASET_DIR}/metadata"

# Sample ASL words
SAMPLE_WORDS = [
    'hello', 'thanks', 'help', 'stop', 'yes', 
    'no', 'please', 'sorry', 'good', 'bad'
]

# Video parameters
NUM_VIDEOS_PER_WORD = 20
VIDEO_SIZE = (224, 224)
VIDEO_FPS = 30
VIDEO_DURATION_SECONDS = 2  # 2 seconds per video
NUM_FRAMES = int(VIDEO_FPS * VIDEO_DURATION_SECONDS)

# ========================
# CREATE SAMPLE VIDEOS
# ========================
def create_sample_video(output_path, word, video_idx):
    """
    Create a synthetic video with random frames and text overlay.
    """
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, VIDEO_FPS, VIDEO_SIZE)
    
    # Generate frames
    for frame_idx in range(NUM_FRAMES):
        # Create random background (simulating hand gesture)
        frame = np.random.randint(50, 200, (*VIDEO_SIZE, 3), dtype=np.uint8)
        
        # Add word label (for visualization)
        text = f"{word} #{video_idx+1}"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 255), 2)
        
        # Add frame number
        cv2.putText(frame, f"Frame {frame_idx}/{NUM_FRAMES}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Write frame
        out.write(frame)
    
    out.release()
    return True

# ========================
# MAIN FUNCTION
# ========================
def main():
    """Create sample dataset for testing."""
    print("\n" + "="*80)
    print("🎬 CREATING SAMPLE ASL DATASET")
    print("="*80)
    print(f"📊 Words: {len(SAMPLE_WORDS)}")
    print(f"📊 Videos per word: {NUM_VIDEOS_PER_WORD}")
    print(f"📊 Total videos: {len(SAMPLE_WORDS) * NUM_VIDEOS_PER_WORD}")
    print(f"📊 Video size: {VIDEO_SIZE}")
    print(f"📊 FPS: {VIDEO_FPS}")
    print(f"📊 Duration: {VIDEO_DURATION_SECONDS}s")
    print("="*80)
    
    # Create directories
    Path(RAW_VIDEO_DIR).mkdir(parents=True, exist_ok=True)
    Path(PROCESSED_VIDEO_DIR).mkdir(parents=True, exist_ok=True)
    Path(METADATA_DIR).mkdir(parents=True, exist_ok=True)
    
    print("\n🔄 Creating sample videos...")
    
    total_videos = 0
    metadata = {}
    
    for word in SAMPLE_WORDS:
        # Create word directory
        word_dir = Path(PROCESSED_VIDEO_DIR) / word
        word_dir.mkdir(parents=True, exist_ok=True)
        
        word_videos = []
        
        print(f"\n📹 Creating videos for '{word}'...")
        for video_idx in tqdm(range(NUM_VIDEOS_PER_WORD), desc=f"  {word}"):
            # Create video filename
            video_filename = f"{word}_{video_idx:04d}.mp4"
            video_path = word_dir / video_filename
            
            # Create video
            success = create_sample_video(video_path, word, video_idx)
            
            if success:
                word_videos.append(str(video_path))
                total_videos += 1
        
        metadata[word] = {
            'num_videos': len(word_videos),
            'video_paths': word_videos
        }
    
    # Save metadata
    metadata_file = Path(METADATA_DIR) / "sample_dataset_info.json"
    with open(metadata_file, 'w') as f:
        json.dump({
            'words': SAMPLE_WORDS,
            'num_words': len(SAMPLE_WORDS),
            'videos_per_word': NUM_VIDEOS_PER_WORD,
            'total_videos': total_videos,
            'video_size': VIDEO_SIZE,
            'fps': VIDEO_FPS,
            'duration_seconds': VIDEO_DURATION_SECONDS,
            'metadata': metadata
        }, f, indent=2)
    
    print("\n" + "="*80)
    print("✅ SAMPLE DATASET CREATED!")
    print("="*80)
    print(f"📁 Location: {PROCESSED_VIDEO_DIR}")
    print(f"📊 Total videos: {total_videos}")
    print(f"📄 Metadata: {metadata_file}")
    print("\n🚀 Next step: Run 3_extract_frames_and_split.py")
    print("   (You can skip 1_download and 2_preprocess since we created processed videos)")

if __name__ == "__main__":
    main()
