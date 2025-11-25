"""
2_preprocess_videos.py
======================
Preprocess raw videos: clean, standardize format, resize, normalize FPS.
This script prepares videos for frame extraction and model training.
"""

import cv2
import os
import json
import subprocess
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Try to import moviepy (optional - only needed for GIF conversion)
try:
    from moviepy.editor import VideoFileClip
    MOVIEPY_AVAILABLE = True
except ImportError:
    MOVIEPY_AVAILABLE = False
    print("⚠️  Warning: moviepy not installed. GIF conversion will be skipped.")
    print("   Install with: pip install moviepy imageio-ffmpeg")

# ========================
# CONFIGURATION
# ========================
DATASET_DIR = "./asl_dataset"
RAW_VIDEO_DIR = f"{DATASET_DIR}/raw_videos"
PROCESSED_VIDEO_DIR = f"{DATASET_DIR}/processed_videos"
METADATA_DIR = f"{DATASET_DIR}/metadata"

# Video processing parameters
TARGET_SIZE = (224, 224)  # Resize to 224x224 for models
TARGET_FPS = 30  # Standardize to 30 FPS
MAX_DURATION = 10  # Maximum video duration in seconds
MIN_DURATION = 0.5  # Minimum video duration in seconds

# ========================
# 1. VIDEO VALIDATION
# ========================
def validate_video(video_path):
    """
    Check if video file is valid and readable.
    
    Returns:
        dict: Video metadata or None if invalid
    """
    try:
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            return None
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        
        cap.release()
        
        # Validation checks
        if duration < MIN_DURATION or duration > MAX_DURATION:
            return None
        
        if frame_count < 5:  # Too few frames
            return None
        
        if width < 50 or height < 50:  # Too small
            return None
        
        return {
            'fps': fps,
            'frame_count': frame_count,
            'width': width,
            'height': height,
            'duration': duration,
            'valid': True
        }
    
    except Exception as e:
        return None

# ========================
# 2. VIDEO PREPROCESSING
# ========================
def preprocess_video(input_path, output_path, target_size=TARGET_SIZE, target_fps=TARGET_FPS):
    """
    Preprocess a single video:
    - Resize to target_size
    - Normalize FPS to target_fps
    - Convert to consistent format (MP4, H.264)
    
    Args:
        input_path: Path to input video
        output_path: Path to save processed video
        target_size: Tuple (width, height)
        target_fps: Target frames per second
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Create output directory
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Use ffmpeg for reliable video processing
        cmd = [
            'ffmpeg',
            '-i', str(input_path),
            '-vf', f'fps={target_fps},scale={target_size[0]}:{target_size[1]}:force_original_aspect_ratio=decrease,pad={target_size[0]}:{target_size[1]}:(ow-iw)/2:(oh-ih)/2',
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '23',
            '-an',  # Remove audio
            '-y',  # Overwrite output file
            str(output_path)
        ]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60
        )
        
        return result.returncode == 0 and os.path.exists(output_path)
    
    except Exception as e:
        print(f"⚠️  Error processing {input_path}: {e}")
        return False

def preprocess_video_opencv(input_path, output_path, target_size=TARGET_SIZE, target_fps=TARGET_FPS):
    """
    Preprocess video using OpenCV (fallback if ffmpeg not available).
    """
    try:
        cap = cv2.VideoCapture(str(input_path))
        
        if not cap.isOpened():
            return False
        
        # Get original properties
        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create output directory
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            str(output_path),
            fourcc,
            target_fps,
            target_size
        )
        
        # Calculate frame skip for FPS conversion
        frame_skip = max(1, int(orig_fps / target_fps))
        
        frame_idx = 0
        frames_written = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames to achieve target FPS
            if frame_idx % frame_skip == 0:
                # Resize frame
                frame_resized = cv2.resize(frame, target_size)
                out.write(frame_resized)
                frames_written += 1
            
            frame_idx += 1
        
        cap.release()
        out.release()
        
        return frames_written > 5  # At least 5 frames
    
    except Exception as e:
        print(f"⚠️  Error processing {input_path}: {e}")
        return False

# ========================
# 3. BATCH PROCESSING
# ========================
def process_dataset(input_dir=RAW_VIDEO_DIR, output_dir=PROCESSED_VIDEO_DIR):
    """
    Process all videos in the dataset.
    """
    print("\n" + "="*80)
    print("🎬 PREPROCESSING VIDEOS")
    print("="*80)
    
    # Find all video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.gif']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(list(Path(input_dir).rglob(f"*{ext}")))
    
    if not video_files:
        print(f"❌ No video files found in {input_dir}")
        return
    
    print(f"✅ Found {len(video_files)} videos")
    
    # Check if ffmpeg is available
    use_ffmpeg = True
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, timeout=5)
        print("✅ Using ffmpeg for processing")
    except:
        use_ffmpeg = False
        print("⚠️  ffmpeg not found. Using OpenCV (slower)")
    
    # Process videos
    results = {
        'processed': [],
        'failed': [],
        'skipped': []
    }
    
    for video_path in tqdm(video_files, desc="Processing videos"):
        # Validate video
        metadata = validate_video(video_path)
        
        if metadata is None:
            results['skipped'].append(str(video_path))
            continue
        
        # Determine output path (preserve directory structure)
        relative_path = video_path.relative_to(input_dir)
        output_path = Path(output_dir) / relative_path.with_suffix('.mp4')
        
        # Skip if already processed
        if output_path.exists():
            results['processed'].append(str(output_path))
            continue
        
        # Process video
        if use_ffmpeg:
            success = preprocess_video(video_path, output_path)
        else:
            success = preprocess_video_opencv(video_path, output_path)
        
        if success:
            results['processed'].append(str(output_path))
        else:
            results['failed'].append(str(video_path))
    
    # Save processing report
    report = {
        'total_input': len(video_files),
        'processed': len(results['processed']),
        'failed': len(results['failed']),
        'skipped': len(results['skipped']),
        'processed_files': results['processed'],
        'failed_files': results['failed'],
        'skipped_files': results['skipped']
    }
    
    report_file = f"{METADATA_DIR}/preprocessing_report.json"
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    print("\n" + "="*80)
    print("📊 PREPROCESSING SUMMARY")
    print("="*80)
    print(f"✅ Processed: {report['processed']} videos")
    print(f"❌ Failed: {report['failed']} videos")
    print(f"⏭️  Skipped: {report['skipped']} videos")
    print(f"📁 Output: {output_dir}")
    print(f"📄 Report: {report_file}")

# ========================
# 4. CONVERT GIF TO MP4
# ========================
def convert_gif_to_mp4(gif_path, mp4_path):
    """
    Convert GIF to MP4 format.
    """
    if not MOVIEPY_AVAILABLE:
        return False
    
    try:
        clip = VideoFileClip(str(gif_path))
        clip.write_videofile(
            str(mp4_path),
            codec='libx264',
            audio=False,
            verbose=False,
            logger=None
        )
        clip.close()
        return True
    except Exception as e:
        print(f"⚠️  Error converting {gif_path}: {e}")
        return False

def convert_all_gifs(input_dir=RAW_VIDEO_DIR):
    """
    Convert all GIF files to MP4.
    """
    print("\n" + "="*80)
    print("🔄 CONVERTING GIFS TO MP4")
    print("="*80)
    
    if not MOVIEPY_AVAILABLE:
        print("⚠️  moviepy not available - skipping GIF conversion")
        return
    
    gif_files = list(Path(input_dir).rglob("*.gif"))
    
    if not gif_files:
        print("✅ No GIF files found")
        return
    
    print(f"📊 Found {len(gif_files)} GIF files")
    
    converted = 0
    for gif_path in tqdm(gif_files, desc="Converting GIFs"):
        mp4_path = gif_path.with_suffix('.mp4')
        
        if mp4_path.exists():
            continue
        
        if convert_gif_to_mp4(gif_path, mp4_path):
            converted += 1
            # Optionally remove original GIF
            # gif_path.unlink()
    
    print(f"✅ Converted {converted} GIFs to MP4")

# ========================
# 5. REMOVE BROKEN VIDEOS
# ========================
def remove_broken_videos(input_dir=RAW_VIDEO_DIR):
    """
    Scan directory and remove broken/corrupted video files.
    """
    print("\n" + "="*80)
    print("🧹 REMOVING BROKEN VIDEOS")
    print("="*80)
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(list(Path(input_dir).rglob(f"*{ext}")))
    
    if not video_files:
        print("❌ No video files found")
        return
    
    broken_files = []
    
    for video_path in tqdm(video_files, desc="Checking videos"):
        if validate_video(video_path) is None:
            broken_files.append(video_path)
    
    if not broken_files:
        print("✅ No broken videos found!")
        return
    
    print(f"\n⚠️  Found {len(broken_files)} broken videos")
    remove = input("Do you want to remove them? (yes/no): ").lower()
    
    if remove == 'yes':
        for video_path in broken_files:
            try:
                video_path.unlink()
                print(f"🗑️  Removed: {video_path}")
            except Exception as e:
                print(f"❌ Could not remove {video_path}: {e}")
        
        print(f"✅ Removed {len(broken_files)} broken videos")
    else:
        # Save list of broken files
        broken_file_list = f"{METADATA_DIR}/broken_videos.txt"
        with open(broken_file_list, 'w') as f:
            f.write('\n'.join([str(p) for p in broken_files]))
        print(f"📝 Broken video list saved: {broken_file_list}")

# ========================
# MAIN EXECUTION
# ========================
def main():
    """Main execution pipeline."""
    print("\n" + "="*80)
    print("🎬 VIDEO PREPROCESSING PIPELINE")
    print("="*80)
    
    # Check if raw videos exist
    if not os.path.exists(RAW_VIDEO_DIR):
        print(f"❌ Raw video directory not found: {RAW_VIDEO_DIR}")
        print("Please run 1_download_wlasl_dataset.py first")
        return
    
    # Create processed directory
    Path(PROCESSED_VIDEO_DIR).mkdir(parents=True, exist_ok=True)
    
    # Step 1: Convert GIFs
    convert_all_gifs(RAW_VIDEO_DIR)
    
    # Step 2: Remove broken videos
    remove_broken_videos(RAW_VIDEO_DIR)
    
    # Step 3: Process all videos
    process_dataset(RAW_VIDEO_DIR, PROCESSED_VIDEO_DIR)
    
    print("\n" + "="*80)
    print("✅ VIDEO PREPROCESSING COMPLETE!")
    print("="*80)
    print(f"📁 Processed videos: {PROCESSED_VIDEO_DIR}")
    print("\n🚀 Next step: Run 3_extract_frames.py")

if __name__ == "__main__":
    main()
