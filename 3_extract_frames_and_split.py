"""
3_extract_frames_and_split.py
==============================
Extract frames from videos, create dataset index, and split into train/val/test.
"""

import cv2
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import shutil

# ========================
# CONFIGURATION
# ========================
DATASET_DIR = "./asl_dataset"
PROCESSED_VIDEO_DIR = f"{DATASET_DIR}/processed_videos"
FRAMES_DIR = f"{DATASET_DIR}/frames"
METADATA_DIR = f"{DATASET_DIR}/metadata"

# Frame extraction parameters
NUM_FRAMES = 16  # Extract 16 frames per video (uniform sampling)
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.2
TEST_SPLIT = 0.1

# ========================
# 1. EXTRACT FRAMES
# ========================
def extract_frames_from_video(video_path, output_dir, num_frames=NUM_FRAMES):
    """
    Extract uniformly sampled frames from video.
    
    Args:
        video_path: Path to video file
        output_dir: Directory to save frames
        num_frames: Number of frames to extract
    
    Returns:
        list: Paths to extracted frame images
    """
    try:
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            return []
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames < num_frames:
            num_frames = total_frames
        
        # Calculate frame indices to extract (uniform sampling)
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        extracted_frames = []
        
        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                frame_path = f"{output_dir}/frame_{i:04d}.jpg"
                cv2.imwrite(frame_path, frame)
                extracted_frames.append(frame_path)
        
        cap.release()
        return extracted_frames
    
    except Exception as e:
        print(f"⚠️  Error extracting frames from {video_path}: {e}")
        return []

# ========================
# 2. PROCESS ALL VIDEOS
# ========================
def extract_all_frames():
    """
    Extract frames from all processed videos.
    """
    print("\n" + "="*80)
    print("🎬 EXTRACTING FRAMES FROM VIDEOS")
    print("="*80)
    
    # Find all processed videos
    video_files = list(Path(PROCESSED_VIDEO_DIR).rglob("*.mp4"))
    
    if not video_files:
        print(f"❌ No videos found in {PROCESSED_VIDEO_DIR}")
        return None
    
    print(f"✅ Found {len(video_files)} videos")
    
    # Extract frames
    dataset_records = []
    
    for video_path in tqdm(video_files, desc="Extracting frames"):
        # Determine word label from path
        parts = video_path.parts
        word = parts[-2] if len(parts) > 1 else "unknown"
        
        # Create output directory for frames
        video_id = video_path.stem
        frames_output_dir = f"{FRAMES_DIR}/{word}/{video_id}"
        
        # Extract frames
        frame_paths = extract_frames_from_video(video_path, frames_output_dir, NUM_FRAMES)
        
        if frame_paths:
            dataset_records.append({
                'video_path': str(video_path),
                'frames_dir': frames_output_dir,
                'word': word,
                'num_frames': len(frame_paths),
                'video_id': video_id
            })
    
    # Create DataFrame
    df = pd.DataFrame(dataset_records)
    
    print(f"\n✅ Extracted frames from {len(df)} videos")
    print(f"📊 Words: {df['word'].nunique()}")
    print(f"📊 Average frames per video: {df['num_frames'].mean():.1f}")
    
    return df

# ========================
# 3. SPLIT DATASET
# ========================
def split_dataset(df):
    """
    Split dataset into train/val/test sets (70/20/10).
    """
    print("\n" + "="*80)
    print("✂️  SPLITTING DATASET")
    print("="*80)
    
    # Ensure balanced split across all words
    train_data = []
    val_data = []
    test_data = []
    
    for word in df['word'].unique():
        word_df = df[df['word'] == word]
        
        # Skip if too few samples
        if len(word_df) < 3:
            print(f"⚠️  Skipping '{word}' - too few samples ({len(word_df)})")
            continue
        
        # First split: train vs (val+test)
        train_word, temp_word = train_test_split(
            word_df,
            test_size=(VAL_SPLIT + TEST_SPLIT),
            random_state=42
        )
        
        # Second split: val vs test
        val_ratio = VAL_SPLIT / (VAL_SPLIT + TEST_SPLIT)
        val_word, test_word = train_test_split(
            temp_word,
            test_size=(1 - val_ratio),
            random_state=42
        )
        
        train_data.append(train_word)
        val_data.append(val_word)
        test_data.append(test_word)
    
    # Combine all words
    train_df = pd.concat(train_data, ignore_index=True)
    val_df = pd.concat(val_data, ignore_index=True)
    test_df = pd.concat(test_data, ignore_index=True)
    
    # Add split column
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
    # Combine into single DataFrame
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    print(f"\n✅ Dataset split complete:")
    print(f"   Train: {len(train_df)} samples ({len(train_df)/len(full_df)*100:.1f}%)")
    print(f"   Val:   {len(val_df)} samples ({len(val_df)/len(full_df)*100:.1f}%)")
    print(f"   Test:  {len(test_df)} samples ({len(test_df)/len(full_df)*100:.1f}%)")
    
    print(f"\n📊 Samples per word (train/val/test):")
    split_counts = full_df.groupby(['word', 'split']).size().unstack(fill_value=0)
    print(split_counts.to_string())
    
    return full_df

# ========================
# 4. CREATE DATASET INDEX
# ========================
def create_dataset_index(df):
    """
    Create comprehensive dataset index files.
    """
    print("\n" + "="*80)
    print("📝 CREATING DATASET INDEX")
    print("="*80)
    
    # Save full index as CSV
    csv_path = f"{METADATA_DIR}/dataset_index.csv"
    df.to_csv(csv_path, index=False)
    print(f"✅ CSV index: {csv_path}")
    
    # Save split-specific CSVs
    for split in ['train', 'val', 'test']:
        split_df = df[df['split'] == split]
        split_path = f"{METADATA_DIR}/{split}_index.csv"
        split_df.to_csv(split_path, index=False)
        print(f"✅ {split.capitalize()} index: {split_path}")
    
    # Create JSON index with additional metadata
    json_index = {
        'num_samples': len(df),
        'num_words': df['word'].nunique(),
        'words': sorted(df['word'].unique().tolist()),
        'split_distribution': {
            'train': len(df[df['split'] == 'train']),
            'val': len(df[df['split'] == 'val']),
            'test': len(df[df['split'] == 'test'])
        },
        'samples_per_word': df['word'].value_counts().to_dict()
    }
    
    json_path = f"{METADATA_DIR}/dataset_info.json"
    with open(json_path, 'w') as f:
        json.dump(json_index, f, indent=2)
    print(f"✅ JSON info: {json_path}")
    
    # Create class-to-index mapping
    word_to_idx = {word: idx for idx, word in enumerate(sorted(df['word'].unique()))}
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    class_mapping = {
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word,
        'num_classes': len(word_to_idx)
    }
    
    mapping_path = f"{METADATA_DIR}/class_mapping.json"
    with open(mapping_path, 'w') as f:
        json.dump(class_mapping, f, indent=2)
    print(f"✅ Class mapping: {mapping_path}")

# ========================
# MAIN EXECUTION
# ========================
def main():
    """Main execution pipeline."""
    print("\n" + "="*80)
    print("🎬 FRAME EXTRACTION & DATASET SPLITTING")
    print("="*80)
    
    # Check if processed videos exist
    if not os.path.exists(PROCESSED_VIDEO_DIR):
        print(f"❌ Processed video directory not found: {PROCESSED_VIDEO_DIR}")
        print("Please run 2_preprocess_videos.py first")
        return
    
    # Create frames directory
    Path(FRAMES_DIR).mkdir(parents=True, exist_ok=True)
    
    # Extract frames
    df = extract_all_frames()
    
    if df is None or df.empty:
        print("❌ No frames extracted")
        return
    
    # Split dataset
    df_split = split_dataset(df)
    
    # Create index files
    create_dataset_index(df_split)
    
    print("\n" + "="*80)
    print("✅ FRAME EXTRACTION & SPLITTING COMPLETE!")
    print("="*80)
    print(f"📁 Frames directory: {FRAMES_DIR}")
    print(f"📁 Dataset indices: {METADATA_DIR}")
    print("\n🚀 Next step: Run 4_create_pytorch_dataset.py")

if __name__ == "__main__":
    main()
