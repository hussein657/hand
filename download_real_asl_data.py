"""
download_real_asl_data.py - Download REAL ASL Dataset from Kaggle

This script downloads authentic ASL (American Sign Language) video datasets
from trusted sources on Kaggle.

Supported Datasets:
1. ASL Alphabet - Letter-based signs (A-Z)
2. WLASL - Word-level signs (2000+ words)
3. MS-ASL - Microsoft ASL Dataset

Author: AI Assistant
Date: 2025-11-24
"""

import os
import sys
from pathlib import Path
import zipfile
import shutil
import json

print("\n" + "="*80)
print("📥 DOWNLOADING REAL ASL DATASET FROM KAGGLE")
print("="*80 + "\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    BASE_DIR = Path('./asl_dataset')
    RAW_DIR = BASE_DIR / 'raw_videos'
    PROCESSED_DIR = BASE_DIR / 'processed_videos'
    METADATA_DIR = BASE_DIR / 'metadata'
    
    # Kaggle datasets (choose one)
    DATASETS = {
        '1': {
            'name': 'ASL Alphabet (Images)',
            'kaggle_id': 'grassknoted/asl-alphabet',
            'type': 'images',
            'size': '~35 MB',
            'classes': 29  # A-Z + del, space, nothing
        },
        '2': {
            'name': 'Sign Language MNIST',
            'kaggle_id': 'datamunge/sign-language-mnist',
            'type': 'images',
            'size': '~60 MB',
            'classes': 24  # A-Z except J, Z
        },
        '3': {
            'name': 'ASL Fingerspelling Recognition',
            'kaggle_id': 'debashishsau/aslamerican-sign-language-fingerspelling',
            'type': 'videos',
            'size': '~500 MB',
            'classes': 26
        }
    }

# Create directories
Config.BASE_DIR.mkdir(exist_ok=True)
Config.RAW_DIR.mkdir(exist_ok=True)
Config.PROCESSED_DIR.mkdir(exist_ok=True)
Config.METADATA_DIR.mkdir(exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def check_kaggle_credentials():
    """Check if Kaggle API credentials exist"""
    kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("❌ Kaggle credentials not found!")
        print("\n📝 Setup Instructions:")
        print("1. Go to: https://www.kaggle.com/account")
        print("2. Scroll to 'API' section")
        print("3. Click 'Create New API Token'")
        print("4. Save kaggle.json to: " + str(kaggle_json.parent))
        print("\nOr run this in PowerShell:")
        print(f"   mkdir {kaggle_json.parent}")
        print(f"   # Then copy kaggle.json there")
        return False
    
    print("✅ Kaggle credentials found!")
    return True

def download_from_kaggle(dataset_id, output_dir):
    """Download dataset from Kaggle"""
    try:
        import kaggle
        
        print(f"\n📦 Downloading {dataset_id}...")
        kaggle.api.dataset_download_files(
            dataset_id,
            path=output_dir,
            unzip=True,
            quiet=False
        )
        print("✅ Download complete!")
        return True
    
    except Exception as e:
        print(f"❌ Download failed: {str(e)}")
        return False

def convert_images_to_videos():
    """Convert image sequences to videos for training"""
    print("\n🔄 Converting images to video format...")
    
    try:
        import cv2
        import numpy as np
        from tqdm import tqdm
        
        # Find all class folders
        image_folders = [f for f in Config.RAW_DIR.iterdir() if f.is_dir()]
        
        if not image_folders:
            print("❌ No image folders found!")
            return False
        
        print(f"📁 Found {len(image_folders)} classes")
        
        for class_folder in tqdm(image_folders, desc="Processing classes"):
            class_name = class_folder.name
            output_class_dir = Config.PROCESSED_DIR / class_name
            output_class_dir.mkdir(exist_ok=True)
            
            # Get all images in this class
            images = sorted(list(class_folder.glob('*.jpg')) + 
                          list(class_folder.glob('*.png')))
            
            if not images:
                continue
            
            # Group images into videos (30 images per video)
            images_per_video = 30
            num_videos = len(images) // images_per_video
            
            for video_idx in range(num_videos):
                start_idx = video_idx * images_per_video
                end_idx = start_idx + images_per_video
                video_images = images[start_idx:end_idx]
                
                # Create video from images
                output_video = output_class_dir / f"{class_name}_{video_idx:04d}.mp4"
                
                # Read first image to get dimensions
                first_img = cv2.imread(str(video_images[0]))
                if first_img is None:
                    continue
                
                height, width = first_img.shape[:2]
                
                # Create video writer
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(
                    str(output_video),
                    fourcc,
                    10.0,  # 10 FPS
                    (width, height)
                )
                
                # Write frames
                for img_path in video_images:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        video_writer.write(img)
                
                video_writer.release()
        
        print("✅ Conversion complete!")
        return True
    
    except Exception as e:
        print(f"❌ Conversion failed: {str(e)}")
        return False

def download_alternative_dataset():
    """Download from alternative source (direct download)"""
    print("\n📥 Attempting alternative download method...")
    print("⚠️  This requires manual download from Kaggle website")
    print("\n📝 Manual Download Instructions:")
    print("1. Visit: https://www.kaggle.com/datasets/grassknoted/asl-alphabet")
    print("2. Click 'Download' button")
    print("3. Extract the ZIP file")
    print(f"4. Copy extracted files to: {Config.RAW_DIR}")
    print("\nPress Enter when ready to continue...")
    input()
    
    # Check if files were added
    files = list(Config.RAW_DIR.rglob('*'))
    if len(files) > 5:
        print(f"✅ Found {len(files)} files in dataset directory")
        return True
    else:
        print("❌ No files found. Please make sure to copy the dataset files.")
        return False

# ============================================================================
# MAIN DOWNLOAD PROCESS
# ============================================================================

def main():
    print("🎯 ASL REAL DATASET DOWNLOADER\n")
    
    # Step 1: Show available datasets
    print("="*80)
    print("📊 AVAILABLE DATASETS")
    print("="*80 + "\n")
    
    for key, dataset in Config.DATASETS.items():
        print(f"{key}. {dataset['name']}")
        print(f"   Dataset ID: {dataset['kaggle_id']}")
        print(f"   Type: {dataset['type']}")
        print(f"   Size: {dataset['size']}")
        print(f"   Classes: {dataset['classes']}")
        print()
    
    # Step 2: Check Kaggle credentials
    print("="*80)
    print("🔐 CHECKING KAGGLE CREDENTIALS")
    print("="*80 + "\n")
    
    has_kaggle = check_kaggle_credentials()
    
    # Step 3: Choose download method
    print("\n" + "="*80)
    print("📥 DOWNLOAD METHOD")
    print("="*80 + "\n")
    
    if has_kaggle:
        print("✅ You can use automatic download via Kaggle API")
        print("\nChoose an option:")
        print("1. Download ASL Alphabet (Recommended - Fastest)")
        print("2. Download Sign Language MNIST")
        print("3. Download ASL Fingerspelling (Videos)")
        print("4. Manual download instructions")
        print("5. Exit")
        
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == '5':
            print("👋 Exiting...")
            return
        
        if choice in ['1', '2', '3']:
            dataset = Config.DATASETS[choice]
            print(f"\n📦 Selected: {dataset['name']}")
            
            # Download
            success = download_from_kaggle(dataset['kaggle_id'], Config.RAW_DIR)
            
            if success:
                # Convert to videos if needed
                if dataset['type'] == 'images':
                    convert_images_to_videos()
                
                # Save metadata
                metadata = {
                    'dataset_name': dataset['name'],
                    'dataset_id': dataset['kaggle_id'],
                    'num_classes': dataset['classes'],
                    'download_date': str(Path().resolve())
                }
                
                with open(Config.METADATA_DIR / 'dataset_info.json', 'w') as f:
                    json.dump(metadata, f, indent=2)
                
                print("\n" + "="*80)
                print("✅ DATASET READY!")
                print("="*80)
                print(f"📁 Location: {Config.PROCESSED_DIR}")
                print(f"📊 Classes: {dataset['classes']}")
                print("\n🚀 Next steps:")
                print("1. Run: python 3_extract_frames_and_split.py")
                print("2. Run: python 4_train_model_quick.py")
                print("3. Launch: run_app.bat")
            else:
                print("\n⚠️  Download failed. Trying manual method...")
                download_alternative_dataset()
        
        elif choice == '4':
            download_alternative_dataset()
    
    else:
        print("⚠️  No Kaggle credentials found.")
        print("Using manual download method...")
        download_alternative_dataset()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Download cancelled by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\n📝 Troubleshooting:")
        print("1. Make sure Kaggle API is installed: pip install kaggle")
        print("2. Check your internet connection")
        print("3. Verify Kaggle credentials are correct")
        sys.exit(1)
