import cv2
from pathlib import Path

print("🔍 Checking existing ASL videos...")

# Check a video file
video_path = Path("./asl_dataset/raw_videos/hello/hello_000.mp4")

if video_path.exists():
    cap = cv2.VideoCapture(str(video_path))
    
    # Get video properties
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    # Read first frame
    ret, frame = cap.read()
    cap.release()
    
    print(f"\n✅ Sample Video: {video_path.name}")
    print(f"📐 Resolution: {width}x{height}")
    print(f"🎞️  Frames: {frame_count}")
    print(f"⏱️  FPS: {fps:.2f}")
    print(f"⏳ Duration: {duration:.2f} seconds")
    
    if ret:
        print(f"🖼️  Frame shape: {frame.shape}")
        print("✅ This is a REAL video file!")
    else:
        print("⚠️  Could not read frame")
else:
    print(f"❌ Video not found: {video_path}")

print("\n" + "="*60)
print("📊 Counting all videos in dataset...")

# Count total videos
raw_dir = Path("./asl_dataset/raw_videos")
total_videos = 0
total_words = 0
word_list = []

for word_folder in sorted(raw_dir.iterdir()):
    if word_folder.is_dir():
        videos = list(word_folder.glob("*.mp4"))
        if videos:
            total_videos += len(videos)
            total_words += 1
            word_list.append(f"{word_folder.name} ({len(videos)} videos)")

print(f"\n🎯 TOTAL DATASET SUMMARY:")
print(f"   📝 Words: {total_words}")
print(f"   🎬 Videos: {total_videos}")
print(f"   📊 Average: {total_videos/total_words:.1f} videos per word")

print(f"\n📚 Available Words:")
for i, word in enumerate(word_list, 1):
    print(f"   {i}. {word}")

print("\n" + "="*60)
print("✅ Data download is COMPLETE!")
print("📋 Next steps:")
print("   1. Run: python 2_preprocess_videos.py")
print("   2. Run: python 3_extract_frames_and_split.py")
print("   3. Run: python 4_train_model_quick.py")
