"""
download_from_signasl.py - Download Real ASL Videos from SignASL.org

This script scrapes and downloads authentic ASL sign language videos from
the SignASL.org website. It extracts video URLs from the website and downloads
them in an organized structure.

Website: https://www.signasl.org/
Source: Community-contributed ASL sign videos

Author: AI Assistant
Date: 2025-11-24
"""

import requests
from bs4 import BeautifulSoup
import re
import json
from pathlib import Path
from urllib.parse import urljoin, quote
import time
from tqdm import tqdm
import sys

print("\n" + "="*80)
print("📥 DOWNLOADING REAL ASL VIDEOS FROM SignASL.org")
print("="*80 + "\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    BASE_URL = "https://www.signasl.org"
    BASE_DIR = Path('./asl_dataset')
    RAW_DIR = BASE_DIR / 'raw_videos'
    METADATA_DIR = BASE_DIR / 'metadata'
    
    # Common ASL words to download
    TARGET_WORDS = [
        # Greetings & Basic
        'hello', 'goodbye', 'thank-you', 'thanks', 'please', 'sorry',
        'yes', 'no', 'maybe', 'welcome',
        
        # Common verbs
        'help', 'want', 'need', 'go', 'come', 'eat', 'drink',
        'sleep', 'work', 'play', 'stop', 'start',
        
        # Emotions
        'happy', 'sad', 'angry', 'scared', 'love', 'hate',
        'good', 'bad', 'beautiful', 'ugly',
        
        # Family
        'mother', 'father', 'sister', 'brother', 'family',
        'friend', 'baby', 'child',
        
        # Time
        'today', 'tomorrow', 'yesterday', 'now', 'later',
        'morning', 'afternoon', 'evening', 'night',
        
        # Questions
        'what', 'where', 'when', 'who', 'why', 'how',
        
        # Numbers (small set)
        'one', 'two', 'three', 'four', 'five',
        'six', 'seven', 'eight', 'nine', 'ten'
    ]
    
    # Request headers
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Referer': 'https://www.signasl.org/',
        'Connection': 'keep-alive',
    }
    
    # Download settings
    DELAY_BETWEEN_REQUESTS = 2  # seconds (be respectful to the server)
    MAX_RETRIES = 3
    TIMEOUT = 30

# Create directories
Config.BASE_DIR.mkdir(exist_ok=True)
Config.RAW_DIR.mkdir(exist_ok=True)
Config.METADATA_DIR.mkdir(exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_sign_page(word):
    """Get the HTML content of a sign page"""
    url = f"{Config.BASE_URL}/sign/{word}"
    
    try:
        response = requests.get(
            url,
            headers=Config.HEADERS,
            timeout=Config.TIMEOUT
        )
        
        if response.status_code == 200:
            return response.text
        else:
            return None
    
    except Exception as e:
        print(f"  ❌ Error fetching {word}: {str(e)}")
        return None

def extract_video_urls(html_content, word):
    """Extract video URLs from the HTML content"""
    soup = BeautifulSoup(html_content, 'html.parser')
    video_urls = []
    
    try:
        # Method 1: Find video tags
        video_tags = soup.find_all('video')
        for video in video_tags:
            # Check for source tags
            sources = video.find_all('source')
            for source in sources:
                src = source.get('src')
                if src:
                    video_urls.append(src)
            
            # Check for direct src attribute
            src = video.get('src')
            if src:
                video_urls.append(src)
        
        # Method 2: Find iframes (for embedded videos - YouTube, Vimeo, etc)
        iframes = soup.find_all('iframe')
        for iframe in iframes:
            src = iframe.get('src')
            if src and ('youtube' in src or 'vimeo' in src or 'embed' in src):
                video_urls.append(src)
        
        # Method 3: Search for CDN video URLs in page content
        patterns = [
            r'https?://[^\s<>"\']+\.mp4[^\s<>"\']*',
            r'https?://[^\s<>"\']+\.webm[^\s<>"\']*',
            r'https?://cdn[^\s<>"\']+\.mp4[^\s<>"\']*',
            r'https?://[^\s<>"\']+/videos?/[^\s<>"\']+',
            r'"(https?://[^"]+\.cloudfront\.net[^"]+)"',
            r'"(https?://[^"]+\.amazonaws\.com[^"]+)"',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, html_content, re.IGNORECASE)
            video_urls.extend(matches)
        
        # Method 4: Look in script tags
        scripts = soup.find_all('script')
        for script in scripts:
            if script.string:
                # Find video URLs
                video_matches = re.findall(
                    r'["\']([^"\']*(?:\.mp4|\.webm|\.ogg|/video/)[^"\']*)["\']', 
                    script.string
                )
                video_urls.extend(video_matches)
        
        # Method 5: Check for data attributes
        for attr in ['data-src', 'data-video', 'data-url', 'data-file']:
            elements = soup.find_all(attrs={attr: True})
            for elem in elements:
                value = elem.get(attr)
                if value and any(ext in value.lower() for ext in ['.mp4', '.webm', 'video']):
                    video_urls.append(value)
        
        # Clean and deduplicate URLs
        clean_urls = []
        seen = set()
        
        for url in video_urls:
            # Clean the URL
            url = url.strip().strip('"\'')
            
            # Make absolute URL
            if url.startswith('//'):
                url = 'https:' + url
            elif url.startswith('/'):
                url = urljoin(Config.BASE_URL, url)
            
            # Validate URL
            if (url.startswith('http') and 
                url not in seen and 
                any(ext in url.lower() for ext in ['.mp4', '.webm', '.ogg', 'video', 'youtube', 'vimeo'])):
                clean_urls.append(url)
                seen.add(url)
        
        return clean_urls
    
    except Exception as e:
        print(f"  ⚠️  Error parsing HTML: {str(e)}")
        return []

def download_video(url, output_path, word):
    """Download a video file"""
    try:
        response = requests.get(
            url,
            headers=Config.HEADERS,
            stream=True,
            timeout=Config.TIMEOUT
        )
        
        if response.status_code == 200:
            total_size = int(response.headers.get('content-length', 0))
            
            with open(output_path, 'wb') as f:
                if total_size > 0:
                    pbar = tqdm(
                        total=total_size,
                        unit='B',
                        unit_scale=True,
                        desc=f"  {word}",
                        leave=False
                    )
                    
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                    
                    pbar.close()
                else:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            
            return True
        else:
            return False
    
    except Exception as e:
        print(f"  ❌ Download error: {str(e)}")
        return False

def download_sign_videos(word):
    """Download all videos for a specific sign word"""
    print(f"\n📹 Processing word: '{word}'")
    
    # Get the sign page
    html_content = get_sign_page(word)
    
    if not html_content:
        print(f"  ⚠️  Could not fetch page for '{word}'")
        return 0
    
    # Extract video URLs
    video_urls = extract_video_urls(html_content, word)
    
    if not video_urls:
        print(f"  ⚠️  No videos found for '{word}'")
        # Save the HTML for debugging
        debug_file = Config.METADATA_DIR / f'debug_{word}.html'
        with open(debug_file, 'w', encoding='utf-8') as f:
            f.write(html_content[:5000])  # Save first 5000 chars
        print(f"  📄 HTML sample saved to: {debug_file}")
        return 0
    
    print(f"  ✅ Found {len(video_urls)} video(s)")
    
    # Create word directory
    word_dir = Config.RAW_DIR / word
    word_dir.mkdir(exist_ok=True)
    
    # Download each video
    downloaded_count = 0
    for idx, video_url in enumerate(video_urls):
        # Determine file extension
        ext = '.mp4'  # default
        if '.webm' in video_url:
            ext = '.webm'
        elif '.ogg' in video_url:
            ext = '.ogg'
        
        # Create filename
        filename = f"{word}_{idx:03d}{ext}"
        output_path = word_dir / filename
        
        # Skip if already exists
        if output_path.exists():
            print(f"  ⏭️  Skipping (exists): {filename}")
            downloaded_count += 1
            continue
        
        # Download
        print(f"  📥 Downloading: {filename}")
        success = download_video(video_url, output_path, word)
        
        if success:
            downloaded_count += 1
            print(f"  ✅ Downloaded: {filename}")
        else:
            print(f"  ❌ Failed: {filename}")
        
        # Respect server (delay between downloads)
        time.sleep(Config.DELAY_BETWEEN_REQUESTS)
    
    return downloaded_count

# ============================================================================
# MAIN DOWNLOAD PROCESS
# ============================================================================

def main():
    print("🎯 ASL VIDEO DOWNLOADER - SignASL.org\n")
    
    print("="*80)
    print("📊 DOWNLOAD CONFIGURATION")
    print("="*80)
    print(f"Source: {Config.BASE_URL}")
    print(f"Target words: {len(Config.TARGET_WORDS)}")
    print(f"Output directory: {Config.RAW_DIR}")
    print(f"Delay between requests: {Config.DELAY_BETWEEN_REQUESTS}s")
    print("="*80 + "\n")
    
    # Ask for confirmation
    print("⚠️  IMPORTANT NOTES:")
    print("1. This will download videos from SignASL.org")
    print("2. Please respect the website's terms of service")
    print("3. Downloads may take 10-30 minutes depending on connection")
    print("4. Be patient - we add delays to respect the server\n")
    
    response = input("Continue? (yes/no): ").strip().lower()
    
    if response != 'yes':
        print("\n👋 Download cancelled.")
        return
    
    print("\n" + "="*80)
    print("🚀 STARTING DOWNLOAD")
    print("="*80 + "\n")
    
    # Statistics
    total_words = len(Config.TARGET_WORDS)
    total_downloaded = 0
    successful_words = 0
    failed_words = []
    
    # Download metadata
    metadata = {
        'source': 'SignASL.org',
        'url': Config.BASE_URL,
        'total_words': total_words,
        'words': {},
        'download_date': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Download each word
    for idx, word in enumerate(Config.TARGET_WORDS, 1):
        print(f"\n[{idx}/{total_words}] Processing: {word}")
        print("-" * 80)
        
        try:
            count = download_sign_videos(word)
            
            if count > 0:
                total_downloaded += count
                successful_words += 1
                metadata['words'][word] = {
                    'videos_downloaded': count,
                    'status': 'success'
                }
            else:
                failed_words.append(word)
                metadata['words'][word] = {
                    'videos_downloaded': 0,
                    'status': 'no_videos'
                }
        
        except KeyboardInterrupt:
            print("\n\n⏹️  Download interrupted by user")
            break
        
        except Exception as e:
            print(f"  ❌ Error processing '{word}': {str(e)}")
            failed_words.append(word)
            metadata['words'][word] = {
                'videos_downloaded': 0,
                'status': 'error',
                'error': str(e)
            }
    
    # Save metadata
    metadata['total_downloaded'] = total_downloaded
    metadata['successful_words'] = successful_words
    metadata['failed_words'] = failed_words
    
    metadata_path = Config.METADATA_DIR / 'signasl_download_log.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Final summary
    print("\n" + "="*80)
    print("✅ DOWNLOAD COMPLETE!")
    print("="*80)
    print(f"📊 Statistics:")
    print(f"  - Total words attempted: {total_words}")
    print(f"  - Successful words: {successful_words}")
    print(f"  - Total videos downloaded: {total_downloaded}")
    print(f"  - Failed words: {len(failed_words)}")
    
    if failed_words:
        print(f"\n⚠️  Words with no videos or errors:")
        for word in failed_words[:10]:  # Show first 10
            print(f"  - {word}")
        if len(failed_words) > 10:
            print(f"  ... and {len(failed_words) - 10} more")
    
    print(f"\n📁 Videos saved to: {Config.RAW_DIR}")
    print(f"📄 Metadata saved to: {metadata_path}")
    
    print("\n🚀 Next steps:")
    print("1. Run: python 2_preprocess_videos.py")
    print("2. Run: python 3_extract_frames_and_split.py")
    print("3. Run: python 4_train_model_quick.py")
    print("4. Launch: run_app.bat")
    
    print("\n" + "="*80 + "\n")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Download cancelled by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
