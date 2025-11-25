"""
بدء تحميل المزيد من فيديوهات ASL من SignASL.org
"""
import sys
import subprocess
from pathlib import Path

print("="*80)
print("   🚀 Starting ASL Video Download from SignASL.org")
print("="*80)
print()

# Run the download script
script_path = Path(__file__).parent / "download_from_signasl.py"

print(f"📂 Running: {script_path}")
print("⏳ This may take a while depending on your internet connection...")
print()

# Execute the download script
result = subprocess.run([sys.executable, str(script_path)], cwd=Path(__file__).parent)

sys.exit(result.returncode)
