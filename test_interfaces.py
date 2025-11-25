"""
test_interfaces.py - Quick Test for All Web Interfaces

This script checks if all web interfaces can be imported and basic functionality works.

Run this before launching the web apps to ensure everything is ready.
"""

import sys
from pathlib import Path

print("\n" + "="*80)
print("🧪 TESTING ASL WORD RECOGNITION INTERFACES")
print("="*80 + "\n")

# Track test results
tests_passed = 0
tests_failed = 0

def test_import(module_name, package_name=None):
    """Test if a module can be imported"""
    global tests_passed, tests_failed
    
    try:
        if package_name:
            print(f"Testing {package_name}...", end=" ")
        else:
            print(f"Testing {module_name}...", end=" ")
        
        __import__(module_name)
        print("✅ PASS")
        tests_passed += 1
        return True
    except ImportError as e:
        print(f"❌ FAIL - {str(e)}")
        tests_failed += 1
        return False

def test_file_exists(filepath, description):
    """Test if a file exists"""
    global tests_passed, tests_failed
    
    print(f"Checking {description}...", end=" ")
    
    if Path(filepath).exists():
        print("✅ PASS")
        tests_passed += 1
        return True
    else:
        print("❌ FAIL - File not found")
        tests_failed += 1
        return False

# ============================================================================
# TEST 1: Core Dependencies
# ============================================================================

print("="*80)
print("📦 TEST 1: Core Dependencies")
print("="*80 + "\n")

test_import("torch", "PyTorch")
test_import("torchvision", "TorchVision")
test_import("cv2", "OpenCV")
test_import("numpy", "NumPy")
test_import("pandas", "Pandas")
test_import("PIL", "Pillow")

print()

# ============================================================================
# TEST 2: Web Frameworks
# ============================================================================

print("="*80)
print("🌐 TEST 2: Web Frameworks")
print("="*80 + "\n")

gradio_available = test_import("gradio", "Gradio")
streamlit_available = test_import("streamlit", "Streamlit")
flask_available = test_import("flask", "Flask")
test_import("flask_cors", "Flask-CORS")

print()

# ============================================================================
# TEST 3: Application Files
# ============================================================================

print("="*80)
print("📂 TEST 3: Application Files")
print("="*80 + "\n")

test_file_exists("app_gradio.py", "Gradio App")
test_file_exists("app_streamlit.py", "Streamlit App")
test_file_exists("app_flask.py", "Flask API")
test_file_exists("4_train_model_quick.py", "Quick Training Script")
test_file_exists("0_create_sample_data.py", "Sample Data Generator")

print()

# ============================================================================
# TEST 4: Dataset & Model
# ============================================================================

print("="*80)
print("💾 TEST 4: Dataset & Model Status")
print("="*80 + "\n")

# Check dataset
metadata_dir = Path("./asl_dataset/metadata")
if metadata_dir.exists():
    train_csv = metadata_dir / "train_index.csv"
    val_csv = metadata_dir / "val_index.csv"
    test_csv = metadata_dir / "test_index.csv"
    
    dataset_ready = all([train_csv.exists(), val_csv.exists(), test_csv.exists()])
    
    if dataset_ready:
        print("Dataset Status: ✅ READY")
        tests_passed += 1
        
        # Count samples
        import pandas as pd
        train_df = pd.read_csv(train_csv)
        val_df = pd.read_csv(val_csv)
        test_df = pd.read_csv(test_csv)
        
        print(f"  - Training samples: {len(train_df)}")
        print(f"  - Validation samples: {len(val_df)}")
        print(f"  - Test samples: {len(test_df)}")
    else:
        print("Dataset Status: ⚠️  NOT READY")
        print("  Run: python 0_create_sample_data.py")
        print("  Then: python 3_extract_frames_and_split.py")
        tests_failed += 1
else:
    print("Dataset Status: ❌ MISSING")
    print("  Run: python 0_create_sample_data.py")
    tests_failed += 1

print()

# Check model
model_path = Path("./models/best_model.pth")
if model_path.exists():
    print("Model Status: ✅ TRAINED")
    tests_passed += 1
    
    # Load model info
    import torch
    checkpoint = torch.load(model_path, map_location='cpu')
    print(f"  - Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  - Validation Accuracy: {checkpoint.get('val_acc', 0)*100:.2f}%")
    print(f"  - Classes: {checkpoint['config']['num_classes']}")
else:
    print("Model Status: ⚠️  NOT TRAINED")
    print("  Run: python 4_train_model_quick.py")
    tests_failed += 1

print()

# ============================================================================
# TEST 5: Port Availability
# ============================================================================

print("="*80)
print("🔌 TEST 5: Port Availability")
print("="*80 + "\n")

import socket

def check_port(port, service):
    """Check if a port is available"""
    global tests_passed, tests_failed
    
    print(f"Checking port {port} ({service})...", end=" ")
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(1)
    
    try:
        sock.bind(('127.0.0.1', port))
        sock.close()
        print("✅ AVAILABLE")
        tests_passed += 1
        return True
    except:
        print("⚠️  IN USE (stop any running server)")
        tests_failed += 1
        return False

check_port(7860, "Gradio")
check_port(8501, "Streamlit")
check_port(5000, "Flask")

print()

# ============================================================================
# SUMMARY
# ============================================================================

print("="*80)
print("📊 TEST SUMMARY")
print("="*80 + "\n")

total_tests = tests_passed + tests_failed
print(f"Total Tests: {total_tests}")
print(f"✅ Passed: {tests_passed}")
print(f"❌ Failed: {tests_failed}")
print(f"Success Rate: {tests_passed/total_tests*100:.1f}%")

print()

if tests_failed == 0:
    print("🎉 ALL TESTS PASSED! You're ready to launch the interfaces!")
    print()
    print("🚀 Quick Launch Commands:")
    print("  - Gradio:    run_app.bat")
    print("  - Streamlit: run_streamlit.bat")
    print("  - Flask API: run_api.bat")
else:
    print("⚠️  SOME TESTS FAILED")
    print()
    print("📝 Recommended Actions:")
    
    if not dataset_ready if 'dataset_ready' in locals() else True:
        print("  1. Generate sample data: python 0_create_sample_data.py")
        print("  2. Extract frames: python 3_extract_frames_and_split.py")
    
    if not model_path.exists():
        print("  3. Train model: python 4_train_model_quick.py")
    
    if not gradio_available or not streamlit_available or not flask_available:
        print("  4. Install missing packages: pip install -r requirements.txt")

print()
print("="*80 + "\n")

sys.exit(0 if tests_failed == 0 else 1)
