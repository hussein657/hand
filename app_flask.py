"""
app_flask.py - Flask REST API for ASL Word Recognition

This provides a REST API endpoint for programmatic access to the model.

Endpoints:
- GET  /api/health - Check if API is running
- GET  /api/model/info - Get model information
- POST /api/predict - Predict from video file

Author: AI Assistant
Date: 2025-11-24
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models.video import r3d_18, R3D_18_Weights
from PIL import Image
import cv2
import numpy as np
import json
from pathlib import Path
from werkzeug.utils import secure_filename
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    MODELS_DIR = Path('./models')
    METADATA_DIR = Path('./asl_dataset/metadata')
    MODEL_PATH = MODELS_DIR / 'best_model.pth'
    CLASS_MAPPING_JSON = METADATA_DIR / 'class_mapping.json'
    UPLOAD_FOLDER = Path('./uploads')
    
    NUM_FRAMES = 16
    IMG_SIZE = 112
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

# Create upload folder
Config.UPLOAD_FOLDER.mkdir(exist_ok=True)

# ============================================================================
# MODEL
# ============================================================================

class ASL3DResNet(nn.Module):
    def __init__(self, num_classes=10, pretrained=False):
        super(ASL3DResNet, self).__init__()
        
        if pretrained:
            weights = R3D_18_Weights.KINETICS400_V1
            self.model = r3d_18(weights=weights)
        else:
            self.model = r3d_18(weights=None)
        
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)

# ============================================================================
# FLASK APP
# ============================================================================

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables
model = None
class_mapping = None
class_names = None
transform = None

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

def load_model():
    """Load model on startup"""
    global model, class_mapping, class_names, transform
    
    try:
        with open(Config.CLASS_MAPPING_JSON, 'r') as f:
            class_mapping = json.load(f)
        
        class_names = sorted(class_mapping.keys())
        num_classes = len(class_names)
        
        model = ASL3DResNet(num_classes=num_classes, pretrained=False)
        
        if Config.MODEL_PATH.exists():
            checkpoint = torch.load(Config.MODEL_PATH, map_location=Config.DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(Config.DEVICE)
            model.eval()
            
            transform = transforms.Compose([
                transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.43216, 0.394666, 0.37645],
                                   std=[0.22803, 0.22145, 0.216989])
            ])
            
            return True
        return False
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def extract_frames_from_video(video_path, num_frames=16):
    """Extract frames from video"""
    try:
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            return None
        
        if total_frames >= num_frames:
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        else:
            indices = list(range(total_frames))
            while len(indices) < num_frames:
                indices.append(total_frames - 1)
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            else:
                if frames:
                    frames.append(frames[-1])
        
        cap.release()
        return frames if len(frames) == num_frames else None
    
    except Exception as e:
        print(f"Error extracting frames: {str(e)}")
        return None

def predict_video(video_path):
    """Predict from video file"""
    global model, class_names, transform
    
    if model is None:
        return None
    
    try:
        # Extract frames
        frames = extract_frames_from_video(video_path, Config.NUM_FRAMES)
        
        if frames is None:
            return None
        
        # Preprocess
        processed_frames = []
        for frame in frames:
            img = Image.fromarray(frame.astype('uint8'))
            img_tensor = transform(img)
            processed_frames.append(img_tensor)
        
        frames_tensor = torch.stack(processed_frames).permute(1, 0, 2, 3).unsqueeze(0)
        frames_tensor = frames_tensor.to(Config.DEVICE)
        
        # Predict
        with torch.no_grad():
            outputs = model(frames_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_word = class_names[predicted_idx.item()]
        confidence_score = float(confidence.item())
        
        # Get all probabilities
        all_probs = probabilities[0].cpu().numpy()
        prob_dict = {class_names[i]: float(all_probs[i]) for i in range(len(class_names))}
        prob_dict = dict(sorted(prob_dict.items(), key=lambda x: x[1], reverse=True))
        
        return {
            'predicted_word': predicted_word,
            'confidence': confidence_score,
            'all_probabilities': prob_dict
        }
    
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return None

# ============================================================================
# API ROUTES
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'device': str(Config.DEVICE),
        'version': '1.0.0'
    })

@app.route('/api/model/info', methods=['GET'])
def get_model_info():
    """Get model information"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded'
        }), 500
    
    try:
        checkpoint = torch.load(Config.MODEL_PATH, map_location='cpu')
        
        return jsonify({
            'architecture': '3D ResNet-18',
            'num_classes': len(class_names),
            'classes': class_names,
            'epoch': checkpoint.get('epoch', 'N/A'),
            'val_loss': float(checkpoint.get('val_loss', 0)),
            'val_acc': float(checkpoint.get('val_acc', 0)),
            'config': checkpoint.get('config', {})
        })
    except Exception as e:
        return jsonify({
            'error': str(e)
        }), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict ASL word from uploaded video"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded'
        }), 500
    
    # Check if file is present
    if 'video' not in request.files:
        return jsonify({
            'error': 'No video file provided'
        }), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({
            'error': 'No file selected'
        }), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            'error': f'File type not allowed. Allowed types: {Config.ALLOWED_EXTENSIONS}'
        }), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = Config.UPLOAD_FOLDER / filename
        file.save(str(filepath))
        
        # Predict
        result = predict_video(filepath)
        
        # Clean up
        filepath.unlink(missing_ok=True)
        
        if result is None:
            return jsonify({
                'error': 'Prediction failed'
            }), 500
        
        return jsonify({
            'success': True,
            'prediction': result['predicted_word'],
            'confidence': result['confidence'],
            'all_probabilities': result['all_probabilities']
        })
    
    except Exception as e:
        return jsonify({
            'error': str(e)
        }), 500

@app.route('/', methods=['GET'])
def index():
    """Root endpoint with API documentation"""
    return jsonify({
        'name': 'ASL Word Recognition API',
        'version': '1.0.0',
        'endpoints': {
            'health': {
                'method': 'GET',
                'url': '/api/health',
                'description': 'Check API health status'
            },
            'model_info': {
                'method': 'GET',
                'url': '/api/model/info',
                'description': 'Get model information'
            },
            'predict': {
                'method': 'POST',
                'url': '/api/predict',
                'description': 'Upload video and get prediction',
                'parameters': {
                    'video': 'Video file (multipart/form-data)'
                }
            }
        },
        'example': {
            'curl': 'curl -X POST -F "video=@sign.mp4" http://localhost:5000/api/predict'
        }
    })

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("🚀 ASL WORD RECOGNITION - REST API")
    print("="*80)
    
    # Load model
    print("\n📦 Loading model...")
    if load_model():
        print(f"✅ Model loaded successfully!")
        print(f"📊 Classes: {class_names}")
    else:
        print("⚠️  Model not found. API will run but predictions will fail.")
    
    print("\n" + "="*80)
    print("🌐 Starting Flask server...")
    print("="*80)
    print(f"\n📍 API URL: http://localhost:5000")
    print(f"📖 Documentation: http://localhost:5000")
    print(f"🏥 Health Check: http://localhost:5000/api/health")
    print(f"ℹ️  Model Info: http://localhost:5000/api/model/info")
    print(f"🎯 Predict: POST to http://localhost:5000/api/predict")
    print("\n" + "="*80 + "\n")
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False
    )
