"""
app_gradio.py - Interactive Gradio Interface for ASL Word Recognition

This application provides a complete web interface for:
- Training the model
- Video-based sign language recognition
- Real-time webcam recognition
- Model statistics and evaluation

Author: AI Assistant
Date: 2025-11-24
"""

import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models.video import r3d_18, R3D_18_Weights
from PIL import Image
import cv2
import numpy as np
import json
from pathlib import Path
import subprocess
import sys
import os
import pandas as pd
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    MODELS_DIR = Path('./models')
    METADATA_DIR = Path('./asl_dataset/metadata')
    RESULTS_DIR = Path('./results')
    MODEL_PATH = MODELS_DIR / 'best_model.pth'
    CLASS_MAPPING_JSON = METADATA_DIR / 'class_mapping.json'
    
    NUM_FRAMES = 16
    IMG_SIZE = 112
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class ASL3DResNet(nn.Module):
    """3D ResNet-18 for ASL recognition"""
    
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
# GLOBALS
# ============================================================================

model = None
class_mapping = None
class_names = None
transform = None

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_model():
    """Load trained model and class mapping"""
    global model, class_mapping, class_names, transform
    
    try:
        # Load class mapping
        with open(Config.CLASS_MAPPING_JSON, 'r') as f:
            class_mapping = json.load(f)
        
        class_names = sorted(class_mapping.keys())
        num_classes = len(class_names)
        
        # Create model
        model = ASL3DResNet(num_classes=num_classes, pretrained=False)
        
        # Load weights
        if Config.MODEL_PATH.exists():
            checkpoint = torch.load(Config.MODEL_PATH, map_location=Config.DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(Config.DEVICE)
            model.eval()
            
            # Setup transform
            transform = transforms.Compose([
                transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.43216, 0.394666, 0.37645],
                                   std=[0.22803, 0.22145, 0.216989])
            ])
            
            return True, f"✅ Model loaded successfully! ({num_classes} classes)"
        else:
            return False, "⚠️ No trained model found. Please train the model first."
    
    except Exception as e:
        return False, f"❌ Error loading model: {str(e)}"

def extract_frames_from_video(video_path, num_frames=16):
    """Extract frames uniformly from video"""
    try:
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        # Get total frames
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            return None, "❌ Error: Video has no frames"
        
        # Sample frame indices uniformly
        if total_frames >= num_frames:
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        else:
            indices = list(range(total_frames))
            # Repeat last frame if needed
            while len(indices) < num_frames:
                indices.append(total_frames - 1)
        
        # Extract frames
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            else:
                # Use last frame if reading fails
                if frames:
                    frames.append(frames[-1])
        
        cap.release()
        
        if len(frames) != num_frames:
            return None, f"❌ Error: Expected {num_frames} frames, got {len(frames)}"
        
        return frames, "✅ Frames extracted successfully"
    
    except Exception as e:
        return None, f"❌ Error extracting frames: {str(e)}"

def preprocess_frames(frames):
    """Preprocess frames for model input"""
    try:
        processed_frames = []
        
        for frame in frames:
            # Convert numpy array to PIL Image
            img = Image.fromarray(frame.astype('uint8'))
            
            # Apply transforms
            img_tensor = transform(img)
            processed_frames.append(img_tensor)
        
        # Stack: (T, C, H, W) -> (C, T, H, W)
        frames_tensor = torch.stack(processed_frames)
        frames_tensor = frames_tensor.permute(1, 0, 2, 3)
        
        # Add batch dimension: (C, T, H, W) -> (1, C, T, H, W)
        frames_tensor = frames_tensor.unsqueeze(0)
        
        return frames_tensor
    
    except Exception as e:
        return None

def predict_video(video_path):
    """Predict ASL word from video"""
    global model, class_names, transform
    
    if model is None:
        success, message = load_model()
        if not success:
            return {
                "prediction": "❌ Model not loaded",
                "confidence": 0.0,
                "all_probabilities": message
            }
    
    try:
        # Extract frames
        frames, message = extract_frames_from_video(video_path, Config.NUM_FRAMES)
        
        if frames is None:
            return {
                "prediction": "❌ Error",
                "confidence": 0.0,
                "all_probabilities": message
            }
        
        # Preprocess
        frames_tensor = preprocess_frames(frames)
        
        if frames_tensor is None:
            return {
                "prediction": "❌ Error",
                "confidence": 0.0,
                "all_probabilities": "Failed to preprocess frames"
            }
        
        # Predict
        frames_tensor = frames_tensor.to(Config.DEVICE)
        
        with torch.no_grad():
            outputs = model(frames_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_word = class_names[predicted_idx.item()]
        confidence_score = confidence.item()
        
        # Get all probabilities
        all_probs = probabilities[0].cpu().numpy()
        prob_dict = {class_names[i]: f"{all_probs[i]*100:.2f}%" for i in range(len(class_names))}
        
        # Sort by probability
        prob_dict = dict(sorted(prob_dict.items(), key=lambda x: float(x[1].strip('%')), reverse=True))
        
        # Format output
        prob_text = "\n".join([f"{word}: {prob}" for word, prob in prob_dict.items()])
        
        return {
            "prediction": f"🎯 **{predicted_word.upper()}**",
            "confidence": confidence_score,
            "all_probabilities": f"### All Predictions:\n\n{prob_text}"
        }
    
    except Exception as e:
        return {
            "prediction": "❌ Error",
            "confidence": 0.0,
            "all_probabilities": f"Error during prediction: {str(e)}"
        }

def get_model_info():
    """Get model information and statistics"""
    try:
        info_text = "# 📊 Model Information\n\n"
        
        # Check if model exists
        if Config.MODEL_PATH.exists():
            checkpoint = torch.load(Config.MODEL_PATH, map_location='cpu')
            
            info_text += "## ✅ Model Status: Trained\n\n"
            info_text += f"- **Architecture**: 3D ResNet-18\n"
            info_text += f"- **Epoch**: {checkpoint.get('epoch', 'N/A')}\n"
            info_text += f"- **Validation Loss**: {checkpoint.get('val_loss', 0):.4f}\n"
            info_text += f"- **Validation Accuracy**: {checkpoint.get('val_acc', 0)*100:.2f}%\n"
            info_text += f"- **Number of Classes**: {checkpoint['config']['num_classes']}\n"
            info_text += f"- **Input Frames**: {checkpoint['config']['num_frames']}\n"
            info_text += f"- **Image Size**: {checkpoint['config']['img_size']}x{checkpoint['config']['img_size']}\n\n"
            
            # Class names
            class_mapping = checkpoint.get('class_mapping', {})
            classes = sorted(class_mapping.keys())
            info_text += f"### 🏷️ Classes ({len(classes)}):\n"
            info_text += ", ".join([f"`{c}`" for c in classes]) + "\n\n"
            
            # Training summary
            if Config.MODELS_DIR.joinpath('training_summary.json').exists():
                with open(Config.MODELS_DIR / 'training_summary.json', 'r') as f:
                    summary = json.load(f)
                
                info_text += "### 📈 Training Summary:\n"
                info_text += f"- **Test Accuracy**: {summary.get('test_accuracy', 0)*100:.2f}%\n"
                info_text += f"- **Best Validation Accuracy**: {summary.get('best_val_accuracy', 0)*100:.2f}%\n"
                info_text += f"- **Training Time**: {summary.get('training_time_minutes', 0):.1f} minutes\n"
        else:
            info_text += "## ⚠️ Model Status: Not Trained\n\n"
            info_text += "Please train the model first using the **Train Model** tab.\n"
        
        return info_text
    
    except Exception as e:
        return f"❌ Error getting model info: {str(e)}"

def train_model_ui(progress=gr.Progress()):
    """Train model from UI"""
    try:
        progress(0, desc="🚀 Starting training...")
        
        # Use the quick training script
        script_path = Path(__file__).parent / '4_train_model_quick.py'
        
        if not script_path.exists():
            return "❌ Training script not found!"
        
        progress(0.1, desc="📦 Loading data...")
        
        # Run training script
        python_exe = sys.executable
        process = subprocess.Popen(
            [python_exe, str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        output_lines = []
        
        # Read output in real-time
        for line in process.stdout:
            output_lines.append(line)
            
            # Update progress based on output
            if "Epoch" in line:
                try:
                    # Extract epoch number
                    epoch_str = line.split("Epoch")[1].split("/")[0].strip()
                    current_epoch = int(epoch_str)
                    total_epochs = 20  # From quick training script
                    progress_val = 0.1 + (current_epoch / total_epochs) * 0.8
                    progress(progress_val, desc=f"🏋️ Training Epoch {current_epoch}/{total_epochs}")
                except:
                    pass
        
        process.wait()
        
        if process.returncode == 0:
            progress(1.0, desc="✅ Training complete!")
            
            # Reload model
            load_model()
            
            full_output = "".join(output_lines)
            return f"✅ **Training Completed Successfully!**\n\n```\n{full_output}\n```"
        else:
            error_output = process.stderr.read()
            return f"❌ **Training Failed!**\n\n```\n{error_output}\n```"
    
    except Exception as e:
        return f"❌ Error during training: {str(e)}"

def get_dataset_stats():
    """Get dataset statistics"""
    try:
        stats_text = "# 📊 Dataset Statistics\n\n"
        
        # Check if metadata exists
        train_csv = Config.METADATA_DIR / 'train_index.csv'
        val_csv = Config.METADATA_DIR / 'val_index.csv'
        test_csv = Config.METADATA_DIR / 'test_index.csv'
        
        if all([train_csv.exists(), val_csv.exists(), test_csv.exists()]):
            train_df = pd.read_csv(train_csv)
            val_df = pd.read_csv(val_csv)
            test_df = pd.read_csv(test_csv)
            
            total = len(train_df) + len(val_df) + len(test_df)
            
            stats_text += "## 📁 Dataset Split:\n\n"
            stats_text += f"- **Total Videos**: {total}\n"
            stats_text += f"- **Training**: {len(train_df)} ({len(train_df)/total*100:.1f}%)\n"
            stats_text += f"- **Validation**: {len(val_df)} ({len(val_df)/total*100:.1f}%)\n"
            stats_text += f"- **Test**: {len(test_df)} ({len(test_df)/total*100:.1f}%)\n\n"
            
            # Per-class statistics
            stats_text += "## 🏷️ Samples per Class:\n\n"
            stats_text += "| Class | Train | Val | Test | Total |\n"
            stats_text += "|-------|-------|-----|------|-------|\n"
            
            for word in sorted(train_df['word'].unique()):
                train_count = len(train_df[train_df['word'] == word])
                val_count = len(val_df[val_df['word'] == word])
                test_count = len(test_df[test_df['word'] == word])
                total_count = train_count + val_count + test_count
                
                stats_text += f"| {word} | {train_count} | {val_count} | {test_count} | {total_count} |\n"
        else:
            stats_text += "⚠️ Dataset not found. Please run data preparation scripts first.\n"
        
        return stats_text
    
    except Exception as e:
        return f"❌ Error getting dataset stats: {str(e)}"

# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_interface():
    """Create Gradio interface"""
    
    # Custom CSS
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif;
    }
    .output-class {
        font-size: 24px;
        font-weight: bold;
        color: #2ecc71;
    }
    .confidence-class {
        font-size: 18px;
        color: #3498db;
    }
    """
    
    with gr.Blocks(title="ASL Word Recognition", theme=gr.themes.Soft(), css=custom_css) as app:
        
        gr.Markdown("""
        # 🤟 ASL Word Recognition System
        ### Real-time American Sign Language Recognition using 3D ResNet-18
        
        This system can recognize ASL words from videos using deep learning.
        """)
        
        # Tabs
        with gr.Tabs():
            
            # ===================== TAB 1: VIDEO PREDICTION =====================
            with gr.Tab("🎥 Video Recognition"):
                gr.Markdown("### Upload a video of an ASL sign to get a prediction")
                
                with gr.Row():
                    with gr.Column():
                        video_input = gr.Video(label="Upload ASL Video")
                        predict_btn = gr.Button("🔍 Predict Sign", variant="primary", size="lg")
                    
                    with gr.Column():
                        prediction_output = gr.Markdown(label="Prediction", value="Upload a video and click Predict")
                        confidence_output = gr.Number(label="Confidence Score", value=0.0)
                        probabilities_output = gr.Markdown(label="All Probabilities")
                
                # Examples
                gr.Markdown("### 📚 Example Usage:")
                gr.Markdown("""
                1. Upload a video file (MP4, AVI, MOV, etc.)
                2. Click **Predict Sign**
                3. View the prediction and confidence scores
                
                **Tip**: For best results, ensure the video shows clear hand movements.
                """)
                
                predict_btn.click(
                    fn=predict_video,
                    inputs=[video_input],
                    outputs=[prediction_output, confidence_output, probabilities_output]
                )
            
            # ===================== TAB 2: WEBCAM RECOGNITION =====================
            with gr.Tab("📹 Webcam Recognition"):
                gr.Markdown("### Real-time recognition from webcam (Coming Soon)")
                gr.Markdown("""
                ⚠️ **This feature is under development**
                
                Future capabilities:
                - Real-time video capture from webcam
                - Frame-by-frame analysis
                - Live predictions
                """)
            
            # ===================== TAB 3: TRAIN MODEL =====================
            with gr.Tab("🏋️ Train Model"):
                gr.Markdown("### Train or Re-train the Model")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("""
                        Click the button below to start training the model.
                        
                        **Training Parameters:**
                        - Architecture: 3D ResNet-18
                        - Epochs: 20 (with early stopping)
                        - Batch Size: 4
                        - Optimizer: Adam
                        - Learning Rate: 0.001
                        
                        **Note**: Training may take 15-30 minutes on CPU.
                        """)
                        
                        train_btn = gr.Button("🚀 Start Training", variant="primary", size="lg")
                    
                    with gr.Column():
                        training_output = gr.Textbox(
                            label="Training Progress",
                            lines=20,
                            max_lines=30,
                            value="Click 'Start Training' to begin...",
                            interactive=False
                        )
                
                train_btn.click(
                    fn=train_model_ui,
                    inputs=[],
                    outputs=[training_output]
                )
            
            # ===================== TAB 4: MODEL INFO =====================
            with gr.Tab("ℹ️ Model Info"):
                gr.Markdown("### Model Information and Statistics")
                
                with gr.Row():
                    with gr.Column():
                        model_info_btn = gr.Button("🔄 Refresh Model Info", variant="secondary")
                        model_info_output = gr.Markdown(value=get_model_info())
                    
                    with gr.Column():
                        dataset_info_btn = gr.Button("🔄 Refresh Dataset Info", variant="secondary")
                        dataset_info_output = gr.Markdown(value=get_dataset_stats())
                
                model_info_btn.click(
                    fn=get_model_info,
                    inputs=[],
                    outputs=[model_info_output]
                )
                
                dataset_info_btn.click(
                    fn=get_dataset_stats,
                    inputs=[],
                    outputs=[dataset_info_output]
                )
            
            # ===================== TAB 5: ABOUT =====================
            with gr.Tab("📖 About"):
                gr.Markdown("""
                ## About This Project
                
                ### 🎯 Project Overview
                This is a complete ASL (American Sign Language) word recognition system built with:
                - **Deep Learning**: 3D ResNet-18 architecture
                - **Transfer Learning**: Pretrained on Kinetics-400 dataset
                - **Real-world Data**: WLASL dataset with 2000+ ASL words
                
                ### 🛠️ Technology Stack
                - **Backend**: PyTorch, OpenCV, NumPy
                - **Frontend**: Gradio
                - **Model**: 3D Convolutional Neural Network
                - **Dataset**: WLASL (Word-Level American Sign Language)
                
                ### 📊 Recognized Words
                The model can recognize the following ASL words:
                - hello, thanks, help, stop
                - yes, no, please, sorry
                - good, bad
                
                ### 🚀 Quick Start Guide
                1. **Train Model**: Go to "Train Model" tab and click "Start Training"
                2. **Test Recognition**: Upload a video in "Video Recognition" tab
                3. **View Stats**: Check "Model Info" for performance metrics
                
                ### 📝 Notes
                - Training takes ~15-30 minutes on CPU
                - For best results, use clear videos with good lighting
                - Model saves automatically after training
                
                ### 👨‍💻 Development
                - Built with ❤️ using AI assistance
                - Date: November 24, 2025
                
                ---
                
                **Need Help?** Check the README.md file for detailed documentation.
                """)
        
        # Footer
        gr.Markdown("""
        ---
        <center>
        Made with 🤟 | ASL Word Recognition System | 2025
        </center>
        """)
    
    return app

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 LAUNCHING ASL WORD RECOGNITION INTERFACE")
    print("="*80)
    
    # Try to load model on startup
    success, message = load_model()
    print(f"\n{message}\n")
    
    # Create and launch interface
    app = create_interface()
    
    print("="*80)
    print("🌐 Starting Gradio server...")
    print("="*80 + "\n")
    
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False
    )
