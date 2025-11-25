"""
app_streamlit.py - Streamlit Interface for ASL Word Recognition

Alternative lightweight interface using Streamlit.

Author: AI Assistant
Date: 2025-11-24
"""

import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models.video import r3d_18, R3D_18_Weights
from PIL import Image
import cv2
import numpy as np
import json
from pathlib import Path
import pandas as pd
import time

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="ASL Word Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    MODELS_DIR = Path('./models')
    METADATA_DIR = Path('./asl_dataset/metadata')
    MODEL_PATH = MODELS_DIR / 'best_model.pth'
    CLASS_MAPPING_JSON = METADATA_DIR / 'class_mapping.json'
    
    NUM_FRAMES = 16
    IMG_SIZE = 112
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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
# CACHE FUNCTIONS
# ============================================================================

@st.cache_resource
def load_model():
    """Load model (cached)"""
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
            
            return model, class_names, transform, True
        else:
            return None, class_names, None, False
    
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None, False

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def extract_frames_from_video(video_bytes, num_frames=16):
    """Extract frames from video bytes"""
    try:
        # Save to temp file
        temp_path = "temp_video.mp4"
        with open(temp_path, "wb") as f:
            f.write(video_bytes)
        
        cap = cv2.VideoCapture(temp_path)
        frames = []
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            return None, "Error: Video has no frames"
        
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
        
        # Clean up
        Path(temp_path).unlink(missing_ok=True)
        
        return frames, "Success"
    
    except Exception as e:
        return None, f"Error: {str(e)}"

def predict_video(video_bytes, model, class_names, transform):
    """Predict from video"""
    try:
        # Extract frames
        frames, message = extract_frames_from_video(video_bytes, Config.NUM_FRAMES)
        
        if frames is None:
            return None, None, message
        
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
        confidence_score = confidence.item()
        
        # Get all probabilities
        all_probs = probabilities[0].cpu().numpy()
        prob_dict = {class_names[i]: all_probs[i] for i in range(len(class_names))}
        prob_dict = dict(sorted(prob_dict.items(), key=lambda x: x[1], reverse=True))
        
        return predicted_word, confidence_score, prob_dict
    
    except Exception as e:
        return None, None, f"Error: {str(e)}"

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/sign-language.png", width=100)
        st.title("🤟 ASL Recognition")
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            ["🎥 Video Recognition", "ℹ️ Model Info", "📊 Dataset Stats", "📖 About"]
        )
        
        st.markdown("---")
        st.markdown("### Quick Stats")
        
        # Device info
        device_emoji = "🚀" if torch.cuda.is_available() else "💻"
        st.info(f"{device_emoji} Device: {Config.DEVICE}")
        
        # Model status
        model_exists = Config.MODEL_PATH.exists()
        if model_exists:
            st.success("✅ Model Loaded")
        else:
            st.warning("⚠️ Model Not Found")
    
    # Main content
    if page == "🎥 Video Recognition":
        st.title("🎥 ASL Video Recognition")
        st.markdown("Upload a video of an ASL sign to get a prediction")
        
        # Load model
        model, class_names, transform, model_loaded = load_model()
        
        if not model_loaded:
            st.error("⚠️ Model not found! Please train the model first.")
            st.info("Run: `python 4_train_model_quick.py` to train the model")
            return
        
        st.success(f"✅ Model loaded successfully! ({len(class_names)} classes)")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video showing an ASL sign"
        )
        
        if uploaded_file is not None:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.video(uploaded_file)
            
            with col2:
                if st.button("🔍 Predict Sign", type="primary", use_container_width=True):
                    with st.spinner("Processing video..."):
                        video_bytes = uploaded_file.read()
                        predicted_word, confidence, prob_dict = predict_video(
                            video_bytes, model, class_names, transform
                        )
                        
                        if predicted_word:
                            st.markdown("### 🎯 Prediction Results")
                            st.success(f"**Predicted Sign:** {predicted_word.upper()}")
                            st.metric("Confidence", f"{confidence * 100:.2f}%")
                            
                            st.markdown("---")
                            st.markdown("### 📊 All Predictions")
                            
                            # Create a bar chart
                            df = pd.DataFrame({
                                'Word': list(prob_dict.keys()),
                                'Probability': [v * 100 for v in prob_dict.values()]
                            })
                            
                            st.bar_chart(df.set_index('Word'))
                            
                            # Show table
                            st.dataframe(
                                df.style.format({'Probability': '{:.2f}%'}),
                                use_container_width=True
                            )
                        else:
                            st.error(f"Prediction failed: {prob_dict}")
        else:
            st.info("👆 Upload a video file to get started")
            
            st.markdown("---")
            st.markdown("### 📚 Tips for Best Results")
            st.markdown("""
            - Ensure good lighting in the video
            - Keep the hand clearly visible
            - Use videos 1-3 seconds long
            - Avoid blurry or shaky footage
            """)
    
    elif page == "ℹ️ Model Info":
        st.title("ℹ️ Model Information")
        
        if Config.MODEL_PATH.exists():
            checkpoint = torch.load(Config.MODEL_PATH, map_location='cpu')
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🏗️ Architecture")
                st.info("3D ResNet-18")
                
                st.markdown("### 📊 Training Info")
                st.metric("Epoch", checkpoint.get('epoch', 'N/A'))
                st.metric("Validation Loss", f"{checkpoint.get('val_loss', 0):.4f}")
                st.metric("Validation Accuracy", f"{checkpoint.get('val_acc', 0)*100:.2f}%")
            
            with col2:
                st.markdown("### ⚙️ Configuration")
                config = checkpoint.get('config', {})
                st.info(f"**Classes:** {config.get('num_classes', 'N/A')}")
                st.info(f"**Frames:** {config.get('num_frames', 'N/A')}")
                st.info(f"**Image Size:** {config.get('img_size', 'N/A')}x{config.get('img_size', 'N/A')}")
                
                st.markdown("### 🏷️ Recognized Words")
                class_mapping = checkpoint.get('class_mapping', {})
                classes = sorted(class_mapping.keys())
                st.write(", ".join([f"`{c}`" for c in classes]))
            
            # Training summary
            if Config.MODELS_DIR.joinpath('training_summary.json').exists():
                st.markdown("---")
                st.markdown("### 📈 Performance Summary")
                
                with open(Config.MODELS_DIR / 'training_summary.json', 'r') as f:
                    summary = json.load(f)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Test Accuracy", f"{summary.get('test_accuracy', 0)*100:.2f}%")
                
                with col2:
                    st.metric("Best Val Accuracy", f"{summary.get('best_val_accuracy', 0)*100:.2f}%")
                
                with col3:
                    st.metric("Training Time", f"{summary.get('training_time_minutes', 0):.1f} min")
        else:
            st.warning("⚠️ No trained model found")
            st.info("Run the training script to create a model")
    
    elif page == "📊 Dataset Stats":
        st.title("📊 Dataset Statistics")
        
        train_csv = Config.METADATA_DIR / 'train_index.csv'
        val_csv = Config.METADATA_DIR / 'val_index.csv'
        test_csv = Config.METADATA_DIR / 'test_index.csv'
        
        if all([train_csv.exists(), val_csv.exists(), test_csv.exists()]):
            train_df = pd.read_csv(train_csv)
            val_df = pd.read_csv(val_csv)
            test_df = pd.read_csv(test_csv)
            
            total = len(train_df) + len(val_df) + len(test_df)
            
            # Overview
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Videos", total)
            with col2:
                st.metric("Training", len(train_df))
            with col3:
                st.metric("Validation", len(val_df))
            with col4:
                st.metric("Test", len(test_df))
            
            st.markdown("---")
            
            # Per-class stats
            st.markdown("### 🏷️ Samples per Class")
            
            stats_data = []
            for word in sorted(train_df['word'].unique()):
                stats_data.append({
                    'Class': word,
                    'Train': len(train_df[train_df['word'] == word]),
                    'Val': len(val_df[val_df['word'] == word]),
                    'Test': len(test_df[test_df['word'] == word]),
                    'Total': len(train_df[train_df['word'] == word]) + 
                            len(val_df[val_df['word'] == word]) + 
                            len(test_df[test_df['word'] == word])
                })
            
            stats_df = pd.DataFrame(stats_data)
            st.dataframe(stats_df, use_container_width=True)
            
            # Visualization
            st.markdown("### 📊 Distribution")
            st.bar_chart(stats_df.set_index('Class')[['Train', 'Val', 'Test']])
        else:
            st.warning("⚠️ Dataset not found")
            st.info("Run the data preparation scripts first")
    
    elif page == "📖 About":
        st.title("📖 About This Project")
        
        st.markdown("""
        ## 🎯 ASL Word Recognition System
        
        This is a complete American Sign Language (ASL) word recognition system that uses 
        deep learning to recognize signs from video input.
        
        ### 🛠️ Technology Stack
        
        - **Backend**: PyTorch, OpenCV, NumPy
        - **Frontend**: Streamlit
        - **Model**: 3D ResNet-18 (Convolutional Neural Network)
        - **Dataset**: WLASL (Word-Level American Sign Language)
        
        ### 📊 Features
        
        - ✅ Video-based sign recognition
        - ✅ Support for 10 ASL words
        - ✅ Real-time processing
        - ✅ Confidence scores and probability distributions
        - ✅ Model performance statistics
        
        ### 🚀 Quick Start
        
        1. **Prepare Data**: Run `0_create_sample_data.py`
        2. **Extract Frames**: Run `3_extract_frames_and_split.py`
        3. **Train Model**: Run `4_train_model_quick.py`
        4. **Launch App**: Run `streamlit run app_streamlit.py`
        
        ### 📝 Recognized Words
        
        The current model recognizes these ASL words:
        - hello, thanks, help, stop
        - yes, no, please, sorry
        - good, bad
        
        ### 👨‍💻 Development
        
        - Built with ❤️ using AI assistance
        - Date: November 24, 2025
        
        ### 📧 Need Help?
        
        Check the `README.md` file for detailed documentation and troubleshooting.
        """)
        
        st.markdown("---")
        st.markdown("<center>Made with 🤟 | ASL Word Recognition System | 2025</center>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
