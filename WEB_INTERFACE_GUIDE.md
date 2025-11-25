# 🤟 ASL Word Recognition - Web Interfaces

This project includes **TWO** professional web interfaces for interacting with the ASL recognition model:

---

## 🎯 Option 1: Gradio Interface (Recommended)

### Features:
- ✅ **Video Recognition**: Upload videos and get instant predictions
- ✅ **Model Training**: Train the model directly from the interface
- ✅ **Real-time Webcam** (Coming Soon): Live recognition
- ✅ **Model Statistics**: View training metrics and performance
- ✅ **Dataset Information**: Check dataset statistics

### How to Run:

#### Method 1: Using Batch Script (Easiest)
```batch
run_app.bat
```

#### Method 2: Manual
```batch
.venv\Scripts\activate
python app_gradio.py
```

### Access:
Open your browser and go to: **http://127.0.0.1:7860**

---

## 🎨 Option 2: Streamlit Interface (Lightweight)

### Features:
- ✅ **Cleaner UI**: Modern and minimalist design
- ✅ **Video Recognition**: Upload and predict
- ✅ **Interactive Charts**: Beautiful visualizations
- ✅ **Model & Dataset Info**: Comprehensive statistics
- ✅ **Faster Loading**: Lightweight alternative

### How to Run:

#### Method 1: Using Batch Script (Easiest)
```batch
run_streamlit.bat
```

#### Method 2: Manual
```batch
.venv\Scripts\activate
streamlit run app_streamlit.py
```

### Access:
Open your browser and go to: **http://localhost:8501**

---

## 📋 Before Running the Interfaces

Make sure you have:

1. ✅ **Created Sample Data**:
   ```batch
   python 0_create_sample_data.py
   ```

2. ✅ **Extracted Frames**:
   ```batch
   python 3_extract_frames_and_split.py
   ```

3. ✅ **Trained the Model**:
   ```batch
   python 4_train_model_quick.py
   ```

---

## 🆚 Which Interface Should You Use?

| Feature | Gradio | Streamlit |
|---------|--------|-----------|
| **UI Design** | Modern tabs | Sidebar navigation |
| **Training** | ✅ Built-in | ❌ External script |
| **Speed** | Medium | Fast |
| **Charts** | Basic | Beautiful |
| **Best For** | All-in-one solution | Quick predictions |

### Recommendation:
- **For complete workflow**: Use **Gradio** (`run_app.bat`)
- **For quick predictions**: Use **Streamlit** (`run_streamlit.bat`)

---

## 🎥 Using the Interface

### 1. Upload Video
- Click "Choose a video file"
- Select an MP4, AVI, or MOV file
- Video should show an ASL sign (1-3 seconds)

### 2. Get Prediction
- Click "Predict Sign" button
- View the predicted word and confidence score
- See probability distribution for all classes

### 3. Interpret Results
- **High confidence (>80%)**: Model is very confident
- **Medium confidence (50-80%)**: Reasonable prediction
- **Low confidence (<50%)**: Model is uncertain

---

## 🔧 Troubleshooting

### Interface won't start:
```batch
# Install dependencies
.venv\Scripts\activate
pip install gradio streamlit
```

### Model not found:
```batch
# Train the model first
python 4_train_model_quick.py
```

### Port already in use:
- **Gradio**: Change port in `app_gradio.py` (line with `server_port=7860`)
- **Streamlit**: Use `streamlit run app_streamlit.py --server.port 8502`

---

## 📸 Screenshots

### Gradio Interface
- Tab 1: Video Recognition
- Tab 2: Webcam Recognition
- Tab 3: Train Model
- Tab 4: Model Info
- Tab 5: About

### Streamlit Interface
- Sidebar: Navigation + Quick Stats
- Main: Video Recognition with Charts
- Model Info: Performance Metrics
- Dataset Stats: Distribution Visualization

---

## 🚀 Next Steps

After using the interface:

1. **Try Different Videos**: Test with various ASL signs
2. **Check Model Performance**: View confusion matrix in `./results/`
3. **Retrain with Real Data**: Download WLASL dataset for better accuracy
4. **Deploy to Cloud**: Use Gradio Spaces or Streamlit Cloud

---

## 📝 Notes

- **Training Time**: 15-30 minutes on CPU (from Gradio interface)
- **Prediction Time**: ~2-3 seconds per video
- **Supported Formats**: MP4, AVI, MOV, MKV
- **Video Requirements**: Clear hand movements, good lighting

---

Made with 🤟 | ASL Word Recognition System | 2025
