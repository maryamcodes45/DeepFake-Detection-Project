import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import sys, os
import matplotlib.pyplot as plt
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "### Deepfake Detection AI System\nAdvanced deep learning models for detecting synthetic media"
    }
)

# Custom CSS for Enhanced UI
st.markdown("""
<style>
    :root {
        --primary-color: #FF6B6B;
        --secondary-color: #4ECDC4;
        --success-color: #45B7D1;
        --danger-color: #FF6B6B;
        --text-dark: #2C3E50;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        border-left: 4px solid #667eea;
    }
    
    .result-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin: 1rem 0;
    }
    
    .model-info {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #667eea30;
    }
    
    .confidence-bar {
        width: 100%;
        height: 30px;
        background: #e0e0e0;
        border-radius: 15px;
        overflow: hidden;
        position: relative;
    }
    
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea, #764ba2);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
        font-size: 12px;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: #666;
        font-size: 14px;
        border-top: 1px solid #eee;
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)

# Dynamic Path Setup for src/cnn
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "cnn")))
from cnn_model import CNNModel

from efficientnet_pytorch import EfficientNet  # IMPORTANT
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model Loading Functions
@st.cache_resource
def load_efficientnet():
    model = EfficientNet.from_pretrained('efficientnet-b3')
    model._fc = nn.Linear(model._fc.in_features, 2)
    eff_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "efficientnet", "efficientnet_b3.pth"))
    state = torch.load(eff_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model

@st.cache_resource
def load_cnn():
    model = CNNModel(num_classes=2)
    cnn_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "cnn", "best_cnn_model.pth"))
    state = torch.load(cnn_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model

@st.cache_resource
def load_models_once():
    return load_cnn(), load_efficientnet()

# Image Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def preprocess_image(image_file):
    image = Image.open(image_file).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    return tensor, image

def predict(model, tensor):
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        pred_class = probs.argmax()
    return pred_class, probs

# ============= HEADER SECTION =============
st.markdown("""
<div class="header-container">
    <h1 style="margin: 0; font-size: 2.5em;">🔍 Deepfake Detection System</h1>
    <p style="margin: 0.5rem 0 0 0; font-size: 1.1em; opacity: 0.95;">Advanced AI-Powered Media Authentication</p>
    <p style="margin: 0.5rem 0 0 0; font-size: 0.95em; opacity: 0.85;">Comparing CNN vs EfficientNet-B3 Models</p>
</div>
""", unsafe_allow_html=True)

# ============= SIDEBAR =============
with st.sidebar:
    st.markdown("### 📊 System Information")
    st.info(f"🚀 **Device:** {device.type.upper()}", icon="⚡")
    
    st.markdown("### 📈 Model Details")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Model 1", "CNN")
    with col2:
        st.metric("Model 2", "EfficientNet-B3")
    
    st.markdown("### 📋 Instructions")
    with st.expander("How to Use", expanded=False):
        st.markdown("""
        1. **Upload Image**: Click on the file uploader to select an image
        2. **View Results**: Both models will analyze the image simultaneously
        3. **Compare Predictions**: See how both models classify the image
        4. **Check Confidence**: Higher percentage = more confident prediction
        5. **Analyze**: Use the comparison charts to understand model agreement
        """)
    
    st.markdown("---")
    st.markdown("### 🏆 Model Capabilities")
    st.markdown("""
    - **Accuracy**: High-performance deep learning
    - **Speed**: Real-time predictions
    - **Robustness**: Trained on diverse datasets
    - **Reliability**: Confidence scores for each prediction
    """)

# ============= MAIN CONTENT =============
st.markdown("### 📸 Upload & Analyze")

col_upload, col_info = st.columns([2, 1])

with col_upload:
    uploaded_file = st.file_uploader("Choose an image to analyze", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

with col_info:
    st.markdown("""
    <div class="model-info">
        <strong>Supported Formats:</strong> JPG, PNG<br>
        <strong>Max Size:</strong> 200MB<br>
        <strong>Resolution:</strong> Any
    </div>
    """, unsafe_allow_html=True)

# ============= PREDICTIONS SECTION =============
if uploaded_file:
    # Load models
    cnn_model, efficient_model = load_models_once()
    
    # Preprocess image
    tensor, original_image = preprocess_image(uploaded_file)
    
    # Get predictions
    cnn_pred, cnn_probs = predict(cnn_model, tensor)
    eff_pred, eff_probs = predict(efficient_model, tensor)
    
    class_names = ["🚫 FAKE", "✅ REAL"]
    
    # Display uploaded image
    st.markdown("---")
    st.markdown("### 🖼️ Uploaded Image")
    col_img, col_info_box = st.columns([2, 1])
    
    with col_img:
        st.image(original_image, use_column_width=True)
    
    with col_info_box:
        st.markdown("""
        <div class="result-card">
            <strong>📊 Image Information</strong><br>
            <small>Size: """ + str(original_image.size) + """<br>
            Format: """ + uploaded_file.name.split('.')[-1].upper() + """<br>
            Processing: Complete ✅</small>
        </div>
        """, unsafe_allow_html=True)
    
    # ============= RESULTS SECTION =============
    st.markdown("---")
    st.markdown("### 🎯 Detection Results")
    
    # Results in columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="result-card">
            <h3 style="margin-top: 0; color: #667eea;">🤖 CNN Model</h3>
        """, unsafe_allow_html=True)
        
        pred_label = class_names[cnn_pred]
        confidence = cnn_probs[cnn_pred] * 100
        
        if cnn_pred == 1:  # REAL
            st.success(f"**Prediction:** {pred_label}", icon="✅")
        else:  # FAKE
            st.warning(f"**Prediction:** {pred_label}", icon="⚠️")
        
        st.metric("Confidence Score", f"{confidence:.2f}%")
        
        # Confidence visualization
        st.markdown(f"""
        <div class="confidence-bar">
            <div class="confidence-fill" style="width: {confidence}%;">
                {confidence:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        **Detailed Breakdown:**
        - FAKE: {cnn_probs[0]*100:.2f}%
        - REAL: {cnn_probs[1]*100:.2f}%
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="result-card">
            <h3 style="margin-top: 0; color: #764ba2;">⚡ EfficientNet-B3</h3>
        """, unsafe_allow_html=True)
        
        pred_label_eff = class_names[eff_pred]
        confidence_eff = eff_probs[eff_pred] * 100
        
        if eff_pred == 1:  # REAL
            st.success(f"**Prediction:** {pred_label_eff}", icon="✅")
        else:  # FAKE
            st.warning(f"**Prediction:** {pred_label_eff}", icon="⚠️")
        
        st.metric("Confidence Score", f"{confidence_eff:.2f}%")
        
        # Confidence visualization
        st.markdown(f"""
        <div class="confidence-bar">
            <div class="confidence-fill" style="width: {confidence_eff}%;">
                {confidence_eff:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        **Detailed Breakdown:**
        - FAKE: {eff_probs[0]*100:.2f}%
        - REAL: {eff_probs[1]*100:.2f}%
        </div>
        """, unsafe_allow_html=True)
    
    # ============= AGREEMENT ANALYSIS =============
    st.markdown("---")
    st.markdown("### 📊 Model Comparison & Analysis")
    
    col_chart, col_stats = st.columns([2, 1])
    
    with col_chart:
        # Enhanced Bar Chart
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(class_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, cnn_probs*100, width, label="CNN", color='#667eea', alpha=0.8)
        bars2 = ax.bar(x + width/2, eff_probs*100, width, label="EfficientNet-B3", color='#764ba2', alpha=0.8)
        
        ax.set_ylabel("Confidence (%)", fontsize=12, fontweight='bold')
        ax.set_title("Prediction Confidence Comparison", fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(["🚫 FAKE", "✅ REAL"], fontsize=11)
        ax.legend(fontsize=10, loc='upper left')
        ax.set_ylim([0, 105])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        st.pyplot(fig, use_container_width=True)
    
    with col_stats:
        st.markdown("""
        <div class="result-card">
            <strong>🎯 Agreement Analysis</strong><br><br>
        """, unsafe_allow_html=True)
        
        if cnn_pred == eff_pred:
            agreement_pct = min(cnn_probs[cnn_pred], eff_probs[eff_pred]) * 100
            st.success(f"**Models Agree** ✅\n\nBoth models classified as:\n**{class_names[cnn_pred]}**\n\nConsensus: {agreement_pct:.1f}%", icon="🎯")
        else:
            st.warning(f"**Models Disagree** ⚠️\n\nCNN: {class_names[cnn_pred]}\n\nEfficientNet: {class_names[eff_pred]}", icon="🔀")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    # ============= ADVANCED METRICS =============
    st.markdown("---")
    st.markdown("### 📈 Advanced Metrics")
    
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    
    with metric_col1:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9em; color: #666; margin-bottom: 0.5rem;">CNN Max Conf.</div>
            <div style="font-size: 1.8em; font-weight: bold; color: #667eea;">{max(cnn_probs)*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_col2:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9em; color: #666; margin-bottom: 0.5rem;">EfficientNet Max Conf.</div>
            <div style="font-size: 1.8em; font-weight: bold; color: #764ba2;">{max(eff_probs)*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_col3:
        avg_confidence = (max(cnn_probs) + max(eff_probs)) / 2 * 100
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9em; color: #666; margin-bottom: 0.5rem;">Avg. Confidence</div>
            <div style="font-size: 1.8em; font-weight: bold; color: #45B7D1;">{avg_confidence:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_col4:
        consensus = "✅ YES" if cnn_pred == eff_pred else "❌ NO"
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9em; color: #666; margin-bottom: 0.5rem;">Model Consensus</div>
            <div style="font-size: 1.8em; font-weight: bold; color: {'#45B7D1' if cnn_pred == eff_pred else '#FF6B6B'};">{consensus}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Success message
    st.markdown("---")
    st.success("✨ Analysis Complete! | Both models processed successfully", icon="🎉")

else:
    st.info("👆 Upload an image to get started with deepfake detection!", icon="ℹ️")

# ============= FOOTER =============
st.markdown("""
<div class="footer">
    <hr style="margin: 2rem 0; border: none; border-top: 1px solid #eee;">
    <p><strong>🔍 Advanced Deepfake Detection System</strong></p>
    <p>Powered by CNN & EfficientNet-B3 | Real-time Media Authentication</p>
    <p style="color: #999; margin-top: 1rem;">© 2024 Deepfake Detection Project | Made with ❤️</p>
</div>
""", unsafe_allow_html=True)