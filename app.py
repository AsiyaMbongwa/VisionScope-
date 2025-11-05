import streamlit as st
import os
import cv2
import numpy as np
from object_detector import ObjectDetector
from camera_handler import CameraHandler
from config import CONFIDENCE_THRESHOLD

# Page setup with modern theme
st.set_page_config(
    page_title="VisionScope | Real-Time Object Detection", 
    page_icon="", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for neon professional look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:wght@300;400;600&display=swap');
    
    .main {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    .title-text {
        font-family: 'Orbitron', sans-serif;
        font-weight: 900;
        font-size: 3.5rem;
        background: linear-gradient(90deg, #00ffff 0%, #ff00ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.5);
    }
    
    .subheader-text {
        font-family: 'Exo 2', sans-serif;
        font-weight: 300;
        font-size: 1.3rem;
        color: #e0e0ff;
        text-align: center;
        margin-bottom: 2rem;
        letter-spacing: 1px;
    }
    
    .hero-section {
        background: rgba(16, 18, 37, 0.8);
        border: 1px solid rgba(0, 255, 255, 0.3);
        border-radius: 15px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 0 20px rgba(0, 255, 255, 0.2);
        backdrop-filter: blur(10px);
    }
    
    .feature-card {
        background: rgba(20, 22, 45, 0.9);
        border: 1px solid rgba(255, 0, 255, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 0 15px rgba(255, 0, 255, 0.2);
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 0 25px rgba(255, 0, 255, 0.4);
    }
    
    .start-button {
        background: linear-gradient(90deg, #ff00ff 0%, #00ffff 100%);
        color: white;
        border: none;
        padding: 1rem 2rem;
        font-family: 'Orbitron', sans-serif;
        font-weight: 700;
        font-size: 1.2rem;
        border-radius: 50px;
        margin: 2rem auto;
        display: block;
        transition: all 0.3s ease;
        box-shadow: 0 0 20px rgba(255, 0, 255, 0.4);
    }
    
    .start-button:hover {
        transform: scale(1.05);
        box-shadow: 0 0 30px rgba(0, 255, 255, 0.6);
    }
    
    .footer {
        font-family: 'Exo 2', sans-serif;
        text-align: center;
        color: #8892b0;
        margin-top: 3rem;
        padding: 1rem;
        border-top: 1px solid rgba(0, 255, 255, 0.2);
    }
    
    .step-number {
        display: inline-block;
        width: 30px;
        height: 30px;
        background: linear-gradient(135deg, #00ffff 0%, #ff00ff 100%);
        border-radius: 50%;
        text-align: center;
        line-height: 30px;
        margin-right: 10px;
        font-weight: bold;
        color: #0f0f23;
        font-family: 'Orbitron', sans-serif;
    }
    
    .tech-badge {
        display: inline-block;
        background: rgba(0, 255, 255, 0.1);
        border: 1px solid rgba(0, 255, 255, 0.3);
        border-radius: 20px;
        padding: 0.3rem 1rem;
        margin: 0.2rem;
        font-family: 'Exo 2', sans-serif;
        font-size: 0.8rem;
        color: #00ffff;
    }
</style>
""", unsafe_allow_html=True)

# Header section with neon styling
st.markdown('<h1 class="title-text">VISION SCOPE</h1>', unsafe_allow_html=True)
st.markdown('<p class="subheader-text">Advanced Real-Time Object Detection Platform</p>', unsafe_allow_html=True)

# Hero section
with st.container():
    st.markdown('<div class="hero-section">', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div style='font-family: "Exo 2", sans-serif; color: #e0e0ff; line-height: 1.6;'>
        <h3 style='color: #00ffff; font-family: "Orbitron", sans-serif;'>Enterprise-Grade Computer Vision</h3>
        Welcome to <strong style='color: #ff00ff;'>VisionScope</strong>, a cutting-edge real-time object detection system 
        powered by <strong>YOLOv5</strong> and <strong>OpenCV</strong>. Our platform delivers military-grade precision 
        in identifying and tracking objects through your camera feed with unprecedented accuracy.
        </div>
        """, unsafe_allow_html=True)
        
        # Technology badges
        st.markdown("""
        <div style='margin: 1.5rem 0;'>
            <span class="tech-badge">YOLOv5</span>
            <span class="tech-badge">OpenCV</span>
            <span class="tech-badge">TensorFlow</span>
            <span class="tech-badge">PyTorch</span>
            <span class="tech-badge">Streamlit</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.image("https://miro.medium.com/v2/resize:fit:1000/1*VExD3B5yyOSRnxrR4CkBOg.gif", 
                caption="Live Detection Analytics", width='stretch')
    
    st.markdown('</div>', unsafe_allow_html=True)

# Features section
st.markdown("""
<div class='feature-card'>
    <h3 style='color: #ff00ff; font-family: "Orbitron", sans-serif; margin-bottom: 1.5rem;'>OPERATIONAL PROCEDURE</h3>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div style='text-align: center;'>
        <div class='step-number'>1</div>
        <h4 style='color: #00ffff; font-family: "Orbitron", sans-serif;'>INITIATE SYSTEM</h4>
        <p style='color: #e0e0ff; font-family: "Exo 2", sans-serif;'>Click the activation button to launch the detection engine</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style='text-align: center;'>
        <div class='step-number'>2</div>
        <h4 style='color: #00ffff; font-family: "Orbitron", sans-serif;'>CAMERA ENGAGEMENT</h4>
        <p style='color: #e0e0ff; font-family: "Exo 2", sans-serif;'>System automatically accesses and calibrates your camera feed</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div style='text-align: center;'>
        <div class='step-number'>3</div>
        <h4 style='color: #00ffff; font-family: "Orbitron", sans-serif;'>LIVE ANALYSIS</h4>
        <p style='color: #e0e0ff; font-family: "Exo 2", sans-serif;'>Watch as AI identifies objects with real-time precision tracking</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# Detection capabilities
st.markdown("""
<div class='feature-card'>
    <h3 style='color: #ff00ff; font-family: "Orbitron", sans-serif; margin-bottom: 1.5rem;'>DETECTION CAPABILITIES</h3>
    <div style='display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem; font-family: "Exo 2", sans-serif; color: #e0e0ff;'>
        <div>✓ Person & Vehicle Recognition</div>
        <div>✓ Electronic Device Detection</div>
        <div>✓ Furniture & Appliance ID</div>
        <div>✓ Animal & Wildlife Tracking</div>
        <div>✓ Sports Equipment Analysis</div>
        <div>✓ Kitchen Utensil Recognition</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if 'detection_active' not in st.session_state:
    st.session_state.detection_active = False
if 'detector' not in st.session_state:
    st.session_state.detector = None
if 'camera' not in st.session_state:
    st.session_state.camera = None

# Start button with prominent placement
st.markdown("---")
st.markdown('<h3 style="color: #00ffff; text-align: center;">🚀 LAUNCH DETECTION</h3>', unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    if not st.session_state.detection_active:
        if st.button("LAUNCH STANDALONE DETECTION", use_container_width=True, key="launch_main"):
            st.session_state.detection_active = True
            st.rerun()
    else:
        # Detection is active - show stop button
        if st.button("STOP DETECTION", use_container_width=True, key="stop_main"):
            st.session_state.detection_active = False
            if st.session_state.camera:
                st.session_state.camera.release()
            st.session_state.camera = None
            st.session_state.detector = None
            st.rerun()

# Detection view
if st.session_state.detection_active:
    # Initialize detector and camera if not already done
    if st.session_state.detector is None:
        with st.spinner("Initializing detection system..."):
            try:
                st.session_state.detector = ObjectDetector(confidence_threshold=CONFIDENCE_THRESHOLD)
                st.session_state.camera = CameraHandler()
                if not st.session_state.camera.initialize_camera():
                    st.error("Failed to initialize camera. Please check your camera connection.")
                    st.session_state.detection_active = False
                    st.session_state.detector = None
                    st.session_state.camera = None
                    st.stop()
            except Exception as e:
                st.error(f"Error initializing detection system: {e}")
                st.session_state.detection_active = False
                st.session_state.detector = None
                st.session_state.camera = None
                st.stop()
    
    # Detection loop - using Streamlit's rerun pattern
    if st.session_state.detector and st.session_state.camera:
        # Create placeholders for video and stats
        video_placeholder = st.empty()
        stats_placeholder = st.empty()
        
        # Read frame
        ret, frame = st.session_state.camera.read_frame()
        if not ret:
            st.error("Failed to read frame from camera")
            st.session_state.detection_active = False
        else:
            # Perform detection
            annotated_frame, detections = st.session_state.detector.detect_objects(frame)
            
            # Add FPS counter
            annotated_frame = st.session_state.camera.add_fps_text(annotated_frame)
            
            # Convert BGR to RGB for Streamlit
            annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            # Display frame
            video_placeholder.image(annotated_frame_rgb, width='stretch', channels="RGB")
            
            # Display stats
            if detections:
                unique_classes = list(set([det['class_name'] for det in detections]))
                stats_text = f"**Objects Detected:** {len(detections)} | **Classes:** {', '.join(unique_classes[:5])}"
                if len(unique_classes) > 5:
                    stats_text += "..."
                stats_placeholder.markdown(f"""
                <div style='background: rgba(0, 255, 255, 0.1); border: 1px solid rgba(0, 255, 255, 0.3); 
                border-radius: 10px; padding: 1rem; margin: 1rem 0; color: #00ffff; font-family: "Exo 2", sans-serif;'>
                {stats_text}
                </div>
                """, unsafe_allow_html=True)
            else:
                stats_placeholder.markdown("""
                <div style='background: rgba(0, 255, 255, 0.1); border: 1px solid rgba(0, 255, 255, 0.3); 
                border-radius: 10px; padding: 1rem; margin: 1rem 0; color: #00ffff; font-family: "Exo 2", sans-serif;'>
                <strong>Objects Detected:</strong> 0 | Scanning for objects...
                </div>
                """, unsafe_allow_html=True)
            
            # Auto-rerun to continue detection loop
            import time
            time.sleep(0.03)  # ~30 FPS
            st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div class="footer">
    <p>VISION SCOPE v2.1 | Developed by <strong style='color: #ff00ff;'>Mbongwa</strong></p>
    <p>Powered by <span style='color: #00ffff;'>OpenCV</span> • <span style='color: #00ffff;'>TensorFlow</span> • <span style='color: #00ffff;'>Streamlit</span></p>
    <p style='font-size: 0.8rem; margin-top: 1rem;'>© 2024 Advanced Computer Vision Systems. All rights reserved.</p>
</div>
""", unsafe_allow_html=True)