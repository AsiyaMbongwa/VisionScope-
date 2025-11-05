"""
Setup script for the real-time object detection system.
"""

import os
import sys
import subprocess
import cv2
from utils import create_directories, test_camera_availability


def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required")
        return False
    print(f"Python version: {sys.version}")
    return True


def install_requirements():
    """Install required packages."""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing requirements: {e}")
        return False


def check_opencv():
    """Check if OpenCV is properly installed."""
    try:
        import cv2
        print(f"OpenCV version: {cv2.__version__}")
        return True
    except ImportError:
        print("Error: OpenCV not found")
        return False


def check_torch():
    """Check if PyTorch is properly installed."""
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
        return True
    except ImportError:
        print("Error: PyTorch not found")
        return False


def check_ultralytics():
    """Check if ultralytics is properly installed."""
    try:
        import ultralytics
        print(f"Ultralytics version: {ultralytics.__version__}")
        return True
    except ImportError:
        print("Error: Ultralytics not found")
        return False


def test_camera():
    """Test camera availability."""
    print("Testing camera availability...")
    if test_camera_availability():
        print("Camera is available and working!")
        return True
    else:
        print("Warning: Camera not available or not working")
        print("You can still run the system with video files")
        return False


def download_yolo_model():
    """Download YOLO model if not present."""
    print("Checking for YOLO model...")
    try:
        from ultralytics import YOLO
        # This will automatically download the model if not present
        model = YOLO('yolov8n.pt')
        print("YOLO model is ready!")
        return True
    except Exception as e:
        print(f"Error with YOLO model: {e}")
        return False


def main():
    """Main setup function."""
    print("Real-time Object Detection System Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create directories
    print("\nCreating directories...")
    create_directories()
    
    # Install requirements
    print("\nInstalling requirements...")
    if not install_requirements():
        return False
    
    # Check installations
    print("\nChecking installations...")
    checks = [
        ("OpenCV", check_opencv),
        ("PyTorch", check_torch),
        ("Ultralytics", check_ultralytics),
    ]
    
    all_passed = True
    for name, check_func in checks:
        print(f"\nChecking {name}...")
        if not check_func():
            all_passed = False
    
    # Test camera
    print("\nTesting camera...")
    test_camera()
    
    # Download YOLO model
    print("\nSetting up YOLO model...")
    download_yolo_model()
    
    print("\n" + "=" * 50)
    if all_passed:
        print("Setup completed successfully!")
        print("You can now run the system with: python main.py")
    else:
        print("Setup completed with some issues.")
        print("Please check the error messages above.")
    
    return all_passed


if __name__ == "__main__":
    main()
