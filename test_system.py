"""
Test script to verify the object detection system is working correctly.
"""

import sys
import os
import cv2
import numpy as np
from datetime import datetime


def test_imports():
    """Test if all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        from ultralytics import YOLO
        print("✓ Ultralytics YOLO")
    except ImportError as e:
        print(f"✗ Ultralytics import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    return True


def test_yolo_model():
    """Test YOLO model loading."""
    print("\nTesting YOLO model...")
    
    try:
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')
        print("✓ YOLO model loaded successfully")
        
        # Test with a dummy image
        dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model(dummy_image)
        print("✓ YOLO inference test passed")
        return True
        
    except Exception as e:
        print(f"✗ YOLO model test failed: {e}")
        return False


def test_camera():
    """Test camera availability."""
    print("\nTesting camera...")
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("✗ Camera not available")
            return False
        
        ret, frame = cap.read()
        cap.release()
        
        if ret and frame is not None:
            print("✓ Camera is working")
            print(f"  Frame shape: {frame.shape}")
            return True
        else:
            print("✗ Camera read failed")
            return False
            
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
        return False


def test_object_detector():
    """Test the ObjectDetector class."""
    print("\nTesting ObjectDetector class...")
    
    try:
        from object_detector import ObjectDetector
        detector = ObjectDetector()
        print("✓ ObjectDetector initialized")
        
        # Test with dummy image
        dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
        annotated_frame, detections = detector.detect_objects(dummy_image)
        
        print("✓ Object detection test passed")
        print(f"  Detections found: {len(detections)}")
        return True
        
    except Exception as e:
        print(f"✗ ObjectDetector test failed: {e}")
        return False


def test_camera_handler():
    """Test the CameraHandler class."""
    print("\nTesting CameraHandler class...")
    
    try:
        from camera_handler import CameraHandler
        camera = CameraHandler()
        print("✓ CameraHandler initialized")
        
        if camera.initialize_camera():
            print("✓ Camera initialization successful")
            camera.release()
            return True
        else:
            print("✗ Camera initialization failed")
            return False
            
    except Exception as e:
        print(f"✗ CameraHandler test failed: {e}")
        return False


def test_utilities():
    """Test utility functions."""
    print("\nTesting utility functions...")
    
    try:
        from utils import create_directories, get_detection_statistics
        create_directories()
        print("✓ Directory creation works")
        
        # Test detection statistics
        dummy_detections = [
            {'class_name': 'person', 'confidence': 0.9, 'bbox': (10, 10, 100, 100)},
            {'class_name': 'car', 'confidence': 0.8, 'bbox': (200, 200, 300, 300)}
        ]
        stats = get_detection_statistics(dummy_detections)
        print("✓ Detection statistics calculation works")
        print(f"  Stats: {stats}")
        return True
        
    except Exception as e:
        print(f"✗ Utility functions test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("Real-time Object Detection System - Test Suite")
    print("=" * 50)
    print(f"Test started at: {datetime.now()}")
    print()
    
    tests = [
        ("Import Test", test_imports),
        ("YOLO Model Test", test_yolo_model),
        ("Camera Test", test_camera),
        ("ObjectDetector Test", test_object_detector),
        ("CameraHandler Test", test_camera_handler),
        ("Utilities Test", test_utilities),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * len(test_name))
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("Run 'python main.py' to start the real-time detection.")
    else:
        print("⚠️  Some tests failed. Please check the error messages above.")
        print("You may need to install missing dependencies or fix configuration issues.")
    
    print(f"Test completed at: {datetime.now()}")


if __name__ == "__main__":
    main()
