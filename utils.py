"""
Utility functions for the object detection system.
"""

import cv2
import numpy as np
import os
from datetime import datetime


def create_directories():
    """Create necessary directories for the application."""
    directories = ['saves', 'models', 'logs']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")


def resize_frame(frame, max_width=800, max_height=600):
    """
    Resize frame while maintaining aspect ratio.
    
    Args:
        frame (numpy.ndarray): Input frame
        max_width (int): Maximum width
        max_height (int): Maximum height
        
    Returns:
        numpy.ndarray: Resized frame
    """
    height, width = frame.shape[:2]
    
    # Calculate scaling factor
    scale_w = max_width / width
    scale_h = max_height / height
    scale = min(scale_w, scale_h, 1.0)  # Don't upscale
    
    if scale < 1.0:
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(frame, (new_width, new_height))
    
    return frame


def draw_detection_summary(frame, detections, x_offset=10, y_offset=10):
    """
    Draw a summary of detections on the frame.
    
    Args:
        frame (numpy.ndarray): Input frame
        detections (list): List of detections
        x_offset (int): X offset for text
        y_offset (int): Y offset for text
        
    Returns:
        numpy.ndarray: Frame with detection summary
    """
    if not detections:
        return frame
    
    # Count detections by class
    class_counts = {}
    for det in detections:
        class_name = det['class_name']
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    # Draw summary
    y_pos = y_offset
    for class_name, count in class_counts.items():
        text = f"{class_name}: {count}"
        cv2.putText(frame, text, (x_offset, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_pos += 20
    
    return frame


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        box1 (tuple): (x1, y1, x2, y2) of first box
        box2 (tuple): (x1, y1, x2, y2) of second box
        
    Returns:
        float: IoU value
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def filter_detections_by_class(detections, target_classes):
    """
    Filter detections to only include specific classes.
    
    Args:
        detections (list): List of detections
        target_classes (list): List of target class names
        
    Returns:
        list: Filtered detections
    """
    return [det for det in detections if det['class_name'] in target_classes]


def get_detection_statistics(detections):
    """
    Get statistics about detections.
    
    Args:
        detections (list): List of detections
        
    Returns:
        dict: Detection statistics
    """
    if not detections:
        return {
            'total_detections': 0,
            'unique_classes': 0,
            'class_counts': {},
            'avg_confidence': 0.0,
            'min_confidence': 0.0,
            'max_confidence': 0.0
        }
    
    class_counts = {}
    confidences = []
    
    for det in detections:
        class_name = det['class_name']
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
        confidences.append(det['confidence'])
    
    return {
        'total_detections': len(detections),
        'unique_classes': len(class_counts),
        'class_counts': class_counts,
        'avg_confidence': np.mean(confidences),
        'min_confidence': np.min(confidences),
        'max_confidence': np.max(confidences)
    }


def log_detection_results(detections, filename=None):
    """
    Log detection results to a file.
    
    Args:
        detections (list): List of detections
        filename (str): Optional filename for log
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"logs/detection_log_{timestamp}.txt"
    
    # Create logs directory if it doesn't exist
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w') as f:
        f.write(f"Detection Results - {datetime.now()}\n")
        f.write("=" * 50 + "\n")
        
        if not detections:
            f.write("No detections found.\n")
        else:
            stats = get_detection_statistics(detections)
            f.write(f"Total detections: {stats['total_detections']}\n")
            f.write(f"Unique classes: {stats['unique_classes']}\n")
            f.write(f"Average confidence: {stats['avg_confidence']:.3f}\n")
            f.write("\nDetailed results:\n")
            
            for i, det in enumerate(detections):
                f.write(f"{i+1}. {det['class_name']} - "
                       f"Confidence: {det['confidence']:.3f} - "
                       f"BBox: {det['bbox']}\n")
    
    print(f"Detection results logged to: {filename}")


def test_camera_availability():
    """
    Test if camera is available and working.
    
    Returns:
        bool: True if camera is available, False otherwise
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return False
    
    ret, frame = cap.read()
    cap.release()
    return ret and frame is not None
