"""
Object Detection class using YOLOv5 for real-time detection.
"""

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from config import (
    MODEL_NAME, CONFIDENCE_THRESHOLD, IOU_THRESHOLD, 
    COCO_CLASSES, COLORS, FONT_SCALE, FONT_THICKNESS, BOX_THICKNESS
)


class ObjectDetector:
    """
    Real-time object detection using YOLOv5.
    """
    
    def __init__(self, model_name=MODEL_NAME, confidence_threshold=CONFIDENCE_THRESHOLD):
        """
        Initialize the object detector.
        
        Args:
            model_name (str): YOLOv5 model name (yolov5n, yolov5s, yolov5m, yolov5l, yolov5x)
            confidence_threshold (float): Minimum confidence for detections
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"Using device: {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load the YOLOv5 model."""
        try:
            print(f"Loading {self.model_name} model...")
            self.model = YOLO(f'{self.model_name}.pt')
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to YOLOv8n...")
            self.model = YOLO('yolov8n.pt')
    
    def detect_objects(self, frame):
        """
        Detect objects in a frame.
        
        Args:
            frame (numpy.ndarray): Input frame/image
            
        Returns:
            tuple: (annotated_frame, detections)
        """
        if self.model is None:
            return frame, []
        
        try:
           
            results = self.model(frame, conf=self.confidence_threshold, iou=IOU_THRESHOLD)
            
           
            detections = []
            annotated_frame = frame.copy()
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        
                        # Get confidence and class
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Class {class_id}"
                        
                        # Store detection
                        detection = {
                            'bbox': (x1, y1, x2, y2),
                            'confidence': confidence,
                            'class_id': class_id,
                            'class_name': class_name
                        }
                        detections.append(detection)
                        
                        # Draw bounding box
                        color = COLORS[class_id % len(COLORS)]
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)
                        
                        # Draw label
                        label = f"{class_name}: {confidence:.2f}"
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)[0]
                        
                        # Draw label background
                        cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                                    (x1 + label_size[0], y1), color, -1)
                        
                        # Draw label text
                        cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                                  cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 255), FONT_THICKNESS)
            
            return annotated_frame, detections
            
        except Exception as e:
            print(f"Error during detection: {e}")
            return frame, []
    
    def get_model_info(self):
        """Get information about the loaded model."""
        if self.model is None:
            return "No model loaded"
        
        return {
            'model_name': self.model_name,
            'device': self.device,
            'confidence_threshold': self.confidence_threshold,
            'num_classes': len(COCO_CLASSES)
        }
