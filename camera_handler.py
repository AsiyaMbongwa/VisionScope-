"""
Camera handler for real-time video capture and processing.
"""

import cv2
import numpy as np
import time
from config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, FPS


class CameraHandler:
    """
    Handles camera operations for real-time video capture.
    """
    
    def __init__(self, camera_index=CAMERA_INDEX, width=FRAME_WIDTH, height=FRAME_HEIGHT):
        """
        Initialize camera handler.
        
        Args:
            camera_index (int): Camera index (usually 0 for default camera)
            width (int): Frame width
            height (int): Frame height
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
    def initialize_camera(self):
        """
        Initialize the camera.
        
        Returns:
            bool: True if camera initialized successfully, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            
            if not self.cap.isOpened():
                print(f"Error: Could not open camera {self.camera_index}")
                return False
            
           
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, FPS)
            
            
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            print(f"Camera initialized successfully!")
            print(f"Resolution: {actual_width}x{actual_height}")
            print(f"FPS: {actual_fps}")
            
            return True
            
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def read_frame(self):
        """
        Read a frame from the camera.
        
        Returns:
            tuple: (success, frame) where success is bool and frame is numpy array
        """
        if self.cap is None:
            return False, None
        
        try:
            ret, frame = self.cap.read()
            if ret:
                # Update FPS counter
                self._update_fps()
            return ret, frame
        except Exception as e:
            print(f"Error reading frame: {e}")
            return False, None
    
    def _update_fps(self):
        """Update FPS counter."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:  # Update every second
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def get_fps(self):
        """Get current FPS."""
        return self.current_fps
    
    def add_fps_text(self, frame):
        """
        Add FPS text to frame.
        
        Args:
            frame (numpy.ndarray): Input frame
            
        Returns:
            numpy.ndarray: Frame with FPS text
        """
        fps_text = f"FPS: {self.current_fps}"
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return frame
    
    def add_info_panel(self, frame, detections):
        """
        Add information panel to frame.
        
        Args:
            frame (numpy.ndarray): Input frame
            detections (list): List of detections
            
        Returns:
            numpy.ndarray: Frame with information panel
        """
        
        panel_height = 100
        panel = np.zeros((panel_height, frame.shape[1], 3), dtype=np.uint8)
        panel[:] = (50, 50, 50)  # Dark gray background
        
        
        detection_count = len(detections)
        count_text = f"Objects detected: {detection_count}"
        cv2.putText(panel, count_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
       
        if detections:
            unique_classes = list(set([det['class_name'] for det in detections]))
            classes_text = f"Classes: {', '.join(unique_classes[:5])}"  # Show first 5 classes
            if len(unique_classes) > 5:
                classes_text += "..."
            cv2.putText(panel, classes_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        
        instructions = "Press 'q' to quit, 's' to save image, 'r' to reset"
        cv2.putText(panel, instructions, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        
       
        combined_frame = np.vstack([frame, panel])
        return combined_frame
    
    def release(self):
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            cv2.destroyAllWindows()
            print("Camera released successfully")
    
    def is_initialized(self):
        """Check if camera is initialized."""
        return self.cap is not None and self.cap.isOpened()
