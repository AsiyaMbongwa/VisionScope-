"""
Main application for real-time object detection.
"""

import cv2
import os
import time
from datetime import datetime
from object_detector import ObjectDetector
from camera_handler import CameraHandler
from config import CONFIDENCE_THRESHOLD

def show_welcome():
    """Show awesome ASCII art welcome"""
    print("\n" + "="*60)
    print("""
    ╔══════════════════════════════════════════════╗
    ║           🎯 VISION SCOPE                    ║
    ║      Real-Time Object Detection              ║
    ║                                              ║
    ║    Powered by YOLOv5 & OpenCV                ║
    ║    Developed by Mbongwa                      ║
    ╚══════════════════════════════════════════════╝
    """)
    print("="*60)
    print("\n✨ **FEATURES:**")
    print("   • Real-time object detection")
    print("   • Camera feed with bounding boxes") 
    print("   • Multiple object class recognition")
    print("   • Save frames with detections")
    print("\n🎮 **CONTROLS:**")
    print("   • Press 'q' to quit")
    print("   • Press 's' to save current frame")
    print("   • Press 'r' to reset")
    print("\n" + "="*60)
    print("Initializing system...")
    print("="*60)


class RealTimeObjectDetection:
    """
    Main application class for real-time object detection.
    """
    
    def __init__(self):
        """Initialize the application."""
        self.detector = None
        self.camera = None
        self.running = False
        self.save_counter = 0
        
    def initialize(self):
        """
        Initialize the detector and camera.
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        print("Initializing Real-time Object Detection System...")
        print("=" * 50)
        
        # Initialize object detector
        print("Loading object detector...")
        try:
            self.detector = ObjectDetector(confidence_threshold=CONFIDENCE_THRESHOLD)
            model_info = self.detector.get_model_info()
            print(f"Model: {model_info['model_name']}")
            print(f"Device: {model_info['device']}")
            print(f"Confidence threshold: {model_info['confidence_threshold']}")
            print(f"Number of classes: {model_info['num_classes']}")
        except Exception as e:
            print(f"Error initializing detector: {e}")
            return False
        
        # Initialize camera
        print("\nInitializing camera...")
        self.camera = CameraHandler()
        if not self.camera.initialize_camera():
            return False
        
        print("\nInitialization complete!")
        print("=" * 50)
        return True
    
    def run(self):
        """Run the main detection loop."""
        if not self.initialize():
            print("Failed to initialize. Exiting...")
            return
        
        self.running = True
        print("Starting real-time object detection...")
        print("Press 'q' to quit, 's' to save current frame, 'r' to reset")
        print("=" * 50)
        
        try:
            while self.running:
                # Read frame from camera
                ret, frame = self.camera.read_frame()
                if not ret:
                    print("Failed to read frame from camera")
                    break
                
                # Perform object detection
                start_time = time.time()
                annotated_frame, detections = self.detector.detect_objects(frame)
                detection_time = time.time() - start_time
                
                # Add FPS counter
                annotated_frame = self.camera.add_fps_text(annotated_frame)
                
                # Add detection time
                time_text = f"Detection time: {detection_time*1000:.1f}ms"
                cv2.putText(annotated_frame, time_text, (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Add information panel
                annotated_frame = self.camera.add_info_panel(annotated_frame, detections)
                
                # Display the frame
                cv2.imshow('Real-time Object Detection', annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Quit requested by user")
                    break
                elif key == ord('s'):
                    self._save_frame(annotated_frame, detections)
                elif key == ord('r'):
                    print("Resetting detection...")
                    # Could add reset functionality here if needed
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Error during detection: {e}")
        finally:
            self.cleanup()
    
    def _save_frame(self, frame, detections):
        """
        Save current frame with detections.
        
        Args:
            frame (numpy.ndarray): Frame to save
            detections (list): List of detections
        """
        try:
            # Create saves directory if it doesn't exist
            if not os.path.exists('saves'):
                os.makedirs('saves')
            
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"saves/detection_{timestamp}_{self.save_counter:03d}.jpg"
            
            # Save frame
            cv2.imwrite(filename, frame)
            self.save_counter += 1
            
            print(f"Frame saved: {filename}")
            print(f"Detections: {len(detections)} objects")
            
            # Print detection details
            for i, det in enumerate(detections):
                print(f"  {i+1}. {det['class_name']} (confidence: {det['confidence']:.2f})")
            
        except Exception as e:
            print(f"Error saving frame: {e}")
    
    def cleanup(self):
        """Clean up resources."""
        print("Cleaning up...")
        if self.camera:
            self.camera.release()
        cv2.destroyAllWindows()
        print("Cleanup complete")


def main():
    """Main function."""
    show_welcome()
    print("Real-time Object Detection System")
    print("Using YOLOv5 with OpenCV")
    print("=" * 50)
    
    # Create and run the application
    app = RealTimeObjectDetection()
    app.run()


if __name__ == "__main__":
    main()
