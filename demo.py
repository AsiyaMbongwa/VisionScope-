"""
Demo script for testing object detection without camera.
Uses sample images or video files for demonstration.
"""

import cv2
import os
import sys
from object_detector import ObjectDetector
from utils import create_directories, log_detection_results


def test_with_image(image_path):
    """
    Test object detection with a single image.
    
    Args:
        image_path (str): Path to the image file
    """
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    print(f"Testing detection on image: {image_path}")
    
    # Initialize detector
    detector = ObjectDetector()
    
    
    image = cv2.imread(image_path)
    if image is None:
        print("Error loading image")
        return
    
   
    annotated_image, detections = detector.detect_objects(image)
    
    
    print(f"Found {len(detections)} objects:")
    for i, det in enumerate(detections):
        print(f"  {i+1}. {det['class_name']} (confidence: {det['confidence']:.2f})")
    
    
    output_path = f"demo_result_{os.path.basename(image_path)}"
    cv2.imwrite(output_path, annotated_image)
    print(f"Result saved to: {output_path}")
    
    
    log_detection_results(detections, f"logs/demo_{os.path.basename(image_path)}.txt")
    
    
    cv2.imshow('Object Detection Demo', annotated_image)
    print("Press any key to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def test_with_video(video_path):
    """
    Test object detection with a video file.
    
    Args:
        video_path (str): Path to the video file
    """
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return
    
    print(f"Testing detection on video: {video_path}")
    
    
    detector = ObjectDetector()
    
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error opening video file")
        return
    
    frame_count = 0
    total_detections = 0
    
    print("Press 'q' to quit, 's' to save current frame")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        
        if frame_count % 5 == 0:
            annotated_frame, detections = detector.detect_objects(frame)
            total_detections += len(detections)
            
           
            cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Objects: {len(detections)}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Video Object Detection Demo', annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                output_path = f"demo_frame_{frame_count:06d}.jpg"
                cv2.imwrite(output_path, annotated_frame)
                print(f"Frame saved: {output_path}")
        else:
            cv2.imshow('Video Object Detection Demo', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"Processed {frame_count} frames")
    print(f"Total detections: {total_detections}")
    print(f"Average detections per frame: {total_detections/(frame_count//5):.2f}")


def create_sample_image():
    """
    Create a sample image with basic shapes for testing.
    """
    # Create a simple test image
    img = cv2.imread('sample.jpg') if os.path.exists('sample.jpg') else None
    
    if img is None:
        # Create a synthetic image
        img = cv2.imread('sample.jpg') if os.path.exists('sample.jpg') else None
        if img is None:
            print("No sample image found. Please provide an image file named 'sample.jpg'")
            return None
    
    return img


def main():
    """Main demo function."""
    print("Object Detection Demo")
    print("=" * 30)
    
    # Create directories
    create_directories()
    
    # Check command line arguments
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
        if input_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            test_with_image(input_path)
        elif input_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            test_with_video(input_path)
        else:
            print("Unsupported file format")
    else:
        # Interactive mode
        print("Demo options:")
        print("1. Test with image file")
        print("2. Test with video file")
        print("3. Test with sample image")
        
        choice = input("Enter your choice (1-3): ").strip()
        
        if choice == '1':
            image_path = input("Enter image file path: ").strip()
            test_with_image(image_path)
        elif choice == '2':
            video_path = input("Enter video file path: ").strip()
            test_with_video(video_path)
        elif choice == '3':
            sample_img = create_sample_image()
            if sample_img is not None:
                test_with_image('sample.jpg')
        else:
            print("Invalid choice")


if __name__ == "__main__":
    main()
