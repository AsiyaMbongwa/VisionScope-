# Real-time Object Detection System

A real-time object detection system using YOLOv5/YOLOv8 with OpenCV for live video processing. The system can detect and label objects like people, cars, phones, and many other COCO dataset classes in real-time.

## Features

- **Real-time Detection**: Live object detection from camera feed
- **Multiple Object Classes**: Detects 80 different object classes from COCO dataset
- **High Performance**: Optimized for real-time processing
- **Interactive Controls**: Save frames, adjust settings, and more
- **Cross-platform**: Works on Windows, macOS, and Linux
- **GPU Support**: Automatic CUDA detection and usage

## Tech Stack

- **Python 3.7+**
- **OpenCV**: Video capture and image processing
- **PyTorch**: Deep learning framework
- **Ultralytics YOLO**: Object detection model
- **NumPy**: Numerical computations

## Installation

### Prerequisites

- Python 3.7 or higher
- Webcam or camera device
- CUDA-compatible GPU (optional, for better performance)

### Quick Setup

1. **Clone or download the project files**

2. **Run the setup script**:
   ```bash
   python setup.py
   ```

   This will:
   - Install all required dependencies
   - Create necessary directories
   - Download YOLO model weights
   - Test camera availability

### Manual Installation

If you prefer manual installation:

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Create directories**:
   ```bash
   mkdir saves models logs
   ```

## Usage

### Basic Usage

Run the main application:
```bash
python main.py
```

### Controls

- **'q'**: Quit the application
- **'s'**: Save current frame with detections
- **'r'**: Reset detection (if implemented)

### Configuration

Edit `config.py` to customize:

- **Model**: Choose between different YOLO models (yolov5n, yolov5s, yolov5m, yolov5l, yolov5x)
- **Confidence Threshold**: Minimum confidence for detections (0.0-1.0)
- **Camera Settings**: Resolution, FPS, camera index
- **Display Settings**: Font size, colors, box thickness

## Project Structure

```
Real-time Object Detection/
├── main.py                 # Main application
├── object_detector.py      # YOLO detection class
├── camera_handler.py       # Camera management
├── config.py              # Configuration settings
├── utils.py               # Utility functions
├── setup.py               # Setup script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── saves/                # Saved detection images
├── models/               # Model files (auto-downloaded)
└── logs/                 # Detection logs
```

## Supported Object Classes

The system can detect 80 different object classes including:

**People & Animals**: person, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, bird

**Vehicles**: car, truck, bus, motorcycle, bicycle, airplane, train, boat

**Electronics**: cell phone, laptop, mouse, remote, keyboard, tv, microwave, oven, toaster

**Furniture**: chair, couch, bed, dining table, toilet

**Food**: banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake

**Other**: bottle, wine glass, cup, fork, knife, spoon, bowl, backpack, umbrella, handbag, tie, suitcase

## Performance Tips

1. **GPU Acceleration**: The system automatically uses CUDA if available
2. **Model Selection**: Use smaller models (yolov5n) for faster processing
3. **Resolution**: Lower camera resolution improves FPS
4. **Confidence Threshold**: Higher thresholds reduce false positives

## Troubleshooting

### Camera Issues
- Ensure camera is not being used by another application
- Try different camera indices (0, 1, 2, etc.)
- Check camera permissions

### Performance Issues
- Reduce camera resolution in `config.py`
- Use a smaller YOLO model (yolov5n instead of yolov5s)
- Close other applications to free up resources

### Installation Issues
- Update pip: `pip install --upgrade pip`
- Install PyTorch separately: `pip install torch torchvision`
- For CUDA support: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`

## Customization

### Adding New Classes
1. Modify `COCO_CLASSES` in `config.py`
2. Retrain or fine-tune the model with your custom dataset

### Changing Detection Logic
1. Modify `detect_objects()` method in `object_detector.py`
2. Add custom post-processing in `main.py`

### UI Customization
1. Modify display functions in `camera_handler.py`
2. Change colors and fonts in `config.py`

## Examples

### Traffic Surveillance
Perfect for monitoring traffic with detections of cars, trucks, buses, motorcycles, and people.

### Security Monitoring
Detect people, vehicles, and suspicious objects in real-time.

### Retail Analytics
Count people, detect shopping carts, and monitor customer behavior.

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the configuration options
3. Test with different camera settings
4. Check system requirements
