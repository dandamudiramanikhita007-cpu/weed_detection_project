"""
detector.py

This module handles running weed detection on images using the YOLO model
and drawing bounding boxes around detected weeds using OpenCV.
"""

import cv2
import numpy as np
from PIL import Image


def detect_weeds(model, image, confidence_threshold=0.25):
    """
    Run weed detection on an image using the YOLO model.

    Args:
        model: Loaded YOLO model object
        image: PIL Image object or numpy array
        confidence_threshold (float): Minimum confidence score for detection (0.0 to 1.0)

    Returns:
        tuple: (processed_image, detections_list)
            - processed_image: numpy array with bounding boxes drawn
            - detections_list: list of dicts with detection info
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image_array = np.array(image)
        # Convert RGB to BGR for OpenCV
        image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    else:
        image_array = image

    # Store original image dimensions
    original_image = image_array.copy()

    # Run YOLO detection
    results = model(image_array, conf=confidence_threshold, verbose=False)

    detections = []

    # Process results (YOLOv8 returns a list of results, one per image)
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # Get confidence score
                confidence = float(box.conf[0].cpu().numpy())

                # Get class ID and name
                class_id = int(box.cls[0].cpu().numpy())
                class_name = model.names[class_id]

                # Store detection info
                detection = {
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                }
                detections.append(detection)

                # Draw bounding box on image
                # Color: green for weeds
                color = (0, 255, 0)  # BGR format - green
                thickness = 3
                cv2.rectangle(original_image, (x1, y1), (x2, y2), color, thickness)

                # Draw label with confidence
                label = f"{class_name} {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(
                    original_image,
                    (x1, y1 - label_size[1] - 10),
                    (x1 + label_size[0], y1),
                    color,
                    -1,
                )
                cv2.putText(
                    original_image,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

    # Convert back to RGB for display (Streamlit uses RGB)
    processed_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

    return processed_image, detections


def convert_to_pil(image_array):
    """
    Convert a numpy array image to PIL Image format.

    Args:
        image_array: numpy array (RGB format)

    Returns:
        PIL Image object
    """
    return Image.fromarray(image_array)