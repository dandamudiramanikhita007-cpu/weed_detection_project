"""
model_loader.py

This module handles loading the YOLO deep learning model.
It includes error handling for cases where the model file is missing.
"""

import os
from ultralytics import YOLO


def load_model(model_path):
    """
    Load a YOLO model from the specified path.

    Args:
        model_path (str): Path to the trained model file (.pt)

    Returns:
        YOLO model object if successful, None if model file not found
    """
    # Check if model file exists
    if not os.path.exists(model_path):
        return None

    try:
        # Load the YOLO model
        model = YOLO(model_path)
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def check_model_exists(model_path):
    """
    Check if the trained model file exists at the given path.

    Args:
        model_path (str): Path to the model file

    Returns:
        bool: True if model exists, False otherwise
    """
    return os.path.exists(model_path)