# YOLOv8 Object Detection API

This project provides a simple FastAPI web API and an offline inference script for detecting **person**, **car**, and **truck/lorry** in images, using the YOLOv8 pretrained model.

## Features

- Detects `person`, `car`, and `truck` in images
- Draws bounding boxes and confidence scores on output images
- REST API endpoint (`/detect`) for image uploading and receiving detections as JSON

## Project Structure
yolov8_object_detection/
├── app.py # FastAPI API
├── inference.py # Offline detection + image annotation
├── requirements.txt # Python dependencies
├── test_images/ # Add your test images here
├── outputs/ # Output images with detections will be saved here
├── README.md # This file

## Installation

1. Clone this repo or download the folder.
2. (Recommended) Create and activate a virtual environment:
    ```bash
    python -m venv venv
    # On Windows
    venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```
3. Install all dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Offline Inference

Detects and draws boxes for all persons, cars, and trucks in all images in `test_images/` directory.

```bash

Running the FastAPI Server
bash
# Activate your virtual environment if not already
python -m uvicorn app:app --reload
The API will be available at: http://127.0.0.1:8000/docs

API Usage
Endpoint: POST /detect
Payload: Image file (file)
Response: JSON list of detections with class_name, confidence, bbox.
Sample curl request:
bash
curl -X POST "http://127.0.0.1:8000/detect" -F "file=@test_images/test1.jpg"
python inference.py
# Output annotated images will appear in outputs/
