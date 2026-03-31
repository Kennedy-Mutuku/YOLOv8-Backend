# AI-Based Gun Detection System - Backend

A high-performance FastAPI backend for the AI Gun Detection system, powered by YOLOv8.

## Features
- **Real-time Inference**: Fast object detection using YOLOv8 models.
- **FastAPI Framework**: Efficient and robust API endpoints.
- **Video Stream Processing**: Capability to process surveillance feeds.
- **Detection Logging**: Organized results and metrics for security analysis.

## Tech Stack
- Python 3.9+
- FastAPI
- OpenCV
- Ultralytics (YOLOv8)
- Uvicorn (ASGI Server)

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/Kennedy-Mutuku/YOLOv8-Backend.git
   ```
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the server:
   ```bash
   python main.py
   ```

## License
MIT
