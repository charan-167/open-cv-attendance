# Face Recognition Attendance System

This is a complete Face Recognition-Based Automatic Attendance System built with Python, OpenCV, and Tkinter.

## Features
- **Register New Users**: Capture face data via webcam.
- **Train Model**: Train the LBPH Face Recognizer on captured data.
- **Mark Attendance**: Recognize faces in real-time and mark attendance in a CSV file.
- **View Attendance**: Open the folder containing attendance logs.

## Prerequisites
- Python 3.x
- Webcam
- Dependencies: `opencv-python`, `opencv-contrib-python`, `numpy`, `pandas`, `Pillow`, `tkinter` (usually included with Python)

## Installation

1.  Navigate to the project directory:
    ```bash
    cd "c:/Users/kolas/OneDrive/Documents/AUTOMATIC ATTENDANCE"
    ```

2.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  Run the application:
    ```bash
    python main.py
    ```

2.  **To Register a New User:**
    - Enter User ID (must be numeric), Name, and Department.
    - Click **Capture Face Images**. Look at the webcam. It will take ~60 photos.
    - Once capture is complete, click **Train Model**.

3.  **To Mark Attendance:**
    - Click **Start Attendance System**.
    - The webcam will open. Detected faces will be recognized.
    - If recognized, the name and confidence score will be displayed.
    - Attendance is automatically saved to `attendance/YYYY-MM-DD.csv`.
    - Press **ESC** key to stop the webcam.

## Troubleshooting
- **Haar Cascade Error**: If you see an error about `haarcascade_frontalface_default.xml`, ensure `opencv-python` and `opencv-contrib-python` are installed correctly. The code attempts to load it from `cv2.data.haarcascades`.
- **Webcam Error**: Ensure no other application is using the webcam.
