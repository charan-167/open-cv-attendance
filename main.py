import cv2
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import messagebox, ttk
import datetime
import time
import csv

class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("1100x700")
        self.root.configure(bg="#ecf0f1")

        self.create_directories()

        # Variables
        self.user_id_var = tk.StringVar()
        self.user_name_var = tk.StringVar()
        self.dept_var = tk.StringVar()
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        
        # Initialize attendance set
        self.attendance_set = set()

        # Load Haar Cascade
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except AttributeError:
             # Fallback if cv2.data is not available (older versions)
            self.face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
            
        if self.face_cascade.empty():
            messagebox.showwarning("Warning", "Haar Cascade XML not found in default path. Ensure 'haarcascade_frontalface_default.xml' is in the folder or opencv-data is installed.")

        self.setup_ui()

    def create_directories(self):
        directories = ['dataset', 'model', 'attendance']
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
        
        # Create student_details.csv if not exists
        if not os.path.exists("student_details.csv"):
            with open("student_details.csv", "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["ID", "Name", "Department"])

    def setup_ui(self):
        # Header
        header_frame = tk.Frame(self.root, bg="#2c3e50", height=80)
        header_frame.pack(fill=tk.X)
        title_lbl = tk.Label(header_frame, text="Smart Face Recognition Attendance System", font=("Segoe UI", 24, "bold"), bg="#2c3e50", fg="white")
        title_lbl.pack(pady=20)

        # Main Content
        main_content = tk.Frame(self.root, bg="#ecf0f1")
        main_content.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Left Panel: Registration
        left_panel = tk.LabelFrame(main_content, text="New User Registration", font=("Segoe UI", 12, "bold"), bg="white", fg="#2c3e50", padx=20, pady=20)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        tk.Label(left_panel, text="User ID (Numeric):", font=("Segoe UI", 10), bg="white").pack(anchor="w", pady=(10, 0))
        tk.Entry(left_panel, textvariable=self.user_id_var, font=("Segoe UI", 10)).pack(fill=tk.X, pady=(0, 10))

        tk.Label(left_panel, text="Full Name:", font=("Segoe UI", 10), bg="white").pack(anchor="w", pady=(10, 0))
        tk.Entry(left_panel, textvariable=self.user_name_var, font=("Segoe UI", 10)).pack(fill=tk.X, pady=(0, 10))

        tk.Label(left_panel, text="Department:", font=("Segoe UI", 10), bg="white").pack(anchor="w", pady=(10, 0))
        tk.Entry(left_panel, textvariable=self.dept_var, font=("Segoe UI", 10)).pack(fill=tk.X, pady=(0, 10))

        tk.Button(left_panel, text="1. Capture Face Images", command=self.capture_faces, font=("Segoe UI", 10, "bold"), bg="#3498db", fg="white", cursor="hand2").pack(fill=tk.X, pady=10)
        tk.Button(left_panel, text="2. Train Model", command=self.train_model, font=("Segoe UI", 10, "bold"), bg="#2980b9", fg="white", cursor="hand2").pack(fill=tk.X, pady=10)
        
        self.progress = ttk.Progressbar(left_panel, orient=tk.HORIZONTAL, length=100, mode='determinate')
        self.progress.pack(fill=tk.X, pady=20)

        # Right Panel: Attendance
        right_panel = tk.LabelFrame(main_content, text="Attendance Management", font=("Segoe UI", 12, "bold"), bg="white", fg="#2c3e50", padx=20, pady=20)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))

        tk.Label(right_panel, text="Instructions:", font=("Segoe UI", 10, "bold"), bg="white").pack(anchor="w", pady=(10, 5))
        tk.Label(right_panel, text="1. Ensure webcam is connected.\n2. Click 'Start Attendance' to launch camera.\n3. Press 'ESC' to stop the camera.\n4. View records in 'attendance' folder.", 
                 font=("Segoe UI", 10), bg="white", justify="left").pack(anchor="w", pady=(0, 20))

        tk.Button(right_panel, text="3. Start Attendance System", command=self.start_attendance, font=("Segoe UI", 12, "bold"), bg="#27ae60", fg="white", height=2, cursor="hand2").pack(fill=tk.X, pady=10)
        tk.Button(right_panel, text="4. Open Attendance Folder", command=self.open_attendance_folder, font=("Segoe UI", 10, "bold"), bg="#f39c12", fg="white", cursor="hand2").pack(fill=tk.X, pady=10)
        
        # Status Bar
        status_bar = tk.Label(self.root, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor="w", font=("Segoe UI", 9), bg="#bdc3c7", padx=10)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def capture_faces(self):
        user_id = self.user_id_var.get()
        user_name = self.user_name_var.get()
        dept = self.dept_var.get()

        if not user_id.isdigit():
            messagebox.showerror("Invalid Input", "User ID must be numeric.")
            return
        if user_name == "" or dept == "":
            messagebox.showerror("Invalid Input", "Name and Department are required.")
            return

        try:
            cam = cv2.VideoCapture(0)
            if not cam.isOpened():
                messagebox.showerror("Error", "Could not open webcam.")
                return

            self.status_var.set("Capturing Face Data...")
            count = 0
            
            while True:
                ret, img = cam.read()
                if not ret: break

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

                for (x, y, w, h) in faces:
                    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    count += 1
                    cv2.imwrite(f"dataset/User.{user_id}.{count}.jpg", gray[y:y+h, x:x+w])
                    cv2.imshow('Face Capture - Look at the Camera', img)

                if cv2.waitKey(100) & 0xFF == 27: # Press 'ESC'
                    break
                elif count >= 60: # Capture 60 images
                    break
                
                # Update progress
                self.progress['value'] = (count / 60) * 100
                self.root.update_idletasks()

            cam.release()
            cv2.destroyAllWindows()

            # Save details
            with open("student_details.csv", "a", newline='') as f:
                writer = csv.writer(f)
                writer.writerow([user_id, user_name, dept])

            self.status_var.set(f"Capture Complete. {count} images saved for {user_name}.")
            messagebox.showinfo("Success", "Face data captured successfully!")
            self.progress['value'] = 0

        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
            self.status_var.set("Error during capture.")

    def train_model(self):
        try:
            self.status_var.set("Training Model... This may take a few seconds.")
            self.root.update()
            
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            path = 'dataset'
            
            image_paths = [os.path.join(path, f) for f in os.listdir(path)]
            if not image_paths:
                messagebox.showwarning("Warning", "No dataset found. Capture faces first.")
                return

            faces = []
            ids = []

            for image_path in image_paths:
                try:
                    img_pil = Image.open(image_path).convert('L')
                    img_numpy = np.array(img_pil, 'uint8')
                    id = int(os.path.split(image_path)[-1].split(".")[1])
                    faces.append(img_numpy)
                    ids.append(id)
                except Exception as e:
                    pass
            
            recognizer.train(faces, np.array(ids))
            recognizer.write('model/trainer.yml')
            
            self.status_var.set("Model Trained Successfully.")
            messagebox.showinfo("Success", "Model trained successfully!")

        except Exception as e:
            messagebox.showerror("Error", f"Training Failed: {str(e)}")
            self.status_var.set("Error during training.")

    def start_attendance(self):
        trainer_path = 'model/trainer.yml'
        if not os.path.exists(trainer_path):
            messagebox.showerror("Error", "Trainer model not found. Please train the model first.")
            return

        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read(trainer_path)
            
            # Load names from CSV
            names = {}
            if os.path.exists("student_details.csv"):
                with open("student_details.csv", "r") as f:
                    reader = csv.reader(f)
                    next(reader, None) # Skip header
                    for row in reader:
                        if len(row) >= 2:
                            names[int(row[0])] = row[1]
            
            # Load today's attendance into memory
            self.load_today_attendance()

            cam = cv2.VideoCapture(0)
            if not cam.isOpened():
                messagebox.showerror("Error", "Could not open webcam.")
                return

            font = cv2.FONT_HERSHEY_SIMPLEX
            minW = 0.1 * cam.get(3)
            minH = 0.1 * cam.get(4)

            self.status_var.set("Attendance System Running... Press 'ESC' to stop.")

            while True:
                ret, img = cam.read()
                if not ret: break

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(int(minW), int(minH)))

                for (x, y, w, h) in faces:
                    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

                    # Confidence: 0 is perfect match.
                    if confidence < 100:
                        name = names.get(id, "Unknown")
                        conf_text = f"  {round(100 - confidence)}%"
                        self.mark_attendance(id, name)
                    else:
                        name = "Unknown"
                        conf_text = f"  {round(100 - confidence)}%"
                    
                    cv2.putText(img, str(name), (x+5, y-5), font, 1, (255, 255, 255), 2)
                    cv2.putText(img, str(conf_text), (x+5, y+h-5), font, 1, (255, 255, 0), 1)

                cv2.imshow('Attendance System', img)

                if cv2.waitKey(10) & 0xFF == 27: 
                    break

            cam.release()
            cv2.destroyAllWindows()
            self.status_var.set("Attendance Stopped.")

        except Exception as e:
            messagebox.showerror("Error", f"Error: {str(e)}")

    def load_today_attendance(self):
        self.attendance_set = set()
        now = datetime.datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        file_path = f"attendance/{date_str}.csv"
        
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path)
                if not df.empty and 'ID' in df.columns:
                    self.attendance_set = set(df['ID'].astype(str).values)
            except Exception:
                pass

    def mark_attendance(self, id, name):
        if name == "Unknown": return

        # Check in memory cache
        if str(id) in self.attendance_set:
            return

        now = datetime.datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        file_path = f"attendance/{date_str}.csv"
        
        # Create file if not exists
        if not os.path.exists(file_path):
            with open(file_path, "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["ID", "Name", "Date", "Time"])

        # Append attendance
        with open(file_path, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([id, name, date_str, time_str])
            
        self.attendance_set.add(str(id))
        print(f"Attendance marked for {name} (ID: {id})")

    def open_attendance_folder(self):
        os.startfile("attendance")

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.mainloop()

