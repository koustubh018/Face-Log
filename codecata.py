import cv2
import face_recognition
import numpy as np
import csv
from datetime import datetime
import pickle
import os

# --- Configuration ---
ENCODINGS_PATH = "known_face_encodings.pkl"
ATTENDANCE_CSV_PATH = "attendance.csv"
CAMERA_INDEX = 0 # 0 for default camera, change if you have multiple cameras

def load_known_faces():
    """Loads known face encodings and names from a pickle file."""
    if os.path.exists(ENCODINGS_PATH):
        with open(ENCODINGS_PATH, 'rb') as f:
            data = pickle.load(f)
            return data['encodings'], data['names']
    else:
        print(f"Error: Encoding file '{ENCODINGS_PATH}' not found. Please run encode_faces.py first.")
        return [], []

def mark_attendance(name):
    """Marks attendance for a recognized student in the CSV file."""
    now = datetime.now()
    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    # Create file and header if it doesn't exist
    if not os.path.exists(ATTENDANCE_CSV_PATH):
        with open(ATTENDANCE_CSV_PATH, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Name', 'Date', 'Time'])

    # Check if student was already marked today
    with open(ATTENDANCE_CSV_PATH, 'r+', newline='') as f:
        reader = csv.reader(f)
        name_list = [row[0] for row in reader if row and row[1] == current_date]
        if name not in name_list:
            f.seek(0, os.SEEK_END) # Go to the end of the file
            writer = csv.writer(f)
            writer.writerow([name, current_date, current_time])
            print(f"Attendance marked for {name} at {current_time}")

def main():
    """Main function to run the face recognition attendance system."""
    print("Loading known faces...")
    known_face_encodings, known_face_names = load_known_faces()

    if not known_face_encodings:
        return # Exit if no encodings are loaded

    video_capture = cv2.VideoCapture(CAMERA_INDEX)
    if not video_capture.isOpened():
        print(f"Error: Could not open camera at index {CAMERA_INDEX}.")
        return

    print("Starting video stream. Press 'q' to quit.")

    while True:
        # Grab a single frame of video
        ret, frame = video_capture.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
        rgb_small_frame = small_frame[:, :, ::-1]

        # Find all the faces and face encodings in the current frame of video
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            # See if the face is a match for the known face(s)
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            # Use the known face with the smallest distance to the new face
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
                mark_attendance(name)

            face_names.append(name)

        # Display the results
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Scale back up face locations since the frame we detected in was scaled to 1/4 size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw a box around the face
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

            # Draw a label with a name below the face
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        # Display the resulting image
        cv2.imshow('Automated Attendance System', frame)

        # Hit 'q' on the keyboard to quit!
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release handle to the webcam
    video_capture.release()
    cv2.destroyAllWindows()
    print("System shut down.")

if __name__ == "__main__":
    main()
