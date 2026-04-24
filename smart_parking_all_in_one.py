import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import cv2
import numpy as np
import time
import argparse
import csv
from datetime import datetime
import easyocr
import torch

# ==========================================
# 1. DATABASE MODULE
# ==========================================
class ParkingDatabase:
    def __init__(self, db_path="parking_logs.csv"):
        self.db_path = db_path
        self._initialize_db()
        
    def _initialize_db(self):
        """Create the CSV file with headers if it doesn't exist."""
        if not os.path.exists(self.db_path):
            with open(self.db_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["Plate", "EntryTime", "ExitTime", "DurationMinutes"])
                
    def log_entry(self, plate, entry_time=None):
        """Logs a vehicle entry."""
        if entry_time is None:
            entry_time = datetime.now()
            
        if self.is_currently_parked(plate):
            return False 
            
        with open(self.db_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([plate, entry_time.isoformat(), "", ""])
        return True
        
    def log_exit(self, plate, exit_time=None):
        """Logs a vehicle exit and calculates duration."""
        if exit_time is None:
            exit_time = datetime.now()
            
        logs = self.get_all_logs()
        updated = False
        
        with open(self.db_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Plate", "EntryTime", "ExitTime", "DurationMinutes"])
            
            for row in logs:
                if row['Plate'] == plate and not row['ExitTime']:
                    entry_dt = datetime.fromisoformat(row['EntryTime'])
                    duration = (exit_time - entry_dt).total_seconds() / 60.0
                    writer.writerow([row['Plate'], row['EntryTime'], exit_time.isoformat(), f"{duration:.2f}"])
                    updated = True
                else:
                    writer.writerow([row['Plate'], row['EntryTime'], row['ExitTime'], row.get('DurationMinutes', '')])
                    
        return updated

    def get_all_logs(self):
        """Returns all logs as a list of dictionaries."""
        logs = []
        if os.path.exists(self.db_path):
            with open(self.db_path, mode='r') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    logs.append(row)
        return logs
        
    def is_currently_parked(self, plate):
        """Checks if a vehicle is currently parked."""
        logs = self.get_all_logs()
        for row in reversed(logs):
            if row['Plate'] == plate:
                if not row['ExitTime']:
                    return True
                else:
                    return False
        return False

    def get_currently_parked(self):
        """Returns a list of currently parked plates."""
        logs = self.get_all_logs()
        parked = []
        for row in logs:
            if not row['ExitTime']:
                parked.append(row['Plate'])
        return list(set(parked))


# ==========================================
# 2. ANALYTICS MODULE
# ==========================================
class ParkingAnalytics:
    def __init__(self, db_path="parking_logs.csv", duplicate_threshold_sec=30, cer_threshold=0.2):
        self.db = ParkingDatabase(db_path)
        self.duplicate_threshold = duplicate_threshold_sec
        self.cer_threshold = cer_threshold
        self.last_seen = {}
        
    def _calculate_cer(self, ref, hyp):
        """Calculates Character Error Rate (CER) using Levenshtein distance."""
        n, m = len(ref), len(hyp)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1): dp[i][0] = i
        for j in range(m + 1): dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if ref[i - 1] == hyp[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
        return dp[n][m] / float(n) if n > 0 else 1.0

    def _find_matching_plate(self, detected_plate):
        """Finds if a highly similar plate is already tracked."""
        detected_clean = detected_plate.replace(" ", "").upper()
        if not detected_clean:
            return None
            
        for known_plate in self.last_seen.keys():
            known_clean = known_plate.replace(" ", "").upper()
            cer = self._calculate_cer(known_clean, detected_clean)
            if cer <= self.cer_threshold:
                return known_plate
        return detected_plate

    def process_detection(self, plate_text):
        """Processes a recognized plate text from a frame."""
        if len(plate_text) < 4:
            return "NOISE", plate_text
            
        current_time = time.time()
        canonical_plate = self._find_matching_plate(plate_text)
        
        if canonical_plate in self.last_seen:
            time_since_last = current_time - self.last_seen[canonical_plate]
            if time_since_last < self.duplicate_threshold:
                self.last_seen[canonical_plate] = current_time
                return "DUPLICATE", canonical_plate
                
        self.last_seen[canonical_plate] = current_time
        
        if self.db.is_currently_parked(canonical_plate):
            self.db.log_exit(canonical_plate)
            return "EXIT", canonical_plate
        else:
            self.db.log_entry(canonical_plate)
            return "ENTRY", canonical_plate

    def get_current_occupancy_count(self):
        """Returns the number of vehicles currently parked."""
        return len(self.db.get_currently_parked())


# ==========================================
# 3. PREPROCESSING & SEGMENTATION MODULES
# ==========================================
def apply_gamma_correction(image, gamma=1.0):
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def enhance_brightness_clahe(image):
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)

def preprocess_night_image(image, gamma=0.5, noise_method='median'):
    gamma_corrected = apply_gamma_correction(image, gamma=gamma)
    enhanced = enhance_brightness_clahe(gamma_corrected)
    denoised = cv2.medianBlur(enhanced, 3)
    if len(denoised.shape) == 3:
        gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    else:
        gray = denoised
    return gray, denoised

def edge_based_segmentation(gray_image):
    bfilter = cv2.bilateralFilter(gray_image, 11, 17, 17) 
    return cv2.Canny(bfilter, 30, 200)

def find_plate_contours(edged_image):
    contours, _ = cv2.findContours(edged_image.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.018 * peri, True)
        if len(approx) == 4:
            return approx
    return None

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def perspective_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))


# ==========================================
# 4. OCR SETUP
# ==========================================
print("Loading OCR Model... (This happens only once now)")
# INITIALIZE OCR GLOBALLY TO PREVENT RELOADING ON EVERY FRAME
gpu_available = torch.cuda.is_available() or torch.backends.mps.is_available()
reader = easyocr.Reader(['en'], gpu=gpu_available)

def recognize_plate_easyocr(plate_image):
    results = reader.readtext(plate_image)
    text = ""
    for (bbox, text_res, prob) in results:
        text += text_res + " "
    return text.strip()


# ==========================================
# 5. MAIN PIPELINE
# ==========================================
def process_frame(frame, analytics_module):
    original_frame = frame.copy()
    gray, _ = preprocess_night_image(frame, gamma=0.5, noise_method='median')
    edged = edge_based_segmentation(gray)
    plate_contour = find_plate_contours(edged)
    
    if plate_contour is not None:
        cv2.drawContours(frame, [plate_contour], -1, (0, 255, 0), 3)
        pts = plate_contour.reshape(4, 2)
        warped_plate = perspective_transform(gray, pts)
        
        recognized_text = recognize_plate_easyocr(warped_plate)
        
        if recognized_text:
            action, canonical_plate = analytics_module.process_detection(recognized_text)
            
            cv2.putText(frame, f"Plate: {canonical_plate}", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if action != "DUPLICATE" and action != "NOISE":
                color = (0, 255, 0) if action == "ENTRY" else (0, 0, 255)
                cv2.putText(frame, f"Action: {action}", (50, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                            
            try:
                plate_bgr = cv2.cvtColor(warped_plate, cv2.COLOR_GRAY2BGR)
                h, w = plate_bgr.shape[:2]
                frame[10:10+h, -w-10:-10] = plate_bgr
            except Exception as e:
                pass
                
    occupancy = analytics_module.get_current_occupancy_count()
    cv2.putText(frame, f"Occupancy: {occupancy}", (50, 130), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                
    return frame

def main():
    parser = argparse.ArgumentParser(description="Smart Parking System")
    parser.add_argument('--input', type=str, default='mock_video.mp4', help="Path to video file or '0' for webcam")
    args = parser.parse_args()
    
    analytics = ParkingAnalytics(db_path="parking_logs.csv", duplicate_threshold_sec=5)
    source = 0 if args.input == '0' else args.input
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        return
        
    print(f"Starting Smart Parking System with source: {source}")
    print("Press 'q' to quit.")
    
    frame_skip = 5 
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video stream or error reading frame.")
            if args.input != '0':
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
            
        frame_count += 1
        frame = cv2.resize(frame, (800, 600))
        
        if frame_count % frame_skip == 0:
            annotated_frame = process_frame(frame.copy(), analytics)
            cv2.imshow('Smart Parking System', annotated_frame)
            
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
