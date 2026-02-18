import cv2
import numpy as np
from sklearn.cluster import KMeans

def analyze_skin_tone(image_path):
    # Load the "Classic" Face Detector (Haar Cascade)
    # This is built-in to OpenCV, so it works on all Python versions.
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Load Image
    image = cv2.imread(image_path)
    if image is None:
        return "Error: Could not find image. Is it named 'test_selfie.jpg'?"

    # Convert to RGB (for color analysis) and Gray (for face detection)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect Face
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) == 0:
        return "Error: No face detected. Try a clearer photo."

    # Get Face Coordinates (Take the first face found)
    (x, y, w, h) = faces[0]

    # Crop to Cheek Area (Center of face)
    # We go slightly higher and centered to avoid beards or shadows
    face_img = image_rgb[y:y+h, x:x+w]
    cy, cx = face_img.shape[0] // 2, face_img.shape[1] // 2
    sample = int(face_img.shape[0] * 0.1) # 10% sample size
    
    cheek_region = face_img[cy-sample:cy+sample, cx-sample:cx+sample]
    
    if cheek_region.size == 0:
        return "Error: Face too small."

    # Calculate Dominant Color
    pixels = cheek_region.reshape(-1, 3)
    kmeans = KMeans(n_clusters=1, n_init=10)
    kmeans.fit(pixels)
    r, g, b = kmeans.cluster_centers_[0]

    # --- THE LOGIC ---
    # 1. Determine Undertone (Cool vs Warm)
    # Green vs Blue bias is the standard digital test
    if b > g: 
        undertone = "COOL"
    else:
        undertone = "WARM"

    # 2. Determine Season
    # Simple brightness check (0 = black, 255 = white)
    brightness = (r + g + b) / 3
    
    if undertone == "COOL":
        season = "WINTER" if brightness < 120 else "SUMMER"
    else:
        season = "AUTUMN" if brightness < 120 else "SPRING"

    return f"\nRESULT:\nUndertone: {undertone}\nSeason:    {season}\n"

# Only run this if we are testing the file directly
if __name__ == "__main__":
    print(analyze_skin_tone("test_selfie.jpg.jpeg"))