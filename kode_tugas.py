import cv2
import os
import numpy as np

# Direktori input/output
input_dir = "dataset/"
output_base = "hasil/"

# Buat folder output
folders = ["grayscale", "median", "hist_equalization", "sobel", "canny"]
for f in folders:
    os.makedirs(os.path.join(output_base, f), exist_ok=True)

# Loop semua gambar
for filename in os.listdir(input_dir):
    if filename.lower().endswith((".jpg", ".png", ".jpeg")):

        img_path = os.path.join(input_dir, filename)
        img = cv2.imread(img_path)

        # 1. Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(os.path.join(output_base, "grayscale", filename), gray)

        # 2. Median filter
        median = cv2.medianBlur(gray, 5)
        cv2.imwrite(os.path.join(output_base, "median", filename), median)

        # 3. Histogram Equalization
        hist_eq = cv2.equalizeHist(gray)
        cv2.imwrite(os.path.join(output_base, "hist_equalization", filename), hist_eq)

        # 4. Sobel edge detection
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel = cv2.magnitude(sobel_x, sobel_y)
        sobel = cv2.convertScaleAbs(sobel)
        cv2.imwrite(os.path.join(output_base, "sobel", filename), sobel)

        # 5. Canny Edge Detection
        canny = cv2.Canny(gray, 100, 200)
        cv2.imwrite(os.path.join(output_base, "canny", filename), canny)

print("Selesai! Semua gambar telah diproses.")
