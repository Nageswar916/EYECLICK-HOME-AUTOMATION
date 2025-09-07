#!/usr/bin/env python3

import cv2
import time
import sys

def benchmark(num_times):
    """
    Call face_cascade.detectMultiScale 'num_times' number of times 
    and return the execution time.
    """
    start = time.clock_gettime(time.CLOCK_REALTIME)
    # Load the cascade
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

    # Read the input image
    img = cv2.imread('test.jpg')
    if img is None:
        print("Error: Could not read the image 'test.jpg'. Please check the file path.")
        sys.exit(1)

    # Convert into grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Overhead time just to set things up
    overhead_time = time.clock_gettime(time.CLOCK_REALTIME) - start

    start = time.clock_gettime(time.CLOCK_REALTIME)
    # Detect faces
    for i in range(num_times): 
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        print(f"Detection {i + 1}: Detected {len(faces)} faces.")

    face_detect_time = time.clock_gettime(time.CLOCK_REALTIME) - start

    return (overhead_time, face_detect_time)

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python benchmark.py <num_times>")
        sys.exit(1)

    try:
        num_times = int(sys.argv[1])
    except ValueError:
        print("Please provide a valid integer for num_times.")
        sys.exit(1)

    (overhead_time, face_detect_time) = benchmark(num_times)
    print("Overhead time to load classifier and image -> %f seconds" % overhead_time)
    print("Time to do %d face detections -> %f seconds" % (num_times, face_detect_time))