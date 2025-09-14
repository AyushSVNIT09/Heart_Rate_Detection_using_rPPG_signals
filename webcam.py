import cv2
import numpy as np

class Webcam:
    def __init__(self):
        self.dirname = ""
        self.cap = None

    def start(self):
        self.cap = cv2.VideoCapture(0)
        self.valid = self.cap.isOpened()

    def get_frame(self):
        if self.valid and self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.resize(frame, (640, 480))
                frame = cv2.flip(frame, 1)
                return frame
        return np.zeros((480, 640, 3), np.uint8)

    def stop(self):
        if self.cap:
            self.cap.release()
            self.cap = None