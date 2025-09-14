import cv2
import numpy as np

class Video:
    def __init__(self):
        self.dirname = ""
        self.cap = None

    def start(self):
        if not self.dirname:
            return
        self.cap = cv2.VideoCapture(self.dirname)
        self.valid = self.cap.isOpened()

    def get_frame(self):
        if self.valid and self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.resize(frame, (640, 480))
                return frame
        return None

    def stop(self):
        if self.cap:
            self.cap.release()
            self.cap = None