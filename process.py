import cv2
import numpy as np
import time
from face_utilities import FaceUtilities
from signal_processing import SignalProcessor

class Process:
    def __init__(self):
        self.frame_in = np.zeros((480, 640, 3), np.uint8)
        self.roi_frame = np.zeros((200, 200, 3), np.uint8)
        self.frame_out = np.zeros((480, 640, 3), np.uint8)
        self.signal = np.zeros(100)
        self.fft_freqs = np.zeros(51)
        self.fft_power = np.zeros(51)
        self.bpm = 0
        self.fps = 0
        self.buffer_size = 100
        self.times = []
        self.green_buffer = []
        self.t0 = time.time()
        self.face_utils = FaceUtilities()
        self.signal_proc = SignalProcessor()

    def reset(self):
        self.frame_in = np.zeros((480, 640, 3), np.uint8)
        self.roi_frame = np.zeros((200, 200, 3), np.uint8)
        self.frame_out = np.zeros((480, 640, 3), np.uint8)
        self.signal = np.zeros(100)
        self.fft_freqs = np.zeros(51)
        self.fft_power = np.zeros(51)
        self.bpm = 0
        self.fps = 0
        self.times = []
        self.green_buffer = []
        self.t0 = time.time()

    def run(self):
        frame = self.frame_in
        self.frame_out = frame.copy()

        # Detect face and extract ROIs
        face_data = self.face_utils.process_frame(frame)
        if face_data is None:
            return False

        face_rect, aligned_face, landmarks = face_data
        self.roi_frame = aligned_face

        # Draw face bounding box
        x, y, w, h = face_rect
        cv2.rectangle(self.frame_out, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Extract ROIs and mark them
        rois = self.face_utils.extract_rois(aligned_face, landmarks)
        for roi in rois:
            x, y, w, h = roi['rect']
            cv2.rectangle(self.roi_frame, (x, y), (x + w, y + h), (0, 255, 0), 1)

        # Extract green channel signal
        green_val = self.signal_proc.extract_green(rois)
        self.green_buffer.append(green_val)
        self.times.append(time.time() - self.t0)

        # Maintain fixed-size buffer
        if len(self.green_buffer) > self.buffer_size:
            self.green_buffer = self.green_buffer[-self.buffer_size:]
            self.times = self.times[-self.buffer_size:]

        # Process signal if buffer is full
        if len(self.green_buffer) == self.buffer_size:
            self.fps = self.buffer_size / (self.times[-1] - self.times[0])
            processed_signal = self.signal_proc.preprocess(np.array(self.green_buffer), self.times)
            self.fft_power, self.fft_freqs = self.signal_proc.compute_fft(processed_signal, self.fps)
            self.bpm = self.fft_freqs[np.argmax(self.fft_power)]
            self.signal = processed_signal * 5  # Amplify for visualization

        return True