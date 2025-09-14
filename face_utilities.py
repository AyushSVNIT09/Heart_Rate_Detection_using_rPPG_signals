import cv2
import numpy as np
import mediapipe as mp

class FaceUtilities:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
        self.forehead_landmarks = [107, 66, 69, 109, 10, 338, 299, 296, 336, 9]
        self.left_cheek_landmarks = [118, 119, 100, 126, 209, 49, 129, 203, 205, 50]
        self.right_cheek_landmarks = [347, 348, 329, 355, 429, 279, 358, 423, 425, 280]

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]
        landmark_points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        # Bounding box around face
        x_coords, y_coords = zip(*landmark_points)
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        face_rect = (x_min, y_min, x_max - x_min, y_max - y_min)

        # Align face (simplified, crop and resize)
        aligned_face = cv2.resize(frame[y_min:y_max, x_min:x_max], (200, 200))
        scale_x, scale_y = 200 / (x_max - x_min), 200 / (y_max - y_min)
        aligned_landmarks = [(int((x - x_min) * scale_x), int((y - y_min) * scale_y)) for x, y in landmark_points]

        return face_rect, aligned_face, aligned_landmarks

    def extract_rois(self, aligned_face, landmarks):
        rois = []
        landmark_sets = [
            ('Forehead', self.forehead_landmarks),
            ('Left Cheek', self.left_cheek_landmarks),
            ('Right Cheek', self.right_cheek_landmarks)
        ]

        for name, indices in landmark_sets:
            points = [landmarks[i] for i in indices]
            x_coords, y_coords = zip(*points)
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(200, x_max), min(200, y_max)
            if x_max > x_min and y_max > y_min:
                roi = aligned_face[y_min:y_max, x_min:x_max]
                rois.append({'name': name, 'image': roi, 'rect': (x_min, y_min, x_max - x_min, y_max - y_min)})
        return rois