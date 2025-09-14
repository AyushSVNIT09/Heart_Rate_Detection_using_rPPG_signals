import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QComboBox, QLabel, QFileDialog, QStatusBar
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import QTimer
import pyqtgraph as pg
from webcam import Webcam
from video import Video
from process import Process

class GUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.init_ui()
        self.webcam = Webcam()
        self.video = Video()
        self.input = self.webcam
        self.process = Process()
        self.status = False
        self.dirname = ""

    def init_ui(self):
        font = QFont()
        font.setPointSize(14)

        # Input selection combo box
        self.cbb_input = QComboBox(self)
        self.cbb_input.addItems(["Webcam", "Video"])
        self.cbb_input.setFixedSize(200, 50)
        self.cbb_input.move(20, 520)
        self.cbb_input.setFont(font)
        self.cbb_input.activated.connect(self.select_input)

        # Start/Stop button
        self.btn_start = QPushButton("Start", self)
        self.btn_start.setFixedSize(200, 50)
        self.btn_start.move(230, 520)
        self.btn_start.setFont(font)
        self.btn_start.clicked.connect(self.toggle_run)

        # Open video file button
        self.btn_open = QPushButton("Open Video", self)
        self.btn_open.setFixedSize(200, 50)
        self.btn_open.move(440, 520)
        self.btn_open.setFont(font)
        self.btn_open.clicked.connect(self.open_file_dialog)
        self.btn_open.setEnabled(False)

        # Video display
        self.lbl_display = QLabel(self)
        self.lbl_display.setGeometry(10, 10, 640, 480)
        self.lbl_display.setStyleSheet("background-color: #000000")

        # ROI display
        self.lbl_roi = QLabel(self)
        self.lbl_roi.setGeometry(660, 10, 200, 200)
        self.lbl_roi.setStyleSheet("background-color: #000000")

        # Heart rate label
        self.lbl_hr = QLabel("Heart Rate: 0.00 bpm", self)
        self.lbl_hr.setGeometry(660, 220, 300, 40)
        self.lbl_hr.setFont(font)

        # Signal plot (time-domain, ECG-like)
        self.signal_plot = pg.PlotWidget(self)
        self.signal_plot.setGeometry(660, 270, 480, 192)
        self.signal_plot.setLabel('bottom', "Time (s)")
        self.signal_plot.setLabel('left', "Signal")
        self.signal_plot.setBackground('w')

        # FFT plot (frequency-domain)
        self.fft_plot = pg.PlotWidget(self)
        self.fft_plot.setGeometry(660, 472, 480, 192)
        self.fft_plot.setLabel('bottom', "Frequency (bpm)")
        self.fft_plot.setLabel('left', "Power")
        self.fft_plot.setBackground('w')

        # Status bar
        self.status_bar = QStatusBar()
        self.status_bar.setFont(font)
        self.setStatusBar(self.status_bar)

        # Timer for real-time updates
        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(50)  # Update every 50ms

        # Window setup
        self.setGeometry(100, 100, 1160, 700)
        self.setWindowTitle("Heart Rate Monitor")
        self.show()

    def select_input(self):
        self.reset()
        if self.cbb_input.currentText() == "Webcam":
            self.input = self.webcam
            self.btn_open.setEnabled(False)
            self.status_bar.showMessage("Input: Webcam", 5000)
        else:
            self.input = self.video
            self.btn_open.setEnabled(True)
            self.status_bar.showMessage("Input: Video", 5000)

    def open_file_dialog(self):
        self.dirname, _ = QFileDialog.getOpenFileName(self, "Open Video File")
        if self.dirname:
            self.status_bar.showMessage(f"Selected: {self.dirname}", 5000)

    def toggle_run(self):
        if not self.status:
            if self.input == self.video and not self.dirname:
                self.status_bar.showMessage("Please select a video file", 5000)
                return
            self.input.dirname = self.dirname
            self.input.start()
            self.status = True
            self.btn_start.setText("Stop")
            self.cbb_input.setEnabled(False)
            self.btn_open.setEnabled(False)
        else:
            self.input.stop()
            self.status = False
            self.btn_start.setText("Start")
            self.cbb_input.setEnabled(True)
            self.btn_open.setEnabled(self.input == self.video)
            self.reset()

    def reset(self):
        self.process.reset()
        self.lbl_display.clear()
        self.lbl_roi.clear()
        self.lbl_hr.setText("Heart Rate: 0.00 bpm")
        self.signal_plot.clear()
        self.fft_plot.clear()

    def update(self):
        if not self.status:
            return

        frame = self.input.get_frame()
        if frame is None:
            self.toggle_run()
            return

        self.process.frame_in = frame
        success = self.process.run()

        if success:
            frame_out = self.process.frame_out
            roi_frame = self.process.roi_frame
            bpm = self.process.bpm
            signal_data = self.process.signal
            fft_freqs = self.process.fft_freqs
            fft_power = self.process.fft_power

            # Update main display
            frame_out = cv2.cvtColor(frame_out, cv2.COLOR_RGB2BGR)
            h, w = frame_out.shape[:2]
            qimg = QImage(frame_out.data, w, h, w * 3, QImage.Format_RGB888)
            self.lbl_display.setPixmap(QPixmap.fromImage(qimg))

            # Update ROI display
            roi_frame = cv2.cvtColor(roi_frame, cv2.COLOR_RGB2BGR)
            h, w = roi_frame.shape[:2]
            qimg_roi = QImage(roi_frame.data, w, h, w * 3, QImage.Format_RGB888)
            self.lbl_roi.setPixmap(QPixmap.fromImage(qimg_roi))

            # Update heart rate
            self.lbl_hr.setText(f"Heart Rate: {bpm:.2f} bpm")

            # Update signal plot (ECG-like)
            self.signal_plot.clear()
            self.signal_plot.plot(signal_data, pen='g')

            # Update FFT plot
            self.fft_plot.clear()
            self.fft_plot.plot(fft_freqs, fft_power, pen='b')

    def closeEvent(self, event):
        self.input.stop()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    gui = GUI()
    sys.exit(app.exec_())