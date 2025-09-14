# Heart Rate Detection Using rPPG Signals

**Author:** Ayush Raj

---

## 📋 Project Overview
This project implements a non-contact heart rate detection system using remote Photoplethysmography (rPPG) signals. It leverages computer vision and signal processing techniques to extract heart rate from facial videos, making it suitable for health monitoring applications without physical sensors.

---

## 🚀 Features
- Face detection and tracking from webcam or video files
- Extraction of rPPG signals from facial regions
- Signal processing to estimate heart rate
- Real-time GUI for live monitoring
- Modular codebase for easy extension

---

## 🛠️ Installation
1. Clone the repository:
   ```bash
   git clone <repo-url>
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 📂 File Structure
- `face_utilities.py`: Face detection and region extraction utilities
- `gui.py`: Graphical user interface for real-time monitoring
- `process.py`: Main pipeline for video processing and heart rate estimation
- `signal_processing.py`: Signal filtering and heart rate calculation
- `video.py`: Video capture and handling
- `webcam.py`: Webcam interface
- `requirements.txt`: Python dependencies

---

## 🧑‍💻 Usage
Run the main pipeline:
```bash
python process.py
```
Or launch the GUI:
```bash
python gui.py
```

---

## 📈 How It Works
1. **Face Detection:** Detects and tracks the face in each video frame.
2. **Signal Extraction:** Extracts color signals from facial regions (typically the forehead or cheeks).
3. **Signal Processing:** Applies filters and algorithms to isolate the rPPG signal and estimate heart rate.
4. **Visualization:** Displays heart rate and signal graphs in real time.

---

## 💡 Suggestions for Improvement
- Add support for multiple faces in a single frame
- Implement advanced signal denoising (e.g., wavelet transform)
- Integrate machine learning models for more robust heart rate estimation
- Add data logging and export to CSV/Excel
- Build a REST API for remote monitoring
- Enhance GUI with more analytics and visualizations
- Add unit and integration tests for reliability
- Support for mobile/web deployment (e.g., using Flask or Streamlit)

---

## 🚀 Potential Functional Enhancements
- Real-time alert system for abnormal heart rates
- Integration with wearable devices for hybrid monitoring
- Cloud-based dashboard for remote health tracking
- Face anonymization for privacy
- Support for other vital signs (e.g., respiratory rate)
- User authentication and profile management

---

## 📚 References
- [Remote Photoplethysmography (rPPG) Overview](https://en.wikipedia.org/wiki/Photoplethysmogram)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Signal Processing in Python](https://docs.scipy.org/doc/scipy/reference/signal.html)

---

## 📝 License
This project is open-source and available under the MIT License.

---

