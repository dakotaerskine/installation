import cv2
import numpy as np
import os
import sys
import threading

from PyQt5.QtWidgets import QApplication, QLabel, QWidget
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer

GRID_WIDTH = 50
GRID_HEIGHT = 40
FRAMES_DIR = "frames/0"
FRAMES_DIR_2 = "frames/1"
CAMERA_INDEX = 2
DISPLAY_WIDTH = 1920
DISPLAY_HEIGHT = 1080
DISPLAY_INDEX = 1
DISPLAY_INDEX_2 = 2
DISPLAY_X_OFFSET_1 = 0
DISPLAY_X_OFFSET_2 = (DISPLAY_WIDTH - DISPLAY_HEIGHT) // 2

MIN_AREA = 500
SMOOTHING = 0.12

_images = {}
_images2 = {}
  
def load_image(dir, x, y):
  path = os.path.join(dir, f"{x},{y}.npy")
  return np.load(path)

_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows = False)

_smooth_x = 0.5
_smooth_y = 0.5

_norm_x = 0.5
_norm_y = 0.5

_running = True

def crop(frame):
  height, width = frame.shape[:2]

  new_width = int(height * 5 / 4)
  
  x_offset = (width - new_width) // 2

  return frame[:, x_offset:x_offset + new_width]

def track(cap):
  global _smooth_x, _smooth_y

  ret, frame = cap.read()

  if not ret:
    return _smooth_x, _smooth_y, False

  frame = crop(frame)
  
  mask = _subtractor.apply(frame, learningRate = 0.001)

  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
  mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

  contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

  if contours:
    largest = max(contours, key = cv2.contourArea)

    if cv2.contourArea(largest) > MIN_AREA:
      M = cv2.moments(largest)

      if M["m00"] > 0:
        height, width = frame.shape[:2]

        nx = (M["m10"] / M["m00"]) / width
        ny = (M["m01"] / M["m00"]) / height

        _smooth_x += SMOOTHING * (nx - _smooth_x)
        _smooth_y += SMOOTHING * (ny - _smooth_y)

        return _smooth_x, _smooth_y, True
      
  return _smooth_x, _smooth_y, False

def camera_worker(cap):
  global _norm_x, _norm_y, _running

  while _running:
    norm_x, norm_y, found = track(cap)

    _norm_x = norm_x
    _norm_y = norm_y

def interpolate(images, norm_x, norm_y):
  gx = norm_x * (GRID_WIDTH - 1)
  gy = norm_y * (GRID_HEIGHT - 1)

  x0 = int(np.floor(gx))
  y0 = int(np.floor(gy))
  x1 = min(x0 + 1, GRID_WIDTH - 1)
  y1 = min(y0 + 1, GRID_HEIGHT - 1)

  tx = gx - x0
  ty = gy - y0

  def fetch(x, y):
    return images[(x, y)].astype(np.float32)
  
  tl = fetch(x0, y0)
  tr = fetch(x1, y0)
  bl = fetch(x0, y1)
  br = fetch(x1, y1)

  top = tl * (1 - tx) + tr * tx
  bottom = bl * (1 - tx) + br * tx

  return (top * (1 - ty) + bottom * ty).astype(np.uint8)

def numpy_to_qpixmap(frame):
  rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

  height, width, channels = rgb.shape
  qimg = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888)

  return QPixmap.fromImage(qimg)

class DisplayWindow(QWidget):
  def __init__(self, screen, x_offset):
    super().__init__()

    self.label = QLabel(self)
    self.label.setStyleSheet("background-color: black;")
    self.setStyleSheet("background-color: black;")

    self.x_offset = x_offset
    self.move(screen.geometry().topLeft())
    self.showFullScreen()

  def update_frame(self, frame):
    pixmap = numpy_to_qpixmap(frame)
    
    canvas = QPixmap(DISPLAY_WIDTH, DISPLAY_HEIGHT)
    canvas.fill(Qt.black)

    from PyQt5.QtGui import QPainter

    painter = QPainter(canvas)

    painter.drawPixmap(self.x_offset, 0, pixmap)
    painter.end()

    self.label.setPixmap(canvas)
    self.label.resize(DISPLAY_WIDTH, DISPLAY_HEIGHT)

  def keyPressEvent(self, event):
    if event.key() == Qt.Key_Q:
        QApplication.quit()

def main():
  for x in range(GRID_WIDTH):
    for y in range(GRID_HEIGHT):
        _images[(x, y)] = load_image(FRAMES_DIR, x, y)
        _images2[(x, y)] = load_image(FRAMES_DIR_2, x, y)
  
  app = QApplication(sys.argv)

  screens = app.screens()
 
  if len(screens) <= max(DISPLAY_INDEX, DISPLAY_INDEX_2):
    raise RuntimeError(f"Not enough screens detected. Found {len(screens)}, need indices {DISPLAY_INDEX} and {DISPLAY_INDEX_2}")
  
  win1 = DisplayWindow(screens[DISPLAY_INDEX], DISPLAY_X_OFFSET_1)
  win2 = DisplayWindow(screens[DISPLAY_INDEX_2], DISPLAY_X_OFFSET_2)

  cap = cv2.VideoCapture(CAMERA_INDEX)

  if not cap.isOpened():
    raise RuntimeError(f"Could not open camera {CAMERA_INDEX}")
  
  for _ in range(60):
    ret, frame = cap.read()

    if ret:
        frame = crop(frame)
        
        _subtractor.apply(frame, learningRate = 0.1)

  def update():
    frame = interpolate(_images, _norm_x, _norm_y)
    frame2 = interpolate(_images2, _norm_x, _norm_y)

    win1.update_frame(frame)
    win2.update_frame(frame2)

  camera_thread = threading.Thread(target = camera_worker, args = (cap, ), daemon = True)
  camera_thread.start()

  timer = QTimer()
  timer.timeout.connect(update)
  timer.start(16)

  try:
    sys.exit(app.exec_())
  finally:
    global _running
    
    _running = False
    camera_thread.join()
    cap.release()

if __name__ == "__main__":
  main()