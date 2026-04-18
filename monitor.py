"""
monitor.py - Monitor dataset and auto-retrain CNN
"""

import os
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


class DataChangeHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.src_path.lower().endswith((".png", ".jpg", ".jpeg")):
            print("New image detected. Retraining CNN...")
            from retrain import auto_retrain
            auto_retrain()


def monitor_data_changes():
    path = "face_data"
    os.makedirs(path, exist_ok=True)
    event_handler = DataChangeHandler()
    observer = Observer()
    observer.schedule(event_handler, path, recursive=True)
    observer.start()
    print("Monitoring dataset for CNN training. Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(2)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    monitor_data_changes()