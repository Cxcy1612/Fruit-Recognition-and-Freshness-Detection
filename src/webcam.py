"""One inference worker, one latest frame, GUI operations only on the main thread."""

import queue
import threading
import time

from .protocol import OFF


def capture(index, model, output, stop):
    import cv2
    from PIL import Image
    camera = None
    try:
        camera = cv2.VideoCapture(index)
        if not camera.isOpened():
            raise OSError(f"Camera {index} is unavailable")
        while not stop.is_set():
            ok, bgr = camera.read()
            if not ok:
                raise OSError("No frame from camera")
            rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            item = (rgb, model(rgb))
            try:
                output.get_nowait()  # Discard stale display data.
            except queue.Empty:
                pass
            output.put_nowait(item)
    except Exception as exc:
        # Surface worker failures to the user and stop refreshing the watchdog.
        while not stop.is_set():
            try:
                output.put(exc, timeout=0.2)
                break
            except queue.Full:
                continue
    finally:
        if camera is not None:
            camera.release()


def run(index, model, controller, stable, threshold):
    import tkinter as tk
    from PIL import ImageTk
    root = tk.Tk()
    root.title("Fruit recognition | Live")
    view = tk.Label(root)
    view.pack()
    status = tk.StringVar(value="Starting camera…")
    tk.Label(root, textvariable=status, padx=14, pady=12, font=("Arial", 12)).pack()
    output = queue.Queue(maxsize=1)
    stop = threading.Event()
    worker = threading.Thread(target=capture, args=(index, model, output, stop), daemon=True)
    failures = []
    last_read = time.monotonic()

    def poll():
        nonlocal last_read
        try:
            now = time.monotonic()
            if now - last_read >= 2:
                stable.push(OFF)
                controller.send(OFF, now)
                status.set("Waiting for camera or model | LEDs off")
            item = output.get_nowait()
            if isinstance(item, Exception):
                raise item
            image, reading = item
            last_read = now
            frame = stable.push(reading.frame(threshold))
            controller.send(frame, now)
            text = f"{reading.fruit} {reading.confidence:.0%}"
            if reading.condition:
                text += f" | {reading.condition} {reading.quality_confidence:.0%}"
            status.set(text + " | LED command: " + frame.decode().strip())
            image.thumbnail((960, 640))
            view.image = ImageTk.PhotoImage(image)
            view.configure(image=view.image)
        except queue.Empty:
            pass
        except Exception as exc:
            failures.append(exc)
            root.quit()
            return
        root.after(25, poll)

    worker.start()
    root.protocol("WM_DELETE_WINDOW", root.quit)
    root.bind("<Escape>", lambda event: root.quit())
    root.after(0, poll)
    try:
        root.mainloop()
    finally:
        stop.set()
        root.destroy()
        worker.join(timeout=1)
    if failures:
        raise RuntimeError(f"Live session stopped: {failures[0]}") from failures[0]
