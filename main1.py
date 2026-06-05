import cv2
from config import VIDEO_SOURCE
import tracker_module
import mouse_handler
import visualization
import time

# detection imports
from ultralytics import YOLO

# NEW: get monitor resolution
from screeninfo import get_monitors


def main():

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("ERROR: Camera could not be opened")
        return

    # -------------------------
    # FULLSCREEN WINDOW SETUP
    # -------------------------
    window_name = "DRONE SURVEILLANCE SYSTEM"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        window_name,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    cv2.setMouseCallback(window_name, mouse_handler.mouse_callback)

    # -------------------------
    # GET MONITOR RESOLUTION
    # -------------------------
    monitor = get_monitors()[0]

    tracker = None
    tracking = False

    model = YOLO("yolov8n.pt")
    print("Using device:", model.device)
    DETECTION_INTERVAL = 2  #  improved (was 5)

    frame_count = 0
    last_detections = []
    detection_active = True

    prev_time = 0
    fps = 0
    
   

    while True:
        frame_count += 1
        for _ in range(3):   # 🔥 skip old frames
            cap.grab()

        ret, frame = cap.read()

        curr_time = time.time()
        if prev_time != 0:
            fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        if not ret:
            break

        # -------------------------
        # RESIZE FRAME
        # -------------------------
        frame = cv2.resize(frame, (416, 256))

        frame_center_x, frame_center_y = visualization.draw_frame_center(frame)

        # -----------------------------
        # DETECTION (IMPROVED)
        # -----------------------------
        if detection_active and not tracking and frame_count % DETECTION_INTERVAL == 0:

            # 🔥 better resolution + built-in confidence
            import torch

            device = 0 if torch.cuda.is_available() else "cpu"
            print(f"[INFO] Using device: {'cuda:0' if device == 0 else 'cpu'}")

            results = model(frame, imgsz=320, conf=0.3, device=device)

            last_detections = []

            for r in results:
                for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):

                    # 🔥 extra safety filter
                    #if conf < 0.5:
                        #continue

                    x1, y1, x2, y2 = map(int, box)
                    label = model.names[int(cls)]

                    # 🔥 focused detection (change if needed)
                    if label == "person":
                        last_detections.append((x1, y1, x2, y2, label))

            # 🔥 keep only biggest detections
            last_detections = sorted(
                last_detections,
                key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
                reverse=True
            )[:3]

        # -----------------------------
        # DRAW DETECTIONS
        # -----------------------------
        if detection_active and not tracking:
            for (x1, y1, x2, y2, label) in last_detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # -----------------------------
        # CLICK → START TRACKING
        # -----------------------------
        if mouse_handler.is_clicked():
            bbox = mouse_handler.get_bbox()
            if bbox is None:
                mouse_handler.reset_click()
                continue

            x, y, w, h = bbox
            print("CLICK BBOX:", bbox)
            print("Frame size:", frame.shape)

            # -----------------------------
            # CLAMP BBOX INSIDE FRAME
            # -----------------------------
            h_frame, w_frame = frame.shape[:2]
            x = max(0, x)
            y = max(0, y)
            w = min(w, w_frame - x)
            h = min(h, h_frame - y)

            if w <= 0 or h <= 0:
                print("❌ Invalid bbox after clamp")
                mouse_handler.reset_click()
                continue

            bbox = (x, y, w, h)

            # DEBUG: draw initial box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            tracker = tracker_module.create_tracker()

            try:
                tracker_module.initialize_tracker(tracker, frame, bbox)
            except Exception as e:
                print("❌ Tracker init failed:", e)
                mouse_handler.reset_click()
                continue

            print("✅ TRACKING STARTED")

            tracking = True
            detection_active = False

            mouse_handler.reset_click()

        # -----------------------------
        # TRACKING MODE
        # -----------------------------
        if tracking:
            success, bbox = tracker_module.update_tracker(tracker, frame)
            if success:
                visualization.draw_bbox(frame, bbox)
                obj_x, obj_y = visualization.draw_centers(frame, bbox)
                #visualization.draw_error(frame, obj_x - frame_center_x, obj_y - frame_center_y)
                visualization.draw_status(frame, "Tracking Active")
            else:
                visualization.draw_status(frame, "Tracking Lost — Click again")
                tracking = False
                detection_active = True
        else:
            if detection_active:
                visualization.draw_status(frame, "Detection Active - Click Object")
            else:
                visualization.draw_status(frame, "Click Object To Start Tracking")

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
