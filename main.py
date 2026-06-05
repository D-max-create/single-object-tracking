import cv2
from config import VIDEO_SOURCE
import tracker_module
import mouse_handler
import visualization
import time

from ultralytics import YOLO
from screeninfo import get_monitors
import torch


# ✅ GLOBAL: Store window dimensions for mouse callback
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 360


def main():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ ERROR: Camera could not be opened")
        return

    window_name = "DRONE SURVEILLANCE SYSTEM"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    # ✅ FIXED: 1x scale - exact frame size (no zoom)
    DISPLAY_WIDTH = 640
    DISPLAY_HEIGHT = 360
    cv2.resizeWindow(window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    
    # ✅ CRITICAL: Pass window size to mouse_handler
    mouse_handler.set_display_dimensions(DISPLAY_WIDTH, DISPLAY_HEIGHT)
    cv2.setMouseCallback(window_name, mouse_handler.mouse_callback)

    monitor = get_monitors()[0]
    print(f"📺 Monitor: {monitor.width}x{monitor.height}")

    FRAME_WIDTH, FRAME_HEIGHT = 640, 360
    
    # ✅ Pass BOTH frame and display dimensions
    mouse_handler.set_frame_dimensions(FRAME_WIDTH, FRAME_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    tracker = None
    tracking = False

    print("Loading YOLO model...")
    try:
        model = YOLO("yolov8n.pt")
        print("✅ Model loaded")
    except Exception as e:
        print(f"❌ Model load failed: {e}")
        return

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"🖥️  Device: {'GPU' if device == 0 else 'CPU'}\n")

    DETECTION_INTERVAL = 3  # ✅ NEW - Detect every frame for 25 FPS
    frame_count = 0
    last_detections = []
    detection_active = True
    prev_time = 0
    fps = 0

    print("✅ Ready! Click on detected objects to track\n")

    while True:
        frame_count += 1
        ret, frame = cap.read()

        curr_time = time.time()
        if prev_time != 0:
            fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        if not ret:
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        visualization.draw_frame_center(frame)

        # DETECTION
        if not tracking and frame_count % DETECTION_INTERVAL == 0:
            try:
                # ✅ IMPROVED: Lower confidence threshold for more detections
                results = model(frame, imgsz=640, conf=0.25, device=device, verbose=False)
                last_detections = []

                for r in results:
                    for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                        x1, y1, x2, y2 = map(int, box)
                        label = model.names[int(cls)]
                        conf_val = float(conf)

                        TARGET_CLASSES = ["person", "car", "motorcycle", "bus", "truck", "bicycle"]

                        if label in TARGET_CLASSES:
                            area = (x2 - x1) * (y2 - y1)
                            last_detections.append({
                                'bbox': (x1, y1, x2, y2),
                                'label': label,
                                'conf': conf_val,
                                'area': area
                            })

                last_detections = _remove_overlapping_boxes(last_detections)
                last_detections = sorted(last_detections, key=lambda b: b['area'], reverse=True)[:3]

            except Exception as e:
                print(f"❌ Detection error: {e}")

        # DRAW DETECTIONS
        if not tracking:
            for det in last_detections:
                x1, y1, x2, y2 = det['bbox']
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # ✅ CHECK CLICK
        if mouse_handler.is_clicked():
            print("\n" + "="*60)
            print("🖱️  CLICK DETECTED - STARTING TRACKER INIT")
            print("="*60)
            
            bbox = mouse_handler.get_bbox()
            print(f"[1] Get bbox from mouse_handler: {bbox}")
            
            if bbox is None:
                print("[❌] bbox is None!")
                mouse_handler.reset_click()
                continue

            x, y, w, h = bbox
            print(f"[2] Unpacked: x={x}, y={y}, w={w}, h={h}")
            print(f"[3] Frame size: {FRAME_WIDTH}x{FRAME_HEIGHT}")
            
            # Verify bbox is valid
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                print(f"[❌] Invalid bbox: {bbox}")
                mouse_handler.reset_click()
                continue

            if x + w > FRAME_WIDTH or y + h > FRAME_HEIGHT:
                print(f"[❌] BBox out of frame")
                mouse_handler.reset_click()
                continue

            final_bbox = (x, y, w, h)
            print(f"[5] Final bbox: {final_bbox}")
            
            # Draw on frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)
            cv2.putText(frame, "SELECTED", (x, max(0, y - 10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            try:
                print(f"[6] Creating tracker...")
                tracker = tracker_module.create_tracker()
                
                print(f"[11] Calling initialize_tracker...")
                tracker_module.initialize_tracker(tracker, frame, final_bbox)
                
                print(f"[12] ✅ TRACKER INITIALIZED!")
                
                tracking = True
                detection_active = False

            except Exception as e:
                print(f"\n[❌❌❌] TRACKER FAILED: {e}")
                import traceback
                traceback.print_exc()
                tracker = None
                tracking = False
                detection_active = True

            mouse_handler.reset_click()
            print("="*60 + "\n")

        # TRACKING
        if tracking and tracker is not None:
            success, bbox = tracker_module.update_tracker(tracker, frame)
            
            if success and bbox is not None:
                x, y, w, h = bbox
                
                # ✅ NEW: Check if bbox is valid (not out of frame)
                if x >= 0 and y >= 0 and x + w <= FRAME_WIDTH and y + h <= FRAME_HEIGHT:
                    visualization.draw_bbox(frame, bbox)
                    visualization.draw_centers(frame, bbox)
                    visualization.draw_status(frame, "✅ TRACKING")
                else:
                    print("⚠️  Tracker out of bounds")
                    visualization.draw_status(frame, "❌ LOST - Click again")
                    tracking = False
                    detection_active = True
                    tracker = None
            else:
                print("❌ Tracking lost - success={}, bbox={}".format(success, bbox))
                visualization.draw_status(frame, "❌ LOST - Click again")
                tracking = False
                detection_active = True
                tracker = None
        else:
            if detection_active:
                visualization.draw_status(frame, "🔍 DETECT - Click to track")

        cv2.putText(frame, f"FPS: {fps:.0f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n👋 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()


def _remove_overlapping_boxes(detections):
    """Remove overlapping bounding boxes"""
    if len(detections) <= 1:
        return detections

    detections = sorted(detections, key=lambda d: d['conf'], reverse=True)
    filtered = []
    
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        overlaps = False
        
        for existing in filtered:
            ex1, ey1, ex2, ey2 = existing['bbox']
            xi1 = max(x1, ex1)
            yi1 = max(y1, ey1)
            xi2 = min(x2, ex2)
            yi2 = min(y2, ey2)
            
            if xi2 > xi1 and yi2 > yi1:
                overlaps = True
                break
        
        if not overlaps:
            filtered.append(det)
    
    return filtered


if __name__ == "__main__":
    main()
