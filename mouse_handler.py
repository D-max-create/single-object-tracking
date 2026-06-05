import cv2
from config import BBOX_WIDTH, BBOX_HEIGHT

# Global variables
click_bbox = None
clicked = False

# Frame dimensions (actual frame size)
FRAME_WIDTH = 640
FRAME_HEIGHT = 360

# Display dimensions (window size)
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 360


def set_display_dimensions(dw, dh):
    """Set the display window dimensions"""
    global DISPLAY_WIDTH, DISPLAY_HEIGHT
    DISPLAY_WIDTH = dw
    DISPLAY_HEIGHT = dh
    print(f"📺 Display window: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}")


def set_frame_dimensions(fw, fh, dw, dh):
    """Set frame and display dimensions"""
    global FRAME_WIDTH, FRAME_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT
    
    FRAME_WIDTH = fw
    FRAME_HEIGHT = fh
    DISPLAY_WIDTH = dw
    DISPLAY_HEIGHT = dh
    
    print(f"📐 Frame: {FRAME_WIDTH}x{FRAME_HEIGHT}")
    print(f"📐 Display: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}")
    print(f"📐 Zoom: {DISPLAY_WIDTH/FRAME_WIDTH:.1f}x")
    print(f"📦 BBox: {BBOX_WIDTH}x{BBOX_HEIGHT}\n")


def mouse_callback(event, x, y, flags, param):
    """
    Handle mouse clicks - Convert DISPLAY window coordinates to FRAME coordinates
    
    ✅ FIXED: Click point is the CENTER of the bbox
    NOW WITH 1x SCALE - NO ZOOM!
    """
    global click_bbox, clicked

    if event == 1:  # LEFT BUTTON DOWN
        print(f"\n✅ CLICK AT DISPLAY: ({x}, {y})")
        
        # ✅ FIX: With 1x scale, display coords = frame coords (almost exactly)
        # Just add small offset calculation
        scale_x = FRAME_WIDTH / DISPLAY_WIDTH
        scale_y = FRAME_HEIGHT / DISPLAY_HEIGHT
        
        frame_x = int(x * scale_x)
        frame_y = int(y * scale_y)
        
        print(f"   Scale: X={scale_x:.4f}, Y={scale_y:.4f}")
        print(f"   → Frame coords: ({frame_x}, {frame_y})")

        width = BBOX_WIDTH
        height = BBOX_HEIGHT

        # ✅ CENTER the bbox on the click point
        bbox_x = int(frame_x - width / 2.0)
        bbox_y = int(frame_y - height / 2.0)
        
        print(f"   → Before clamp: x={bbox_x}, y={bbox_y}, w={width}, h={height}")
        
        # ✅ SMART CLAMP: Adjust position but keep full bbox size if possible
        if bbox_x < 0:
            bbox_x = 0
        if bbox_y < 0:
            bbox_y = 0
        if bbox_x + width > FRAME_WIDTH:
            bbox_x = FRAME_WIDTH - width
        if bbox_y + height > FRAME_HEIGHT:
            bbox_y = FRAME_HEIGHT - height

        print(f"   → After clamp: x={bbox_x}, y={bbox_y}, w={width}, h={height}")

        click_bbox = (bbox_x, bbox_y, width, height)
        clicked = True
        
        print(f"   → Final bbox: {click_bbox}")
        print(f"   → Center of bbox: ({bbox_x + width//2}, {bbox_y + height//2})\n")


def get_bbox():
    """Return clicked bbox"""
    global click_bbox
    return click_bbox


def reset_click():
    """Reset click state"""
    global clicked, click_bbox
    clicked = False
    click_bbox = None


def is_clicked():
    """Check if clicked"""
    global clicked
    return clicked