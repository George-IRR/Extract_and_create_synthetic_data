import cv2
import numpy as np
import os
import json
from pipeline.config import RAW_DIR, EXTRACTED_DIR, CONFIG_FILE

def apply_morph(mask):
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

def run_extraction():
    if not os.path.exists(CONFIG_FILE):
        hsv_config = {"lh": 0, "ls": 0, "lv": 0, "uh": 179, "us": 255, "uv": 255}
    else:
        hsv_config = json.load(open(CONFIG_FILE))

    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    images = [f for f in sorted(os.listdir(RAW_DIR)) if f.lower().endswith(valid_ext)]
    
    if not images:
        print(f"No valid images found in {RAW_DIR}")
        return

    window_name = "HSV Calibrate & Cut"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    for k, max_val in [("lh", 179), ("ls", 255), ("lv", 255), ("uh", 179), ("us", 255), ("uv", 255)]:
        cv2.createTrackbar(k, window_name, hsv_config[k], max_val, lambda x: None)

    for img_name in images:
        path = os.path.join(RAW_DIR, img_name)
        raw_img = cv2.imread(path)
        if raw_img is None:
            continue

        h, w = raw_img.shape[:2]
        max_dim = 640
        if w > max_dim or h > max_dim:
            scale = max_dim / max(w, h)
            img = cv2.resize(raw_img, (int(w * scale), int(h * scale)))
        else:
            img = raw_img.copy()

        base_name = os.path.splitext(img_name)[0]
        print(f"\n--- Processing {img_name} ---")
        print("Commands:")
        print("  [c] -> Cut mode (Drag bounding box over object, then press ENTER or SPACE)")
        print("  [n] -> Next image")
        print("  [q] -> Quit pipeline")
        
        while True:
            for k in hsv_config:
                hsv_config[k] = cv2.getTrackbarPos(k, window_name)
            
            hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lower = np.array([hsv_config["lh"], hsv_config["ls"], hsv_config["lv"]])
            upper = np.array([hsv_config["uh"], hsv_config["us"], hsv_config["uv"]])
            
            # Generate the baseline mask based on trackbars
            mask = cv2.inRange(hsv_img, lower, upper)
            mask = apply_morph(mask)
            
            # Invert the mask logic so excluded areas become the target inclusion zone
            mask = cv2.bitwise_not(mask)
            
            mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            combined = cv2.hconcat([img, mask_vis])
                
            cv2.imshow(window_name, combined)
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('c'):
                print("Select object area on the window. Press ENTER/SPACE to confirm, 'c' to cancel.")
                roi = cv2.selectROI(window_name, img, fromCenter=False, showCrosshair=True)
                x, y, w_roi, h_roi = roi
                
                if w_roi > 0 and h_roi > 0:
                    # Crop both the smaller target image and its corresponding inverted mask window
                    crop_obj = img[y:y+h_roi, x:x+w_roi]
                    crop_mask = mask[y:y+h_roi, x:x+w_roi]
                    
                    b, g, r = cv2.split(crop_obj)
                    rgba = cv2.merge((b, g, r, crop_mask))
                    
                    idx = len([f for f in os.listdir(EXTRACTED_DIR) if f.startswith(base_name)])
                    out_name = f"{base_name}_crop_{idx}.png"
                    cv2.imwrite(os.path.join(EXTRACTED_DIR, out_name), rgba)
                    print(f"[SAVED] Isolated element with inverted mask applied: {out_name}")
                else:
                    print("Selection canceled.")
                    
            elif key == ord('n'):
                json.dump(hsv_config, open(CONFIG_FILE, "w"), indent=2)
                break
            elif key == ord('q'):
                json.dump(hsv_config, open(CONFIG_FILE, "w"), indent=2)
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()