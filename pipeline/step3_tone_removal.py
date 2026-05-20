import cv2
import numpy as np
import os
import json
from pipeline.config import POLISHED_DIR, TONE_FILE

def run_tone_removal():
    if os.path.exists(TONE_FILE):
        hsv_config = json.load(open(TONE_FILE))
    else:
        hsv_config = {"lh": 20, "ls": 100, "lv": 100, "uh": 35, "us": 255, "uv": 255}

    files = [f for f in sorted(os.listdir(POLISHED_DIR)) if f.lower().endswith('.png')]
    if not files:
        print(f"No valid images found in {POLISHED_DIR}")
        return

    cv2.namedWindow("Mask Tuner")
    for k, max_val in [("lh", 179), ("ls", 255), ("lv", 255), ("uh", 179), ("us", 255), ("uv", 255)]:
        cv2.createTrackbar(k, "Mask Tuner", hsv_config[k], max_val, lambda x: None)

    for file in files:
        path = os.path.join(POLISHED_DIR, file)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None or img.shape[2] < 4:
            continue

        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        print(f"Tuning {file} - Adjust trackbars to isolate tone to remove. 's'=save, 'd'=skip, 'q'=quit")

        while True:
            for k in hsv_config:
                hsv_config[k] = cv2.getTrackbarPos(k, "Mask Tuner")

            hsv_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            lower = np.array([hsv_config["lh"], hsv_config["ls"], hsv_config["lv"]])
            upper = np.array([hsv_config["uh"], hsv_config["us"], hsv_config["uv"]])

            mask = cv2.inRange(hsv_img, lower, upper)
            mask_inv = cv2.bitwise_not(mask)

            new_bgr = cv2.bitwise_and(bgr, bgr, mask=mask_inv)
            new_alpha = cv2.bitwise_and(alpha, alpha, mask=mask_inv)
            result = cv2.merge((new_bgr[:, :, 0], new_bgr[:, :, 1], new_bgr[:, :, 2], new_alpha))

            preview = cv2.hconcat([
                cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(new_alpha, cv2.COLOR_GRAY2BGR)
            ])
            
            h, w = preview.shape[:2]
            if w > 1200:
                preview = cv2.resize(preview, (1200, int(h * (1200 / w))))
                
            cv2.imshow("Mask Tuner", preview)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('s'):
                cv2.imwrite(path, result)
                json.dump(hsv_config, open(TONE_FILE, "w"), indent=2)
                break
            elif key == ord('d'):
                break
            elif key == ord('q'):
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()