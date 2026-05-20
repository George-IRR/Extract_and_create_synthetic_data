import cv2
import numpy as np
import os
from pipeline.config import EXTRACTED_DIR, POLISHED_DIR

def repair_arch(img, path, idx):
    alpha = img[:, :, 3]
    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    
    cnt = max(contours, key=cv2.contourArea)
    mask_clean = np.zeros_like(alpha)
    cv2.drawContours(mask_clean, [cnt], -1, 255, cv2.FILLED)
    
    b, g, r = cv2.split(img[:, :, :3])
    polished = cv2.merge((b, g, r, mask_clean))
    out_path = os.path.join(POLISHED_DIR, f"arch_{idx}.png")
    cv2.imwrite(out_path, polished)
    print(f"Saved {out_path}")

def clean_and_classify(img, path, idx):
    alpha = img[:, :, 3]
    kernel = np.ones((5,5), np.uint8)
    cleaned = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.dilate(cleaned, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_filled = np.zeros_like(cleaned)
    cv2.drawContours(mask_filled, contours, -1, 255, cv2.FILLED)

    shape = "unknown"
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
        v = len(approx)

        if v == 3:
            shape = "triangle"
        elif v == 4:
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect).astype(int)
            sides = sorted([np.linalg.norm(box[i]-box[(i+1)%4]) for i in range(4)])
            shape = "cube" if (sides[0] / sides[-1]) >= 0.7 else "rectangle"
        elif v == 5:
            shape = "arch"
        else:
            if not cv2.isContourConvex(approx):
                shape = "arch"
            else:
                x, y, w, h = cv2.boundingRect(cnt)
                shape = "half-circle" if (cv2.contourArea(cnt) / (w * h)) < 0.7 else "cylinder"

    b, g, r = cv2.split(img[:, :, :3])
    polished = cv2.merge((b, g, r, mask_filled))
    out_path = os.path.join(POLISHED_DIR, f"{shape}_{idx}.png")
    cv2.imwrite(out_path, polished)
    print(f"Saved {shape} -> {out_path}")

def run_refinement():
    files = [f for f in sorted(os.listdir(EXTRACTED_DIR)) if f.lower().endswith('.png')]
    if not files:
        print(f"No PNGs found in {EXTRACTED_DIR}")
        return

    for idx, file in enumerate(files):
        path = os.path.join(EXTRACTED_DIR, file)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None or img.shape[2] < 4:
            continue

        alpha = img[:, :, 3]
        preview = cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR)
        cv2.imshow("Review Mask", preview)
        print(f"[{idx+1}/{len(files)}] {file} | 's'=save/classify, 'r'=repair arch, 'd'=discard, 'q'=quit")

        key = cv2.waitKey(0) & 0xFF
        if key == ord('s'):
            clean_and_classify(img, path, idx)
        elif key == ord('r'):
            repair_arch(img, path, idx)
        elif key == ord('d'):
            continue
        elif key == ord('q'):
            break

    cv2.destroyAllWindows()