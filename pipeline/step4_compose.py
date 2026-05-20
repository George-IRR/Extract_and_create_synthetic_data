import os
import random
import shutil
import yaml
import cv2
import numpy as np
import multiprocessing as mp
from functools import partial
from pipeline.config import POLISHED_DIR, BG_DIR, DATASET_DIR, CLASSES

def boxes_overlap(box1, box2):
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    return not (x1_max <= x2_min or x1_min >= x2_max or y1_max <= y2_min or y1_min >= y2_max)

def rotate_image(img, angle):
    h0, w0 = img.shape[:2]
    center = (w0 / 2, h0 / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int((h0 * sin) + (w0 * cos))
    new_h = int((h0 * cos) + (w0 * sin))
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    return cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

def overlay_image(bg, fg, x, y):
    h, w = fg.shape[:2]
    if y + h > bg.shape[0] or x + w > bg.shape[1]:
        return bg
    alpha = fg[:, :, 3] / 255.0
    for c in range(3):
        bg[y:y+h, x:x+w, c] = alpha * fg[:, :, c] + (1 - alpha) * bg[y:y+h, x:x+w, c]
    return bg

def add_shadow_smooth_pro(fg_rgba, bg_bgr, x, y, direction=(15, 15), blur_gauss=121, opacity=0.35):
    shadow = cv2.bilateralFilter(fg_rgba[:, :, 3].astype(np.uint8), 15, 100, 100)
    shadow = cv2.GaussianBlur(shadow, (blur_gauss, blur_gauss), 0)
    h_fg, w_fg = shadow.shape
    ox, oy = direction
    sx, sy = x + ox, y + oy
    sy0, sy1 = max(0, sy), min(bg_bgr.shape[0], sy + h_fg)
    sx0, sx1 = max(0, sx), min(bg_bgr.shape[1], sx + w_fg)
    mh0, mw0 = sy0 - sy, sx0 - sx
    mh1, mw1 = mh0 + (sy1 - sy0), mw0 + (sx1 - sx0)
    region = shadow[mh0:mh1, mw0:mw1] / 255.0 * opacity
    for c in range(3):
        bg_bgr[sy0:sy1, sx0:sx1, c] = (bg_bgr[sy0:sy1, sx0:sx1, c] * (1 - region)).astype(np.uint8)
    return overlay_image(bg_bgr, fg_rgba, x, y)

def make_synth_job(idx, bg_files, obj_files_by_class, tmp_img, tmp_lbl):
    bg = cv2.resize(cv2.imread(random.choice(bg_files)), (640, 550))
    labels, placed_boxes = [], []
    available_classes = [cls for cls in CLASSES if obj_files_by_class[cls]]
    if not available_classes:
        return

    classes_for_image = random.choices(available_classes, k=random.randint(2, 4))
    for cls_name in classes_for_image:
        fg_path = os.path.join(POLISHED_DIR, random.choice(obj_files_by_class[cls_name]))
        fg = cv2.imread(fg_path, cv2.IMREAD_UNCHANGED)
        if fg is None or fg.shape[2] != 4:
            continue

        fg_rot = rotate_image(fg, random.uniform(-30, 30))
        h, w = fg_rot.shape[:2]
        ys, xs = np.where(fg_rot[:, :, 3] > 0)
        if ys.size == 0 or xs.size == 0:
            continue
        
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        placed = False
        for _ in range(50):
            x, y = random.randint(0, 640 - w), random.randint(0, 550 - h)
            box = (x + x0, y + y0, x + x1, y + y1)
            if all(not boxes_overlap(box, b) for b in placed_boxes):
                placed_boxes.append(box)
                placed = True
                break

        if not placed:
            continue

        if random.random() < 0.7:
            bg = add_shadow_smooth_pro(fg_rot, bg, x, y)
        else:
            bg = overlay_image(bg, fg_rot, x, y)

        bx_min, by_min, bx_max, by_max = box
        cx, cy = ((bx_min + bx_max) / 2) / 640, ((by_min + by_max) / 2) / 550
        nw, nh = (bx_max - bx_min) / 640, (by_max - by_min) / 550
        labels.append(f"{CLASSES[cls_name]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    if labels:
        cv2.imwrite(os.path.join(tmp_img, f"synth_{idx:04d}.jpg"), bg)
        with open(os.path.join(tmp_lbl, f"synth_{idx:04d}.txt"), 'w') as f:
            f.write("\n".join(labels))

def run_composition():
    bg_files = [os.path.join(BG_DIR, f) for f in os.listdir(BG_DIR) if f.lower().endswith(('.jpg', '.png'))]
    if not bg_files:
        print("No backgrounds found.")
        return

    obj_files_by_class = {cls: [] for cls in CLASSES}
    for f in [f for f in os.listdir(POLISHED_DIR) if f.lower().endswith('.png')]:
        for cls in CLASSES:
            if f.startswith(cls):
                obj_files_by_class[cls].append(f)
                break

    n_per_class = int(input("Images per class (e.g. 250): ").strip() or 250)
    tmp_img, tmp_lbl = os.path.join(DATASET_DIR, "all", "images"), os.path.join(DATASET_DIR, "all", "labels")
    os.makedirs(tmp_img, exist_ok=True)
    os.makedirs(tmp_lbl, exist_ok=True)

    jobs = list(range(n_per_class * len(CLASSES)))
    func = partial(make_synth_job, bg_files=bg_files, obj_files_by_class=obj_files_by_class, tmp_img=tmp_img, tmp_lbl=tmp_lbl)

    print("Generating Dataset...")
    with mp.Pool(mp.cpu_count()) as pool:
        pool.map(func, jobs)

    all_imgs = [f for f in os.listdir(tmp_img) if f.endswith(".jpg")]
    random.shuffle(all_imgs)
    split = int(len(all_imgs) * 0.8)

    for subset, files in [("train", all_imgs[:split]), ("val", all_imgs[split:])]:
        os.makedirs(os.path.join(DATASET_DIR, subset, "images"), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, subset, "labels"), exist_ok=True)
        for f in files:
            shutil.move(os.path.join(tmp_img, f), os.path.join(DATASET_DIR, subset, "images", f))
            shutil.move(os.path.join(tmp_lbl, f.replace(".jpg", ".txt")), os.path.join(DATASET_DIR, subset, "labels", f.replace(".jpg", ".txt")))

    shutil.rmtree(os.path.join(DATASET_DIR, "all"))
    
    with open(os.path.join(DATASET_DIR, "data.yaml"), "w") as f:
        yaml.safe_dump({"train": "train/images", "val": "val/images", "nc": len(CLASSES), "names": list(CLASSES.keys())}, f)
    
    print("Dataset compilation absolute.")