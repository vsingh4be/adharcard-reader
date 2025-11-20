import os
import cv2
from tqdm import tqdm

def crop_and_prepare_dataset(dataset_path):
    images_dir = os.path.join(dataset_path, "images")
    labels_dir = os.path.join(dataset_path, "labels")
    crops_dir = os.path.join(dataset_path, "crops")
    
    if not os.path.exists(labels_dir):
        print("No YOLO labels found. Cannot crop.")
        return

    os.makedirs(crops_dir, exist_ok=True)
    print(f"Cropping images from {images_dir} using labels from {labels_dir}...")
    
    crop_count = 0
    
    for img_name in os.listdir(images_dir):
        if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue
            
        img_path = os.path.join(images_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(labels_dir, label_name)
        
        if not os.path.exists(label_path):
            continue
            
        img = cv2.imread(img_path)
        if img is None: continue
        h, w, _ = img.shape
        
        with open(label_path, "r") as f:
            lines = f.readlines()
            
        for i, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) < 5: continue
            
            # YOLO format: class x_center y_center width height
            if len(parts) > 5:
                parts = parts[:5]
            cls, xc, yc, bw, bh = map(float, parts)
            
            # Convert to pixel coordinates
            x1 = int((xc - bw/2) * w)
            y1 = int((yc - bh/2) * h)
            x2 = int((xc + bw/2) * w)
            y2 = int((yc + bh/2) * h)
            
            # Clip to image bounds
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            if x2 <= x1 or y2 <= y1: continue
            
            crop = img[y1:y2, x1:x2]
            crop_name = f"{os.path.splitext(img_name)[0]}_crop_{i}.jpg"
            cv2.imwrite(os.path.join(crops_dir, crop_name), crop)
            crop_count += 1
            
    print(f"Created {crop_count} cropped images in {crops_dir}")
    return crops_dir

if __name__ == "__main__":
    crop_and_prepare_dataset("my_dataset")
