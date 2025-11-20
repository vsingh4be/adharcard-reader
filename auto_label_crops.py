import os
import easyocr
import torch

def auto_label_crops(crops_folder, labels_file):
    if not os.path.exists(crops_folder):
        print(f"Crops folder '{crops_folder}' not found!")
        return
        
    print("Initializing EasyOCR for auto-labeling crops...")
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
    
    image_files = [f for f in os.listdir(crops_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    total_images = len(image_files)
    print(f"Found {total_images} crops. Starting labeling process...")
    
    with open(labels_file, "w", encoding="utf-8") as f:
        for i, img_name in enumerate(image_files):
            img_path = os.path.join(crops_folder, img_name)
            try:
                # EasyOCR prediction
                results = reader.readtext(img_path, detail=0)
                if results:
                    text = " ".join(results)
                    # Filter out very short garbage text
                    if len(text.strip()) > 1:
                        f.write(f"{img_name}\t{text}\n")
            except Exception as e:
                print(f"Error reading {img_name}: {e}")
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{total_images} crops...")
                
    print(f"Auto-labeling complete! Labels saved to {labels_file}")

if __name__ == "__main__":
    auto_label_crops("my_dataset/crops", "my_dataset/labels.txt")
