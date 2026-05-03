import os
from PIL import Image

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../PlantVillage")

def clean_dataset():
    removed_count = 0
    total_count = 0
    
    for root, dirs, files in os.walk(data_dir):
        # Skip the nested PlantVillage
        if "PlantVillage/PlantVillage" in root.replace("\\", "/"):
            continue
            
        for file in files:
            file_path = os.path.join(root, file)
            
            # Remove purely non-image files first
            if not file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                print(f"Removing non-image file: {file_path}")
                os.remove(file_path)
                removed_count += 1
                continue
                
            total_count += 1
            try:
                # Try to open and verify the image
                with Image.open(file_path) as img:
                    img.verify()
            except Exception as e:
                print(f"Removing corrupted image: {file_path} - Error: {e}")
                os.remove(file_path)
                removed_count += 1
                
    print(f"\nDone! Scanned {total_count} images. Removed {removed_count} corrupted/invalid files.")

if __name__ == "__main__":
    clean_dataset()
