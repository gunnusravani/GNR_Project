import os
import urllib.request

# Path
save_dir = "weights"
os.makedirs(save_dir, exist_ok=True)

url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
save_path = os.path.join(save_dir, "sam_vit_h_4b8939.pth")

# Download if not already present
if not os.path.exists(save_path):
    print("Downloading SAM ViT-H checkpoint...")
    urllib.request.urlretrieve(url, save_path)
    print("Download complete.")
else:
    print("Checkpoint already exists.")

print("File location:", save_path)