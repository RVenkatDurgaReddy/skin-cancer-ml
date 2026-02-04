import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import sys
import os

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.model import HybridViTCNN

class HybridModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super(HybridModelWrapper, self).__init__()
        self.model = model
    
    def forward(self, x):
        return self.model(x)

def generate_heatmap(image_path, model_path=None, device='cpu'):
    # Auto-detect model path if not provided
    if model_path is None:
        default_model = os.path.join(project_root, "hybrid_vit_checkpoint.pth")
        if os.path.exists(default_model):
            model_path = default_model
            
    # 1. Load Model
    model = HybridViTCNN(num_classes=7)
    if model_path and os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded trained model weights from {os.path.basename(model_path)}")
    else:
        print("Using random weights (Model not trained yet). Heatmap will be noise.")
    
    model.eval()
    model.to(device)

    target_layers = [model.cnn_backbone.blocks[-1]]

    # 3. Prepare Image
    if not os.path.exists(image_path):
        print(f"Image not found at {image_path}. Creating a dummy image.")
        dummy_img = np.uint8(np.random.uniform(0, 255, (224, 224, 3)))
        rgb_img = np.float32(dummy_img) / 255
        input_tensor = preprocess_image(rgb_img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).to(device)
    else:
        print(f"Processing image: {image_path}")
        rgb_img = cv2.imread(image_path, 1)[:, :, ::-1]
        rgb_img = cv2.resize(rgb_img, (224, 224))
        rgb_img = np.float32(rgb_img) / 255
        input_tensor = preprocess_image(rgb_img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).to(device)

    # 4. Run Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)
    
    with torch.no_grad():
        output = model(input_tensor)
        predicted_class = output.argmax(dim=1).item()
        
    print(f"Model predicts class index: {predicted_class}")
    targets = [ClassifierOutputTarget(predicted_class)]

    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    # 5. Visualize
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    
    # Save results
    output_filename = f"heatmap_class_{predicted_class}.jpg"
    output_path = os.path.join(project_root, output_filename)
    cv2.imwrite(output_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
    print(f"Heatmap saved to {output_path}")

if __name__ == "__main__":
    target_img = "test_image.jpg"
    
    if not os.path.exists(target_img):
        possible_folders = ["HAM10000_images_part_1", "HAM10000_images_part_2"]
        for folder in possible_folders:
            check_path = os.path.join(project_root, folder)
            if os.path.exists(check_path):
                files = os.listdir(check_path)
                if files:
                    for f in files:
                        if f.endswith(".jpg"):
                            target_img = os.path.join(check_path, f)
                            break
            if os.path.exists(target_img) and target_img != "test_image.jpg":
                break
                
    generate_heatmap(target_img)
