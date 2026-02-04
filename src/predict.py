import torch
import cv2
import numpy as np
import os
import sys
import argparse
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.model import HybridViTCNN

# Define class names for readability
CLASS_NAMES = {
    0: 'Actinic keratoses (akiec)',
    1: 'Basal cell carcinoma (bcc)',
    2: 'Benign keratosis-like (bkl)',
    3: 'Dermatofibroma (df)',
    4: 'Melanoma (mel)',
    5: 'Melanocytic nevi (nv)',
    6: 'Vascular lesions (vasc)'
}

def predict_and_explain(image_path, model_path=None, device='cpu'):
    """
    Loads a model, predicts the class for a specific image, and generates a heatmap.
    """
    
    # 1. Setup Model Path (Defaulting to hybrid_vit_checkpoint.pth)
    if model_path is None:
        model_path = os.path.join(project_root, "hybrid_vit_checkpoint.pth")
    
    print(f"Loading model from: {os.path.basename(model_path)}")
    
    # 2. Load Model
    model = HybridViTCNN(num_classes=7)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model weights loaded successfully.")
    else:
        print(f"Model checkpoint not found at {model_path}. Please train the model first.")
        return

    model.eval()
    model.to(device)

    # 3. Load and Preprocess Image
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return

    print(f"Processing image: {image_path}")
    
    # Read image using OpenCV
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print("Error: Could not read image. Please check the file format.")
        return
        
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (224, 224))
    
    # Normalize for the model (0-1 range float)
    rgb_img_float = np.float32(img_rgb) / 255
    input_tensor = preprocess_image(rgb_img_float, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).to(device)

    # 4. Make Prediction
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.nn.functional.softmax(logits[0], dim=0)
        
        # Get Top 3 Predictions
        topk_prob, topk_idx = torch.topk(probabilities, 3)

    print("\n" + "="*50)
    print(f"PREDICTION RESULT (Top 3 Candidates)")
    print("="*50)
    
    # Primary Prediction (Highest Confidence)
    best_idx = topk_idx[0].item()
    
    for i in range(3):
        idx = topk_idx[i].item()
        prob = topk_prob[i].item()
        marker = "*" if i == 0 else "  "
        print(f"{marker} {i+1}. [{idx}] {CLASS_NAMES.get(idx, 'Unknown'):<30} : {prob*100:.2f}%")
        
    print("="*50 + "\n")

    # 5. Generate Grad-CAM Heatmap for the Top Class
    # Target the last block of the CNN backbone
    target_layers = [model.cnn_backbone.blocks[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    # Focus Explainability on the predicted class
    targets = [ClassifierOutputTarget(best_idx)]
    
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    # Overlay heatmap on original image
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)
    
    # 6. Save Result
    filename = os.path.basename(image_path)
    output_filename = f"prediction_{filename}"
    output_path = os.path.join(project_root, output_filename)
    
    # Convert back to BGR for OpenCV saving
    cv2.imwrite(output_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
    print(f"Explanation Heatmap saved to: {output_filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict and Explain single image')
    parser.add_argument('image_path', type=str, help='Path to the image file to check')
    args = parser.parse_args()
    
    # Robust Device Selection
    if torch.cuda.is_available():
        try:
            t = torch.tensor([1.0]).cuda()
            _ = t * 2
            device = 'cuda'
        except RuntimeError:
            device = 'cpu'
    else:
        device = 'cpu'
        
    predict_and_explain(args.image_path, device=device)
