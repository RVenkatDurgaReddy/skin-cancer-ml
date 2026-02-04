import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split
from tqdm import tqdm

def organize_dataset(data_dir, csv_file, output_dir):
    """
    Organizes the HAM10000 dataset into a format suitable for ImageFolder:
    output_dir/
        train/
            benign/
            malignant/
        val/
            benign/
            malignant/
    """
    print("Reading Metadata...")
    df = pd.read_csv(csv_file)
    
    # Define mappings based on medical severity
    # nv: Melanocytic nevi (Benign)
    # mel: Melanoma (Malignant)
    # bkl: Benign keratosis-like lesions (Benign)
    # bcc: Basal cell carcinoma (Malignant)
    # akiec: Actinic keratoses (Malignant/Pre-malignant) -> Treat as Malignant for sensitivity
    # vasc: Vascular lesions (Benign)
    # df: Dermatofibroma (Benign)
    
    malignant_classes = ['mel', 'bcc', 'akiec']
    
    # Create directories
    for split in ['train', 'val']:
        for cat in ['benign', 'malignant']:
            os.makedirs(os.path.join(output_dir, split, cat), exist_ok=True)
            
    # Split into train/val (stratified by dx to maintain class distribution)
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['dx'], random_state=42)
    
    print(f"Processing {len(train_df)} training and {len(val_df)} validation images...")

    def process_split(split_df, split_name):
        missing_count = 0
        for idx, row in tqdm(split_df.iterrows(), total=len(split_df)):
            img_id = row['image_id']
            dx = row['dx']
            
            # Determine class
            category = 'malignant' if dx in malignant_classes else 'benign'
            
            # Find source image (HAM10000 usually comes in two folders 'HAM10000_images_part_1' and 'part_2')
            # We assume user put all images in one folder called 'all_images' or we check common paths
            # OR we check directly in data_dir
            
            src_path = None
            possible_paths = [
                os.path.join(data_dir, f"{img_id}.jpg"),
                os.path.join(data_dir, "HAM10000_images_part_1", f"{img_id}.jpg"),
                os.path.join(data_dir, "HAM10000_images_part_2", f"{img_id}.jpg"),
                os.path.join(data_dir, "all_images", f"{img_id}.jpg")
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    src_path = path
                    break
            
            if src_path:
                dst_path = os.path.join(output_dir, split_name, category, f"{img_id}.jpg")
                shutil.copy2(src_path, dst_path)
            else:
                missing_count += 1
        
        if missing_count > 0:
            print(f"⚠️ Warning: Could not find {missing_count} images for {split_name} set.")

    process_split(train_df, 'train')
    process_split(val_df, 'val')
    print("✅ Dataset Organization Complete!")

if __name__ == "__main__":
    # You can configure these paths
    # Expected User Download Location: c:\Users\R.Venkat Durga Reddy\Desktop\hybrid_vit_cnn_medical\raw_download
    raw_dir = r"c:\Users\R.Venkat Durga Reddy\Desktop\hybrid_vit_cnn_medical\data\raw_download"
    csv_path = os.path.join(raw_dir, "HAM10000_metadata.csv")
    final_output = r"c:\Users\R.Venkat Durga Reddy\Desktop\hybrid_vit_cnn_medical\data"
    
    if os.path.exists(csv_path):
        organize_dataset(raw_dir, csv_path, final_output)
    else:
        print(f"❌ Error: Metadata file not found at {csv_path}")
        print("Please download the HAM10000 dataset and unzip it into data/raw_download")
