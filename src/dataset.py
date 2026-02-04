import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
from torchvision import transforms
import os
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

class HAM10000Dataset(Dataset):
    """
    Custom Dataset for HAM10000.
    """
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # Get image path
        img_path = self.df.iloc[idx]['path']
        # Load Image
        image = Image.open(img_path).convert('RGB')
        
        # Get Label
        label = self.df.iloc[idx]['label_idx']
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)

def get_dataloaders(data_dir, batch_size=32, use_dummy_data=False, test_size=0.2):
    """
    Returns (train_loader, val_loader)
    
    Expects data_dir to contain:
    - HAM10000_metadata.csv
    - HAM10000_images_part_1/
    - HAM10000_images_part_2/
    """
    
    # Standard properties for medical imaging (ImageNet normalization)
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if use_dummy_data:
        print("USING DUMMY DATA (Random Tensors) - For Pipeline Verification Only")
        from torchvision import datasets
        fake_data = datasets.FakeData(size=100, image_size=(3, 224, 224), num_classes=7, transform=transforms.ToTensor())
        train_loader = DataLoader(fake_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(fake_data, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    # Real Data Handling
    csv_path = os.path.join(data_dir, 'HAM10000_metadata.csv')
    part1_dir = os.path.join(data_dir, 'HAM10000_images_part_1')
    part2_dir = os.path.join(data_dir, 'HAM10000_images_part_2')
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata CSV not found at {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    # Map classes to integers
    # Classes: nv, mel, bkl, bcc, akiec, vasc, df
    lesion_type_dict = {
        'nv': 'Melanocytic nevi',
        'mel': 'Melanoma',
        'bkl': 'Benign keratosis-like lesions',
        'bcc': 'Basal cell carcinoma',
        'akiec': 'Actinic keratoses',
        'vasc': 'Vascular lesions',
        'df': 'Dermatofibroma'
    }
    
    # Enforce fixed mapping to ensure consistency with train.py and predict.py
    # 0: akiec, 1: bcc, 2: bkl, 3: df, 4: mel, 5: nv, 6: vasc
    label_to_idx = {
        'akiec': 0,
        'bcc': 1,
        'bkl': 2,
        'df': 3,
        'mel': 4,
        'nv': 5,
        'vasc': 6
    }
    df['label_idx'] = df['dx'].map(label_to_idx)
    
    print(f"Classes found: {label_to_idx}")
    
    # Locate images
    # We create a dictionary of image_id -> full_path
    image_paths = {}
    
    # helper to scan dir
    def scan_dir(d):
        if os.path.exists(d):
            for fname in os.listdir(d):
                if fname.endswith('.jpg'):
                    id_Key = os.path.splitext(fname)[0]
                    image_paths[id_Key] = os.path.join(d, fname)
                    
    scan_dir(part1_dir)
    scan_dir(part2_dir)
    
    df['path'] = df['image_id'].map(image_paths)
    
    # Drop missing images
    missing = df['path'].isna().sum()
    if missing > 0:
        print(f"Warning: {missing} images explicitly mentioned in CSV were not found in folders.")
        df = df.dropna(subset=['path'])
        
    print(f"Total valid images: {len(df)}")
    
    # Stratified Split
    train_df, val_df = train_test_split(df, test_size=test_size, stratify=df['label_idx'], random_state=42)
    
    train_dataset = HAM10000Dataset(train_df, transform=train_transform)
    val_dataset = HAM10000Dataset(val_df, transform=val_transform)
    
    # --- PRO-TIP: OVERSAMPLING IMPLEMENTATION ---
    # Calculate weights for each sample in the training set
    # 1. Get class counts in training set
    train_labels = train_df['label_idx'].values
    class_counts = np.bincount(train_labels)
    
    # 2. Compute weight for each class (inverse of count)
    # Add small epsilon to avoid div by zero if any count is 0 (unlikely but safe)
    class_weights = 1. / (class_counts + 1e-6)
    
    # 3. Assign weight to each sample
    sample_weights = class_weights[train_labels]
    
    # 4. Create WeightedRandomSampler
    # This sampler will pick samples with probability proportional to their weight.
    # Rare classes (high weight) get picked more often.
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(sample_weights),
        replacement=True
    )
    
    print(f"Oversampling Enabled: WeightedRandomSampler prepared for {len(train_df)} training samples.")

    # Note: shuffle must be False when using specific sampler
    # Explicitly disable pin_memory since we are falling back to CPU training
    use_pin_memory = False
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=4, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=use_pin_memory)
    
    return train_loader, val_loader
