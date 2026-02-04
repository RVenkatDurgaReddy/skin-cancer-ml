import torch
import torch.nn as nn
import timm

class HybridViTCNN(nn.Module):
    """
    A Hybrid Architecture combining CNN for local feature extraction 
    and Vision Transformer (ViT) for global context.
    
    This architecture is designed for the IEEE Paper standard, showing 
    novelty in feature fusion.
    """
    def __init__(self, num_classes=7, pretrained=True):
        super(HybridViTCNN, self).__init__()
        
        # 1. CNN Backbone (Feature Extractor)
        # Using EfficientNet B3 (more powerful than B0)
        # Removing the classification head (classifier) and global pooling
        self.cnn_backbone = timm.create_model('tf_efficientnet_b3_ns', pretrained=pretrained, features_only=True)
        
        # Determine the channel dimension of the CNN output dynamically
        # Run a dummy input through the backbone to get the channel count
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            features = self.cnn_backbone(dummy)
            self.feature_dim = features[-1].shape[1] # Automatically get channels (e.g., 384 for B3)
        
        print(f"Backbone Loaded. Feature Channels: {self.feature_dim}")
        
        # 2. Projection Layer
        # Project CNN features to the Transformer's embedding dimension
        self.embed_dim = 768
        self.projection = nn.Conv2d(self.feature_dim, self.embed_dim, kernel_size=1)
        
        # 3. Vision Transformer (ViT) Block
        # We use a standard Transformer Encoder layer
        # num_heads=12, hidden_dim=3072, dropout=0.1
        self.transformer_layer = nn.TransformerEncoderLayer(d_model=self.embed_dim, nhead=12, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(self.transformer_layer, num_layers=4)
        
        # 4. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # Input shape: [Batch, 3, 224, 224]
        
        # --- Stage 1: Local Feature Extraction (CNN) ---
        features = self.cnn_backbone(x) # Returns a list of feature maps
        x = features[-1] # Take the last (deepest) feature map. Shape: [Batch, 1280, 7, 7]
        
        # --- Stage 2: Feature Projection ---
        x = self.projection(x) # Shape: [Batch, 768, 7, 7]
        
        # --- Stage 3: Flatten for Transformer ---
        # Reshape to [Batch, Sequence_Length, Embedding_Dim]
        # Sequence_Length = Height * Width (7*7 = 49)
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2) # Shape: [Batch, 49, 768]
        
        # --- Stage 4: Global Context Modeling (Transformer) ---
        x = self.transformer_encoder(x) # Shape: [Batch, 49, 768]
        
        # --- Stage 5: Pooling & Classification ---
        # Global Average Pooling over the sequence
        x = x.mean(dim=1) # Shape: [Batch, 768]
        
        logits = self.classifier(x) # Shape: [Batch, Num_Classes]
        
        return logits

class DenseNet201(nn.Module):
    """
    DenseNet201 Baseline Model for Ensemble Learning.
    Known for high accuracy in medical image classification (Paper #12).
    """
    def __init__(self, num_classes=7, pretrained=True):
        super(DenseNet201, self).__init__()
        self.backbone = timm.create_model('densenet201', pretrained=pretrained, num_classes=num_classes)
    
    def forward(self, x):
        return self.backbone(x)

def create_model(model_name, num_classes=7, pretrained=True):
    if model_name == 'hybrid_vit':
        return HybridViTCNN(num_classes=num_classes, pretrained=pretrained)
    elif model_name == 'densenet201':
        return DenseNet201(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model name: {model_name}")



if __name__ == "__main__":
    # Test the model with dummy input
    model = HybridViTCNN(num_classes=2)
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"Model Output Shape: {output.shape}")
