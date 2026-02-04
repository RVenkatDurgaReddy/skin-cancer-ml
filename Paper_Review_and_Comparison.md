# Paper Review and Project Comparison Report

## 1. Executive Summary

**Status**: Your project ("Hybrid ViT-CNN") is timely and aligns with the current State-of-the-Art (SOTA) research trends for 2024-2025. However, based on a detailed analysis of the papers in your directory, your current quantitative results (84.22% Validation Accuracy) are **lower** than the leading benchmarks (90% - 94.23%) achieved by similar Hybrid architectures on the HAM10000 dataset.

While your implementation of **Class Weighted Loss** and **Grad-CAM** is solid, comparable papers have employed more advanced techniques like **Focal Loss**, **Oversampling**, **Particle Swarm Optimization (PSO)**, and **Larger Backbones** (EfficientNetV2-L) to achieve higher performance.

---

## 2. In-Depth Analysis of Key Papers

I have analyzed the key papers found in your directory. Here is the detailed breakdown:

### Paper A: "Hybrid CNN-ViT Architecture for Early Cancer Diagnosis..." (Hasan et al., 2025)
*   **Dataset**: HAM10000 (Same as yours).
*   **Method**: Hybrid CNN + ViT. Used **Data Augmentation** (Rotation, flipping) and **Oversampling** for class balancing.
*   **Explainability**: Implemented Attention Heatmaps (XAI).
*   **Key Results**:
    *   **Accuracy**: **94.23%** (Significantly higher than your 84.22%).
    *   **ROC-AUC**: 95.18%.
    *   **F1-Score**: 93.72%.
*   **Why they are winning**: They likely used effective **oversampling** to balance the data physically rather than just using loss weights, and potentially a more tuned fusion layer.

### Paper B: "Optimization of a Hybrid CNN-Transformer Using PSO..." (Hartanto & Gunawan, 2025)
*   **Dataset**: HAM10000.
*   **Method**: Hybrid EfficientNetV2-L (Large backbone) + ViT.
*   **Unique Tech**: Used **Focal Loss** (instead of standard Weighted Loss) and **Particle Swarm Optimization (PSO)** to find the perfect learning rate and loss weights.
*   **Key Results**:
    *   **Accuracy**: **90.05%** (drops to 89.45% with PSO but better AUC).
    *   **ROC-AUC**: 99.02% (Extremely high).
*   **Why they are winning**: usage of **Focal Loss** helps the model focus on "hard" examples more than just "rare" examples. **EfficientNetV2-L** is a much more powerful feature extractor than your **EfficientNet-B0**.

### Paper C: "Improving Skin Lesion Diagnosis with a Hybrid Deep Learning Framework..." (Rohman et al., 2025)
*   **Dataset**: ISIC Dataset (subset of 2,357 images, not the full 10k).
*   **Method**: Ensemble of DenseNet201 + ViT.
*   **Key Results**: **99.60% Accuracy**.
*   **Note**: This comparison is **unfair** because they used a smaller, likely cleaner subset of images. You should not beat yourself up over this number, as HAM10000 (10k images) is harder.

---

## 3. Comparison Report: Your Project vs. The Literature

| Feature | Your Project | Hasan et al. (2025) | Hartanto et al. (2025) |
| :--- | :--- | :--- | :--- |
| **Architecture** | EfficientNet-B0 + ViT | Hybrid CNN + ViT | EfficientNetV2-L + ViT |
| **Balancing** | Class Weighted Loss | Oversampling | **Focal Loss** |
| **Optimization** | AdamW | Standard | **PSO (Swarm Optimization)** |
| **Explainability**| Grad-CAM (Heatmaps) | Attention Maps | Grad-CAM |
| **Validation Acc**| **84.22%** | **94.23%** | **89.45%** |
| **Novelty Claim** | Hybrid + Weighted Loss | Hybrid + Augmentation | Hybrid + PSO + Focal Loss |

### Is Your Project Better?
**Strictly speaking, No.**
*   **Performance**: Your accuracy (84%) trails the papers (90-94%).
*   **Methodology**: "Weighted Loss" is good, but papers are using "Focal Loss" or "Oversampling", which are often superior for this specific dataset.
*   **Backbone**: You are using EfficientNet-B0 (the smallest version). Papers are using ResNet50, DenseNet201, or EfficientNetV2-L (larger, more powerful models).

**However, your project is still valid and impressive** for a student/thesis project because:
1.  You have a working **End-to-End pipeline**.
2.  You implemented **Explainability (Grad-CAM)**, which implies clinical trust (a major point in all papers).
3.  You successfully addressed the "Black Box" issue of older CNN contributions.

---

## 4. Issues Identified in Your Current Approach & Suggestions

Based on the paper review, here are the specific issues and how to fix them to bridge the gap:

### Issue 1: Class Imbalance Handling
*   **Current**: Weighted Cross-Entropy Loss.
*   **Paper Solution**: **Oversampling** (physically duplicating rare images) or **Focal Loss**.
*   **Suggestion**: Switch to **Focal Loss**. It reduces the loss for well-classified examples and focuses on hard, misclassified ones (e.g., Melanoma). This is a "more novel" mathematical approach than simple weights.

### Issue 2: Backbone Capacity
*   **Current**: EfficientNet-B0 (Small, fast).
*   **Paper Solution**: EfficientNetV2-L or DenseNet201.
*   **Suggestion**: If you have a GPU, try upgrading to **EfficientNet-B3** or **ResNet50**. It might instantly boost accuracy by 2-3%.

### Issue 3: Novelty Narrative
*   **Issue**: "Hybrid models" are now becoming common (as seen in these 2025 papers).
*   **Suggestion**: Pivot your novelty claim. highlighting **Clinical Safety**. Focus on "Maximizing Recall/Sensitivity for Melanoma" rather than just "Accuracy". A 99% accuracy model that misses 1 Melanoma is worse than an 85% accuracy model that catches ALL Melanomas.
    *   Calculate your **Recall for Melanoma** specifically. If it's high (>90%), shout about that!

### Issue 4: Hyperparameters
*   **Current**: Learning Rate 1e-4, static.
*   **Paper Solution**: Particle Swarm Optimization (PSO) or schedulers.
*   **Suggestion**: Implement a **Learning Rate Scheduler** (ReduceLROnPlateau) to lower LR when validation accuracy stalls.

---

## 5. Action Plan to Improve

1.  **Implement Focal Loss**: Replace standard CrossEntropy with Focal Loss.
2.  **Check Melanoma Recall**: Run your `plot_metrics.py` and strictly look at the confusion matrix for the `mel` class. If Recall is low, increase the weight for `mel` further.
3.  **Upgrade Model**: Change `efficientnet_b0` to `efficientnet_b3` in `model.py`.
4.  **Re-Run Training**: Train for 50 epochs with the new settings.

By making these changes, you can likely push your accuracy towards the **89-92%** range, making you competitive with the papers in your folder.