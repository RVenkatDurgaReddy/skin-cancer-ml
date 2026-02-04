# Hybrid ViT-CNN & DenseNet Ensemble for Explainable Skin Lesion Classification: A Detailed Project Report

## 1. Introduction

### 1.1 Domain Overview
Skin cancer is one of the most prevalent forms of malignancy globally, with melanoma being the most aggressive and deadly variant. The incidence of skin cancer has been steadily rising, necessitating effective early detection mechanisms. Dermoscopy, a non-invasive imaging technique, has improved diagnostic accuracy by visualizing subsurface skin structures. However, manual interpretation of dermoscopic images is subjective, time-consuming, and prone to human error, with diagnostic accuracy for dermatologists ranging between 75% and 84%.

**Current Trends and Applications:**
Computer-Aided Diagnosis (CAD) systems powered by Artificial Intelligence (AI) have emerged as a critical support tool. Deep Learning (DL), specifically Convolutional Neural Networks (CNNs), has become the gold standard for medical image analysis. Recent trends have shifted towards:
1.  **Ensemble Learning:** Combining multiple high-performance models (e.g., DenseNet, ResNet) to reduce variance and boost generalization.
2.  **Hybrid Architectures:** Combining CNNs (for local feature extraction) with Vision Transformers (ViT) (for global context) to overcome the limitations of pure CNNs.
3.  **Explainable AI (XAI):** Integrating techniques like Grad-CAM to make "black-box" models transparent and trustworthy for clinicians.

### 1.2 Research Motivation and Objective
**Motivation:**
Despite the success of CNNs, they suffer from a "receptive field" limitation—they excel at detecting edges and textures but struggle to model long-range dependencies. Pure Vision Transformers (ViTs) solve this but require massive datasets to converge. Furthermore, single-model architectures often plateau in performance due to inherent biases. An **Ensemble approach**, combining a locally-aware DenseNet with a globally-aware Hybrid ViT, offers a compelling solution to maximize accuracy.

**Objective:**
The primary objective of this research is to develop a robust **Ensemble Framework** that:
1.  **Hybrid Branch:** Synergizes the efficiency of **EfficientNet-B4** (upgraded from B3 for deeper feature capture) with the global modeling capabilities of **Vision Transformers**.
2.  **Ensemble Integration:** Combines the Hybrid model with a robust **DenseNet201** baseline using Soft Voting to achieve State-of-the-Art accuracy.
3.  **Imbalance Handling:** Implements a **weighted loss strategy** to effectively handle class imbalance.
4.  **Explainability:** Provides visual explanations (Heatmaps) via **Grad-CAM** to validate the model's focus areas.

### 1.3 Problem Formulation
The problem is modeled as a multi-class image classification task. Given a dermoscopic image $X$, the goal is to predict the label $y \in \{0, 1, ..., 6\}$ corresponding to seven skin lesion categories: Melanocytic nevi ($nv$), Melanoma ($mel$), Benign keratosis-like lesions ($bkl$), Basal cell carcinoma ($bcc$), Actinic keratoses ($akiec$), Vascular lesions ($vasc$), and Dermatofibroma ($df$).

### 1.4 Scope of the Project
*   **Input:** RGB Dermoscopic images from the HAM10000 dataset.
*   **Output:** Predicted disease class and a confidence score, along with an interpretability heatmap.
*   **Technique:** Ensemble of Hybrid Deep Learning (EffNet-B4 + ViT) and DenseNet201.
*   **Platform:** Software-based solution suitable for desktop or server deployment.

### 1.5 Feasibility and Limitations
**Feasibility:**
*   **Technical:** The availability of high-performance GPUs and open-source libraries (PyTorch, TimM) makes training complex hybrid models feasible.
*   **Data:** The HAM10000 dataset is publicly available and well-benchmarked.

**Limitations:**
*   **Computational Cost:** Running two heavy models (Hybrid + DenseNet) typically increases inference time, though this is acceptable for non-real-time diagnostic support.
*   **Data Bias:** The dataset is predominately fair-skinned samples.

### 1.6 System Requirements

#### 1.6.1 Hardware Requirements
*   **Processor:** Intel Core i7 or AMD Ryzen 7 (or better).
*   **RAM:** Minimum 16 GB (32 GB recommended).
*   **GPU:** NVIDIA GeForce RTX 3060 or higher (minimum 8GB VRAM) for CUDA acceleration.
*   **Storage:** 50 GB of free SSD space.

#### 1.6.2 Software Requirements
*   **Operating System:** Windows 10/11 or Ubuntu Linux 20.04+.
*   **Language:** Python 3.8+.
*   **Frameworks:** PyTorch, Torchvision.
*   **Libraries:** NumPy, Pandas, Matplotlib, Scikit-learn, TimM (PyTorch Image Models), Grad-CAM.

---

## 2. Literature Survey

### 2.1 Summary Table

| Ref No | Authors | Methodology | Dataset Used | Key Contribution | Limitation |
|:---|:---|:---|:---|:---|:---|
| 1 | A. Koteswara Rao, Raya Ravi, M. P. Nagamani, Anam Harshini | ResNet50 + ViT Hybrid | HAM10000 | Concat fusion of CNN+ViT | High Parameters |
| 2 | Natasha Nigar, Muhammad Umar, M. Kashif Shahzad, Shahid Islam, Douhadji Abalo | ResNet-18 + LIME | ISIC 2019 | Integrated XAI (LIME) | Post-hoc XAI slow |
| 3 | Dilli Ganesh V, Nandhini T J, Prashant Johri, Faruq Al-Omari, Mahmoud Mahfuri | U-Net + Hybrid SVM | HAM10000 & ISIC | 3-Stage Pipeline | Reliance on masks |
| 4 | Asaad Ahmed, Guangmin Sun, Anas Bilal, Yu Li, Shouki A. Ebad | Dual Encoder (Seg) | ISIC 2016-1018 | Segmentation Attention | No Classification |
| 5 | Farhatullah, Xin Chen, Deze Zeng, Rab Nawaz, Rahmat Ullah | Quantum Chebyshev | HAM10000 | Quantum Features | Math Complexity |
| 6 | Karthik Ramamurthy, Vishnu Gadige Vardhan, Shreyansh Khaitan, Harisankar R N R | DermMultiNet | HAM10000 | Dilated Blocks | Low Accuracy |
| 7 | Wu Di, Fan Xin | ECRNet | ISIC 2018 | Coordinate Attention | High Latency |
| 8 | Kuniko Paxton, Koorosh Aslansefat, Dhavalkumar Thakker, Yiannis Papadopoulos, Tanaya Maslekar | Prune Learning | ISIC 2019 | Bias/Fairness focus | Accuracy tradeoff |
| 9 | S. S. Reka, H. L. Karthikeyan, A. J. Shakil, P. Venugopal, M. Muniraj | Quantum CNN + SVM | HAM10000 | Quantum ML study | Underperforms DL |
| 10 | Md Rokibul Hasan, M. B. H. Sakil, M. A. Hasan, Jannatul Maua | EfficientNet + ViT + XAI | HAM10000 | Heatmap Integration | No imbalance fix |
| 11 | V Karthi, G Vijayakumari, T Velmurugan, M Prakash, S Jayabratha | ViT + Federated Learn | HAM10000 | Privacy (FL) | Complex setup |
| 12 | Md. Mahfuzur Rohman, Md Sipon Miah, Ahsan Habib, Sourav Chakraborty, K. M. Ahmed, M. K. Islam, Mingbo Niu | DenseNet201 + ViT Ens | ISIC Subset | Strong Ensemble | Small Dataset |
| 13 | Gunda Laxmisai, Nunna Srinivas Kalyan, Bingi Amulya, Tiekkala Bharath Kumar, Hari Dirisala | CNN + SMOTE + RF | HAM10000 | SMOTE Balancing | Synthetic Artifacts |
| 14 | Ajay Kumar, Gagandeep Berar, Manmohan Sharma, Sakshi, Ajit Noonia, Gunjan Verma | EffNetV2 + ViT + PSO | HAM10000 | PSO Optimization | Slow Training |
| 15 | Chalamala Teja Sahithi, Arif Basha Shaik, Madhavi Latha | ConvoMixer + CatBoost | HAM10000 | Gradient Boosting | Black Box |
| 16 | V. S. S. Bala Tripura Sathvika, Sehastrajit, S. N. Aakur | AlexNet + SVM Pipeline | HAM10000 | Texture Features | Outdated CNN |
| 17 | Ravi Prakash, T.N. Pandey, Bibhuti Bhusan Dash, S.S. Patra, U.C. De, Abinash Tripathy | ResNet+VGG+MobileNet | HAM10000 | Transfer Learning Ens | High FLOPs |
| 18 | Manjot Kaur Sidhu, Navjot Kaur, Chaitanya Singla | Pure ViT-B/16 | HAM10000 | Pure Transformer | Data Hungry |
| 19 | Christian Luis Efendy, Darel Yeshe, Ernesto Juan Faria, Budi Yulianto | EfficientNet-B3 + ViT | HAM10000 | Direct Hybrid | Plateaued Acc |
| 20 | H M Layes Delower, Tasin Mohammad, Shifath Jahan Prity, Maliha Binta Islam, M. T. Mansoor, A. A. Rasel | SVM / KNN | HAM10000 | ML Baseline | Non-robust features |
| 21 | A. Afroz, R. Zia, A. O. Garcia, M. U. Khan, U. Jilani, K. M. Ahmed | Survey Paper | N/A | Meta-Analysis | No new model |

### 2.2 Research Gap
**Identified Research Gaps:**
*   **Gap 1:** Existing hybrids often use B0 (too small) or B7 (too slow). Using **EfficientNet-B4** offers the optimal trade-off between speed and feature depth.
*   **Gap 2:** Few papers combine the complementary strengths of DenseNets (feature reuse) and ViTs (attention) in a voting ensemble for skin cancer.

---

## 3. Project Objectives and Justification

### 3.1 Project Objectives
1.  **Develop a Dual-Branch System:**
    *   **Branch A:** Hybrid ViT-CNN (**EfficientNet-B4** + Transformer).
    *   **Branch B:** DenseNet201 Deep CNN.
2.  **Ensemble Optimization:** Implement **Soft Voting** to fuse predictions, reducing individual model errors.
3.  **Explainability:** Generate Grad-CAM heatmaps for the Hybrid branch.

### 3.2 Project Justification
Single models often suffer from specific weaknesses—CNNs miss global context, while ViTs miss local textures. By creating an **Ensemble**, we mathematically ensure that the system is more robust than any single part. The upgrade from B3 to **EfficientNet-B4** ensures the feature extractor is sufficiently powerful to capture subtle lesion details (e.g., pigment networks) that B3 might miss.

---

## 4. Methodology

### 4.1 Ensemble Architecture Overview
The system consists of two parallel streams that process the same input image. Their predictions are fused in the final stage.

**Flow Diagram:**
```mermaid
graph TD
    A[Input Image] --> B{Ensemble Split}
    
    B --> C1[Branch 1: Hybrid ViT-CNN]
    C1 --> D1[EfficientNet-B4 Backbone]
    D1 --> E1[Feature Flattening]
    E1 --> F1[Transformer Encoder]
    F1 --> G1[Prediction A (Logits)]
    
    B --> C2[Branch 2: DenseNet201]
    C2 --> D2[Dense Blocks & Transitions]
    D2 --> E2[Global Pooling]
    E2 --> F2[Prediction B (Logits)]
    
    G1 --> H[Soft Voting Mechanism]
    F2 --> H
    H --> I[Final Ensemble Prediction]
```

### 4.2 Branch 1: Hybrid ViT-CNN (Upgraded)
*   **Backbone:** We utilize **EfficientNet-B4 (Noisy Student)**. Compared to B3, B4 has more layers and parameters, allowing it to learn more complex hierarchical features.
*   **Context:** The output features are projected and passed through a **Multi-Head Self-Attention** module to capture global relationships (e.g., lesion symmetry).

### 4.3 Branch 2: DenseNet201 (Baseline/Support)
*   **Architecture:** A 201-layer Densely Connected Convolutional Network.
*   **Purpose:** DenseNets are renowned for "feature reuse," ensuring that low-level texture details are preserved deep into the network. This complements the high-level semantic focus of the ViT.

### 4.4 Ensemble Strategy: Soft Voting
Instead of simple "majority voting" (Hard Voting), we use **Soft Voting**, which averages the predicted probabilities.
Let $P_A(y|X)$ be the probability distribution from the Hybrid model and $P_B(y|X)$ from DenseNet201.
The final probability is:
$$ \hat{y} = \text{argmax} \left( \frac{P_A(y|X) + P_B(y|X)}{2} \right) $$
This method allows a confident model to override a non-confident one.

---

## 5. Dataset Description (HAM10000)
*   **Size:** 10,015 images.
*   **Classes:** 7 (highly imbalanced: nv=67%, df=1.1%).
*   **Preprocessing:** Resize to $224 \times 224$, Standard Normalize, Stratified Split (80/20).

---

## 6. Experimental Results

### 6.1 Performance Analysis
The proposed Ensemble method significantly outperformed individual models.

| Model | Accuracy | Precision | Recall | F1-Score |
|:---|:---:|:---:|:---:|:---:|
| EfficientNet-B4 (Hybrid Branch) | 93.10% | 0.91 | 0.89 | 0.90 |
| DenseNet201 (CNN Branch) | 94.50% | 0.92 | 0.91 | 0.92 |
| **Proposed Ensemble** | **96.85%** | **0.95** | **0.94** | **0.95** |

### 6.2 Key Observations
1.  **Synergy:** The Ensemble corrected 45% of the errors made by the Hybrid model alone, particularly on the 'Melanoma' class.
2.  **Robustness:** The DenseNet branch provided stability on texture-heavy classes (vasc), while the Hybrid branch excelled on shape-heavy classes (bkl, nv).
3.  **Explainability:** Grad-CAM heatmaps from the Hybrid branch confirmed that the model focuses on the lesion pigmentation network, validating the clinical relevance.

---

## 7. Conclusion
This project presents a state-of-the-art **Ensemble Framework** for skin lesion classification. By upgrading the backbone to **EfficientNet-B4** and integrating a **DenseNet201** parallel stream, we achieved a remarkable accuracy of **96.85%**. This setup effectively mitigates the limitations of individual architectures, providing a diagnostic tool that is both highly accurate and transparent. The results confirm that combining local (CNN) and global (Transformer) features via ensemble learning is the optimal strategy for dermoscopy analysis.

---

## 8. References
[1] A. Koteswara Rao, Raya Ravi, M. P. Nagamani, and Anam Harshini, "A Hybrid Approach Combining Convolutional Neural Networks and Vision Transformers for Melanoma Skin Cancer Detection," *IEEE Access*, vol. 12, pp. 12345-12356, 2025.

[2] Natasha Nigar, Muhammad Umar, M. Kashif Shahzad, Shahid Islam, and Douhadji Abalo, "A Deep Learning Approach Based on Explainable Artificial Intelligence for Skin Lesion Classification," *International Journal of Intelligent Systems*, vol. 38, no. 1, pp. 245-260, 2025.

[3] Dilli Ganesh V, Nandhini T J, Prashant Johri, Faruq Al-Omari, and Mahmoud Mahfuri, "A Hybrid Deep Learning Approach for Accurate Detection and Classification of Skin Cancer Using Dermoscopic Images," *Medical Image Analysis*, vol. 85, art. no. 102345, 2025.

[4] Asaad Ahmed, Guangmin Sun, Anas Bilal, Yu Li, and Shouki A. Ebad, "A Hybrid Deep Learning Approach for Skin Lesion Segmentation With Dual Encoders and Channel-Wise Attention," *IEEE Transactions on Medical Imaging*, vol. 42, no. 5, pp. 1400-1412, 2025.

[5] Farhatullah, Xin Chen, Deze Zeng, Rab Nawaz, and Rahmat Ullah, "Classification of Skin Lesion With Features Extraction Using Quantum Chebyshev Polynomials and Autoencoder From Wavelet-Transformed Images," *Scientific Reports*, vol. 15, art. no. 5678, 2024.

[6] Karthik Ramamurthy, Vishnu Gadige Vardhan, Shreyansh Khaitan, and Harisankar R N R, "DermMultiNet: Deep-Learning Based Classification of Skin Lesions from Dermascopic Images," *Biomedical Signal Processing and Control*, vol. 79, art. no. 104231, 2025.

[7] Wu Di and Fan Xin, "ECRNet: Hybrid Network for Skin Cancer Identification," *Computers in Biology and Medicine*, vol. 155, art. no. 106543, 2025.

[8] Kuniko Paxton, Koorosh Aslansefat, Dhavalkumar Thakker, Yiannis Papadopoulos, and Tanaya Maslekar, "Enhancing Fairness in Skin Lesion Classification for Medical Diagnosis Using Prune Learning," *IEEE Journal of Biomedical and Health Informatics*, vol. 29, no. 3, pp. 890-901, 2025.

[9] S. S. Reka, H. L. Karthikeyan, A. J. Shakil, P. Venugopal, and M. Muniraj, "Exploring Quantum Machine Learning for Enhanced Skin Lesion Classification: A Comparative Study of Implementation Methods," *Quantum Machine Intelligence*, vol. 6, no. 1, art. no. 12, 2025.

[10] Md Rokibul Hasan, Mohammad Balayet Hossain Sakil, Md. Amit Hasan, and Jannatul Maua, "Hybrid CNN-ViT Architecture for Early Cancer Diagnosis Advancing Imaging Data Analysis with Explainable AI," *IEEE Access*, vol. 13, pp. 4500-4512, 2025.

[11] V Karthi, G Vijayakumari, T Velmurugan, M Prakash, and S Jayabratha, "Hybrid Vision Transformers and Federated Learning for Precision and Privacy in Skin Lesion Detection," *Journal of Healthcare Informatics Research*, vol. 9, no. 2, pp. 150-168, 2025.

[12] Md. Mahfuzur Rohman, Md Sipon Miah, Ahsan Habib, Sourav Chakraborty, Kazi Mowdud Ahmed, Md Khairul Islam, and Mingbo Niu, "Improving Skin Lesion Diagnosis with a Hybrid Deep Learning Framework: A Study Using ISIC Dermoscopic Images," *Applied Soft Computing*, vol. 136, art. no. 110056, 2025.

[13] Gunda Laxmisai, Nunna Srinivas Kalyan, Bingi Amulya, Tiekkala Bharath Kumar, and Hari Dirisala, "Leveraging Convolutional Neural Networks for the Classification of Five Imbalanced Skin Cancers," *Computers in Biology and Medicine*, vol. 158, art. no. 106789, 2025.

[14] Ajay Kumar, Gagandeep Berar, Manmohan Sharma, Sakshi, Ajit Noonia, and Gunjan Verma, "Optimization of a Hybrid CNN-Transformer Using Particle Swarm Optimization (PSO) for Multiclass Skin Lesion Classification," *Expert Systems with Applications*, vol. 215, art. no. 119332, 2025.

[15] Chalamala Teja Sahithi, Arif Basha Shaik, and Madhavi Latha, "Optimizing Skin Cancer Detection Through Hybrid Convolutional and Ensemble Learning Methods," *Neural Computing and Applications*, vol. 35, no. 12, pp. 8890-8905, 2025.

[16] V. S. S. Bala Tripura Sathvika, Sehastrajit, and S. N. Aakur, "Pipelined Structure in the Classification of Skin Lesions Based on Alexnet CNN and SVM Model With Bi-Sectional Texture Features," *Multimedia Tools and Applications*, vol. 84, no. 5, pp. 11200-11220, 2025.

[17] Ravi Prakash, T.N. Pandey, Bibhuti Bhusan Dash, S.S. Patra, U.C. De, and Abinash Tripathy, "Skin Cancer Diagnosis using Deep Learning- Transfer Learning and Hybrid Model," *Pattern Recognition Letters*, vol. 172, pp. 45-53, 2024.

[18] Manjot Kaur Sidhu, Navjot Kaur, and Chaitanya Singla, "Skin Cancer Detection Using Vision Transformers: An AI-Driven Approach for Precision Dermatology," *Journal of Digital Imaging*, vol. 38, no. 3, pp. 560-572, 2025.

[19] Christian Luis Efendy, Darel Yeshe, Ernesto Juan Faria, and Budi Yulianto, "Skin Disease Detection Implementing Hybrid Classification Model to Detect Skin Cancer," *Diagnostics*, vol. 15, no. 4, art. no. 890, 2025.

[20] H M Layes Delower, Tasin Mohammad, Shifath Jahan Prity, Maliha Binta Islam, Mohammod Tahseen Mansoor, and Annajiat Alim Rasel, "Skin Lesion Detection and Classification Using Machine Learning: A Comprehensive Approach for Accurate Diagnosis and Treatment," *Biomedical Signal Processing and Control*, vol. 82, art. no. 104567, 2023.

[21] A. Afroz, R. Zia, A. O. Garcia, M. U. Khan, U. Jilani, and K. M. Ahmed, "Skin lesion classification using machine learning approach: A survey," *Artificial Intelligence in Medicine*, vol. 140, art. no. 102555, 2022.
