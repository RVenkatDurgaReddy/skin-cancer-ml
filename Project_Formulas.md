# Non-Invasive Hybrid ViT-CNN for Skin Lesion Classification: Mathematical Formulas

This document outlines the key mathematical formulations used in the design, training, and evaluation of the Hybrid ViT-CNN model.

## 1. Data Preprocessing

### 1.1 Normalization
Images are normalized using channel-wise mean ($\mu$) and standard deviation ($\sigma$) to stabilize training. For a pixel value $x$:

$$
x_{norm} = \frac{x - \mu}{\sigma}
$$

**Values used (ImageNet):**
$$ \mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225] $$

## 2. Model Architecture Components

### 2.1 Convolution Operation (EfficientNet-B3 Backbone)
The fundamental operation for local feature extraction. For an input $X$, kernel $W$, and bias $b$:

$$
Y_{i,j} = \sum_{m} \sum_{n} W_{m,n} \cdot X_{i+m, j+n} + b
$$

### 2.2 Swish Activation Function
Used within EfficientNet for non-linearity:

$$
Swish(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

### 2.3 Patch Flattening (Feature Matrix Construction)
The CNN output feature map $F \in \mathbb{R}^{C \times H \times W}$ is projected and flattened into a sequence of patch embeddings $Z_0$:

$$
Z_0 = [x_p^1 E; x_p^2 E; \cdots; x_p^N E] + E_{pos}
$$

Where:
*   $N = H \times W$ is the number of patches (sequence length).
*   $E$ is the linear projection matrix.
*   $E_{pos}$ are the positional embeddings.

### 2.4 Self-Attention Mechanism (Transformer Encoder)
The core of the global context modeling. Input sequences are mapped to Query ($Q$), Key ($K$), and Value ($V$) matrices.

$$
Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Where:
*   $d_k$ is the dimension of the key vectors (scaling factor).
*   $\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$.

### 2.5 Multi-Head Attention
Calculates attention in parallel $h$ times to capture different relationships:

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O
$$

$$
\text{where } \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

## 3. Loss Function

### 3.1 Standard Cross-Entropy Loss
$$
L_{CE} = - \sum_{c=1}^{C} y_c \log(\hat{y}_c)
$$

### 3.2 Weighted Cross-Entropy Loss (Handling Imbalance)
To address the class imbalance in HAM10000, we assign a weight $w_c$ to each class (inversely proportional to its frequency).

$$
L_{Weighted} = - \sum_{c=1}^{C} w_c y_c \log(\hat{y}_c)
$$

Where class weight $w_c$ is typically:
$$
w_c = \frac{N_{total}}{C \cdot N_c}
$$

## 4. Ensemble Voting Mechanism (Soft Voting)

The final prediction combines probabilities from the Hybrid ViT model ($P_A$) and the DenseNet201 model ($P_B$).

$$
\hat{y}_{ensemble} = \text{argmax} \left( \frac{P_A(y|X) + P_B(y|X)}{2} \right)
$$

## 5. Explainable AI (Grad-CAM)

Gradient-weighted Class Activation Mapping (Grad-CAM) visualizes the regions of interest.

### 5.1 Neuron Importance Weights ($\alpha_k^c$)
We compute the gradient of the score for class $c$ ($y^c$) with respect to the feature map activations $A^k$:

$$
\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}
$$

### 5.2 Heatmap Generation ($L_{Grad-CAM}^c$)
A weighted combination of feature maps, passed through ReLU to keep only positive influences:

$$
L_{Grad-CAM}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)
$$

## 6. Evaluation Metrics

For the Multi-class classification task elements of the confusion matrix for a specific class $c$:
*   $TP_c$ (True Positive)
*   $TN_c$ (True Negative)
*   $FP_c$ (False Positive)
*   $FN_c$ (False Negative)

### 6.1 Accuracy
$$
\text{Accuracy} = \frac{\sum_{c} TP_c}{N_{total}}
$$

### 6.2 Precision (Positive Predictive Value)
$$
\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}
$$

### 6.3 Recall (Sensitivity)
Crucial for medical diagnosis (minimizing false negatives).
$$
\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}
$$

### 6.4 F1-Score
Harmonic mean of Precision and Recall.
$$
F1_c = 2 \cdot \frac{\text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}
$$
