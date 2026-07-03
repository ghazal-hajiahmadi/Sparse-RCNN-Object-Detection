# Sparse R-CNN: End-to-End Object Detection with Learnable Proposals

This repository contains a PyTorch implementation and detailed architectural exploration of **Sparse R-CNN**, a purely sparse end-to-end object detection framework. Unlike dense detectors (e.g., RetinaNet, YOLO) or dense-to-sparse two-stage frameworks (e.g., Faster R-CNN), Sparse R-CNN eliminates the need for Region Proposal Networks (RPN) and non-differentiable anchor generation by utilizing a fixed set of **Learnable Proposal Boxes** and proposal features.

---

## 1. Overview & Key Contributions
Standard object detectors rely heavily on thousands of hand-crafted anchors or dense spatial grids, leading to significant computational overhead and class-imbalance during training. The primary objectives of this implementation are:
* To implement **Learnable Proposal Boxes ($N=20$)** initialized randomly/centrally that dynamically learn bounding box coordinates and object features directly from data.
* To construct an **Iterative Refinement Pipeline** (across 3 cascading stages) that progressively refines proposal coordinates and classification features.
* To implement optimal **Bipartite Matching** via the **Hungarian Algorithm** for exact one-to-one label assignment between predictions and Ground Truths (GT), eliminating post-processing heuristics like Non-Maximum Suppression (NMS) during training.
* To optimize a multi-task loss function combining **Focal Loss** (for classification) and **$L_1$ / Generalized IoU (GIoU) Loss** (for bounding box regression).

---

## 2. Methodology & Architecture

### Data Preparation & Pipeline
* A synthetic, multi-class object detection dataset with known bounding box coordinates ($x_{\min}, y_{\min}, x_{\max}, y_{\max}$) was constructed to rigorously test spatial convergence and refinement stages.
* Custom PyTorch `Dataset` and `DataLoader` pipelines were implemented with custom collate functions to handle variable numbers of objects per image efficiently.

### Sparse R-CNN Core Components
1. **Learnable Proposal Boxes & Features:** Instead of enumerating anchors over feature maps, the model initializes a small, fixed set of proposal bounding boxes ($N=20$) and corresponding latent feature vectors ($D=256$) that act as learnable parameters optimized via backpropagation.
2. **Iterative Bounding Box Refinement:** A 3-stage cascade head processes the extracted ROI features. At each stage $k$:
   * **Dynamic Head:** Computes self-attention over proposal features and cross-attention with feature maps.
   * **Box Refinement:** Predicts residual offsets ($\Delta x, \Delta y, \Delta w, \Delta h$) added to the box coordinates from stage $k-1$.
3. **Hungarian Bipartite Matching:** Assigns predictions to Ground Truth boxes by minimizing a global matching cost:
   $$\mathcal{L}_{\text{match}} = \lambda_{\text{cls}} \mathcal{L}_{\text{Focal}}(p_i, c_j) + \lambda_{L1} \mathcal{L}_{L1}(b_i, g_j) + \lambda_{\text{GIoU}} \mathcal{L}_{\text{GIoU}}(b_i, g_j)$$

---

## 3. Training & Refinement Analysis

During training, the evolution of the Learnable Proposal Boxes highlights the distinct behavior of the sparse detection paradigm:

* **Before Training (Stage 0):** The 20 proposal boxes exhibit random distribution or centralized clustering with low confidence scores, representing a complete lack of spatial awareness.
* **After Iterative Refinement (Stage 3):** Through the cascade refinement architecture, the proposal boxes converge tightly onto Ground Truth boundaries. Proposals falling on background/empty regions are dynamically penalized by the Focal Loss, receiving near-zero classification scores and are filtered out, leaving precise, high-confidence bounding boxes.

### Optimization & Hyperparameters
* **Optimizer:** Adam Optimizer with learning rate $\text{lr} = 10^{-4}$ and weight decay regularization.
* **Loss Weights:** Balanced weighting between classification ($\lambda_{\text{cls}}$) and geometric regression ($\lambda_{L1}, \lambda_{\text{GIoU}}$) to prevent bounding box collapse.
* **Refinement Stages:** Demonstrated clear loss reduction and mAP (Mean Average Precision) improvement across successive refinement stages.

---

## Repository Structure
```text
├── Sparse R-CNN.ipynb          # Complete PyTorch implementation, pipeline & training loop
├── README.md                   # Project documentation
