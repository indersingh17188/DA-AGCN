# 🌐 DA-AGCN: Domain Adaptive Graph Convolutional Networks for Multi-label Image Classification

> Official PyTorch implementation of our paper:  
> **[Multi-label image classification using adaptive graph convolutional networks: From a single domain to multiple domains](https://www.sciencedirect.com/science/article/pii/S1077314224001437)**  
> Inder Pal Singh, Oyebade Oyedotun, Enjie Ghorbel and Djamila Aouada  
> *CVIU 2024*  

---

## 📚 Citation
- 📘 **DA‑AGCN (CVIU 2024)**
```bash
@article{SINGH2024104062,
title = {Multi-label image classification using adaptive graph convolutional networks: From a single domain to multiple domains},
journal = {Computer Vision and Image Understanding},
volume = {247},
pages = {104062},
year = {2024},
issn = {1077-3142},
author = {Inder Pal Singh and Enjie Ghorbel and Oyebade Oyedotun and Djamila Aouada},
```
## ✨ Overview  

This work extends our earlier graph-based framework **[ML-AGCN (ICIP 2022)](https://orbilu.uni.lu/bitstream/10993/51776/1/ML_AGCN_Camera_Ready_ICIP_2022_InderPalSingh.pdf)** to the **cross-domain setting** by integrating **domain adaptation**. Building upon the use of **image-based feature embeddings** introduced in **[IML-GCN (AAAI 2022)](https://orbilu.uni.lu/bitstream/10993/49421/1/AAAI_IML_GCN__Camera_ready_.pdf)**, our proposed method — **DA-AGCN (Domain Adaptive Adaptive Graph Convolutional Network)** — addresses the critical challenge of **domain shift** in multi-label image classification.  

### 🌍 Why Domain Adaptation?  
- **Domain gap**: Deep models often degrade when trained on one dataset (source) but tested on another (target) due to differences in scene composition, style, resolution, or acquisition conditions.  
- This is particularly pronounced in **remote sensing (Earth Observation) datasets**, where domain shifts arise from varying geographical regions, imaging sensors, and environmental conditions.  
- Similarly, natural image benchmarks (e.g., VOC, Clipart, Cityscapes) include strong stylistic variations that test model generalization.  

### 🚀 DA-AGCN Contributions  
- **Adaptive Graph Convolutional Networks (AGCN):** preserve label dependencies through learnable attention and similarity-based graphs.  
- **Domain adversarial learning:** aligns latent feature spaces across domains, encouraging transferability while retaining discriminative power.  
- **Cross-domain evaluation:** systematic experiments across **Earth Observation datasets** (AID, UCM, DFC) and **natural image datasets** (VOC, Clipart, Cityscapes → FoggyCityscapes).  
- We also incorporate **VOC dataset** (introduced in ML-AGCN work) into the adaptation benchmarks, further demonstrating flexibility beyond remote sensing imagery.  

👉 Results show that **DA-AGCN reduces the domain gap significantly**, achieving superior cross-domain mAP compared to non-adaptive baselines.  

<p align="center">  
  <img src="docs/arch_da_new.png" width="750"><br>  
  <em>Fig. 1 - DA-AGCN framework: combining adaptive graph learning with domain adversarial alignment for cross-domain multi-label classification.</em>  
</p>  
---

## 📂 Repository Structure
```
├── da_agcn.py           # Main training/evaluation script
├── utils.py             # Dataset + model utilities
├── datasets/            # Dataset loaders (AID, UCM, VOC, COCO, etc.)
├── data/                # Contains PCA features & adjacency graphs
│   ├── AID/
│   │   ├── aid_PCA.pkl
│   │   ├── AID_adj.pkl
│   ├── UCM/
│   │   ├── ucm_PCA.pkl
│   │   ├── UCM_adj.pkl
│   └── ...
└── src/                 # Helper functions, models, and loss functions
```

- **`datasets/`**: Implements dataset-specific PyTorch loaders.  
- **`data/`**: Each dataset folder stores  
  - **image embeddings (PCA features)**  
  - **graph adjacency matrices (`*_adj.pkl`)**.  

---

## 🧰 Environment / Setup

Use a lightweight Python venv:

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
```

Install PyTorch that matches your CUDA (pick one):

```bash
# CUDA 12.1
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.3.1 torchvision==0.18.1
# CUDA 11.8
# pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.3.1 torchvision==0.18.1
# CPU only
# pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1 torchvision==0.18.1
```

Then the rest (Python 3.8-friendly pins):

```bash
pip install numpy==1.24.4 pandas==2.0.3 scikit-learn==1.3.2 \
            pillow==10.4.0 matplotlib==3.7.5 tqdm==4.66.4 \
            opencv-python==4.10.0.84 cython>=0.29.36 \
            "pycocotools>=2.0.7; sys_platform != 'win32'" \
            "pycocotools-windows>=2.0.0.2; sys_platform == 'win32'"
```

> **InPlaceABN** (optional, for TResNet variants using it) compiles a CUDA extension and needs a CUDA toolkit (`nvcc`):
>
> ```bash
> export TORCH_CUDA_ARCH_LIST="8.6"   # e.g., 7.5=T4/2080Ti, 8.0=A100, 8.6=RTX30xx, 8.9=RTX40xx
> pip install -vvv git+https://github.com/mapillary/inplace_abn.git
> ```

---

## 🗂️ Download Datasets

For **cross-domain evaluation**, we use both **natural image datasets** and **earth observation datasets**.  
Please download the datasets individually and organize them in the required format.

---

### 🏞️ Natural Image Datasets (PASCAL VOC 2007 & Clipart 1k)

- Both datasets cover **20 object categories**.  
- **VOC 2007** contains real-world images, while **Clipart 1k** contains clipart-style images of the same objects.  
- Download VOC 2007 from [Kaggle](https://www.kaggle.com/datasets/zaraks/pascal-voc-2007?resource=download).  
- Clipart 1k can be downloaded from commonly available research archives.  

<p align="center">
  <img src="docs/voc-clipart.png" width="900">
</p>

---

### 🛰️ Earth Observation Datasets (AID, UCM, DFC)

- These datasets vary significantly due to different capturing devices (**drones vs. satellites**) and sensor characteristics (**spectral resolutions, densities, etc.**).  
- Each dataset comes with **ground-truth multi-label annotations**.  

<p align="center">
  <img src="docs/AID-dataset.png" width="900">
</p>

| Dataset | Multi-labels File |
|---------|------------------|
| **DFC** | [Download](https://drive.google.com/file/d/1QFST5ffTbjAQBHux5iQzd551AypcYPEo/view?usp=sharing) |
| **AID** | [Download](https://drive.google.com/file/d/1MyX8oslkSYdOt1JN0-bXbR4IgDjNWfRt/view?usp=drive_link) |
| **UCM** | [Download](https://drive.google.com/file/d/12Owj37JOgHYVfsuZM02wVQbrnR4V5Qnl/view?usp=sharing) |

**Directory structure example (AID):**
```
data/AID/
│── images_tr/         # training images
│── images_test/       # test images
│── multilabels.csv    # ground truth file
```

Repeat the same structure for **UCM** and **DFC**.

---

### 🌆 Other Supported Datasets

We also support **Cityscapes ↔ FoggyCityscapes** and **COCO ↔ HazyCOCO** pairs for cross-domain adaptation tasks.

<p align="center">
  <img src="docs/cityscape-foggy.png" width="692">
  <img src="docs/coco-hazycoco.png" width="480">
</p>

## 🚀 Training

### ✅ Pretrained Weights
- Download [TResNet pretrained weights](https://github.com/Alibaba-MIIL/TResNet).  
- Place them under:  
  ```
  data/models/pretrained/tresnet_m_miil_21k.pth
  ```

### 🚀 Run Training

To train DA-AGCN, specify the **source dataset (-s)** and the **target dataset (-t)** along with the corresponding directories, graph, and feature files.

---

#### Example: **AID → UCM**
```bash
python da_agcn.py   -s AID -t UCM   -s-dir /data_dir_for_AID   -t-dir /data_dir_for_UCM   --feature-path data/AID/node_features_AID_PCA.pkl   --graph-path data/AID/AID_adj.pkl
```

---

#### Other Supported Settings

| Source (-s) | Target (-t) | Notes |
|-------------|-------------|-------|
| UCM | AID | Standard run with UCM features/graphs |
| AID | DFC | Use **6-label** versions of PCA + adjacency files |
| UCM | DFC | Use **6-label** versions of PCA + adjacency files |
| VOC | Clipart | Use VOC adjacency + feature files |
| Clipart | VOC | Use Clipart adjacency + feature files |

> ⚠️ **Note:** For **DFC-related experiments**, redirect the graph and node feature paths to the **6-label versions**, e.g.:
> ```bash
> --feature-path data/AID/node_features_AID_PCA_6.pkl > --graph-path data/AID/AID_adj_6.pkl
> ```


## 📊 Results
### Quantitative Results
<p align="center">
  <img src="docs/result_aid_ucm.png" width="800">
</p>
<p align="center">
  <img src="docs/aiddfcucm.png" width="800">
</p>
<p align="center">
  <img src="docs/vocclipart.png" width="800">
</p>

## 🎨 Qualitative Results
<p align="center">
  <img src="docs/qual_voc_multi.png" width="1200">
</p>



## 🙌 Acknowledgements and Resources
>This research was partially funded by the **Luxembourg National Research Fund (FNR)**, grant references **BRIDGES2020/IS/14755859/ MEET-A/Aouada**. For the purpose of open access, and in fulfillment of the obligations arising from the grant agreement, the author has applied a Creative Commons Attribution 4.0 International (CC BY 4.0) license to any Author Accepted Manuscript version arising from this submission.  

We thank the authors of the following works that inspired and supported our research:  

- **ASL (ICCV 2021, Ridnik et al.):** 📄 [Paper](https://openaccess.thecvf.com/content/ICCV2021/html/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.html) · 💻 [Code](https://github.com/Alibaba-MIIL/ASL)  
- **ML-GCN (CVPR 2019, Chen et al.):** 📄 [Paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Chen_Multi-Label_Image_Recognition_With_Graph_Convolutional_Networks_CVPR_2019_paper.pdf) · 💻 [Code](https://github.com/chenzhao-zju/ML-GCN)  
- **TResNet (WACV 2021, Ridnik et al.):** 📄 [Paper](https://openaccess.thecvf.com/content/WACV2021/html/Ridnik_TResNet_High_Performance_GPU-Dedicated_Architecture_WACV_2021_paper.html)  
- **DA-MAIC (IEEE Transactions on Geoscience and Remote Sensing 2022 , Lin et al.):** 📄 [Paper](https://ieeexplore.ieee.org/abstract/document/9565219)  
- **Transfer Learning Library:** 💻 [Code](https://github.com/thuml/Transfer-Learning-Library)  
- **AID multi-label dataset :** 📄 [Paper](https://ieeexplore.ieee.org/document/8986556)  
- **UCM multi-label dataset :** 📄 [Paper](https://ieeexplore.ieee.org/document/8089668)  
- **DFC-15 multi-label dataset :** 📄 [Paper](https://www.sciencedirect.com/science/article/pii/S0924271619300243)  

### 📝 Our Related Work
We also build upon our previous contributions in multi-label image classification: 

- **IML-GCN (AAAI 2022, Singh et al.):** 📄 [Paper](https://orbilu.uni.lu/bitstream/10993/49421/1/AAAI_IML_GCN__Camera_ready_.pdf) · 💻 [Code](https://gitlab.com/uniluxembourg/snt/cvi2/phd/inder/iml-gcn)  

- **ML-AGCN (ICIP 2022, Singh et al.):** 📄 [Paper](https://orbilu.uni.lu/bitstream/10993/49421/1/AAAI_IML_GCN__Camera_ready_.pdf) · 💻 [Code](https://gitlab.com/uniluxembourg/snt/cvi2/phd/inder/iml-gcn)  

## License
This software is ©University of Luxembourg and is licensed under the Apache 2.0 license. See LICENSE.txt

---