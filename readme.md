# I-JEPA for Image Retrieval

Benchmarking self-supervised features on Oxford5k and Paris6k

> can a model that was never trained contrastively still retrieve well?

built on top of [JEPA-exploration](https://github.com/Rahulrayy/JEPA-exploration), which covers I-JEPA feature visualization and patch embedding analysis.

---

## Overview

this project benchmarks I-JEPA (Image Joint-Embedding Predictive Architecture) as a frozen feature extractor for image retrieval, comparing it against CLIP and ResNet-50 on the Oxford5k and Paris6k landmark retrieval benchmarks. the pipeline is the standard IR setup: extract representations, index them with FAISS, retrieve by cosine similarity, evaluate with mAP and Recall at K.

the motivation is straightforward. most high-performing image retrieval systems depend on either contrastive pretraining (CLIP, DINO) or supervised embeddings (fine-tuned ResNets). contrastive models need paired data and negative sampling. supervised models need labels. I-JEPA uses neither. it trains purely by predicting the representations of masked image regions with no negative pairs and no labels. the question is whether that learning objective produces embeddings structured enough for retrieval.

---

## Background

### I-JEPA

I-JEPA (Assran et al., 2023) trains a Vision Transformer by predicting target encoder representations of masked image patches. a context encoder sees a partially masked image and a predictor uses those representations along with positional information to predict what the target encoder would produce for the masked regions. prediction happens entirely in representation space rather than pixel space, which forces the model to produce semantically meaningful features rather than memorizing low-level textures.

the paper shows strong results on ImageNet linear probing and semi-supervised evaluation. importantly, Assran et al. note that I-JEPA representations require a more involved adaptation mechanism for semantic tasks and that off-the-shelf linear probing is a weaker setting for I-JEPA than for contrastive methods, because the training objective does not explicitly push similar images together in embedding space.

### CLIP

CLIP (Radford et al., 2021) trains a joint image-text embedding model on 400 million image-text pairs using a contrastive objective. matching image-text pairs are pulled together in embedding space and non-matching pairs are pushed apart. this directly structures the embedding space for similarity-based retrieval.

### Oxford5k and Paris6k

Oxford5k (Philbin et al., 2007) contains 5062 database images of Oxford landmarks with 55 query images across 11 landmarks. Paris6k contains 6412 images of Paris landmarks with 55 queries. both datasets use three-tier relevance annotation (good, ok, junk) where good and ok count as relevant and junk images are excluded from evaluation. the standard metric is mean average precision (mAP).

### FAISS

FAISS (Johnson et al., 2019) is used for similarity search. this project uses the exact inner product index (FlatIP) which performs exhaustive cosine similarity search. given that Oxford5k has only 5063 images, approximate search is unnecessary.

---

## Method

### feature extraction

three models are used as frozen feature extractors with no fine-tuning on any retrieval data.

**I-JEPA** uses a ViT-H/14 checkpoint pretrained on ImageNet-1K loaded in HuggingFace format (model.safetensors + config.json). embeddings are extracted by mean-pooling the patch tokens, giving a 1280-dimensional vector per image. TRANSFORMERS_OFFLINE is set to prevent hub lookups during loading.

**CLIP** uses ViT-B/32 loaded via the official OpenAI CLIP library with its own preprocessing pipeline. embeddings are 512-dimensional.

**ResNet-50** uses IMAGENET1K_V1 weights from torchvision with the final fc layer removed. embeddings are 2048-dimensional global average pooled features.

all embeddings are L2 normalized before indexing so inner product equals cosine similarity.

### evaluation protocol

the standard Oxford5k evaluation protocol is followed exactly. for each of the 55 queries the query image is removed from ranked results, junk images are excluded from the rank counter but do not count as errors, and average precision is computed over the remaining ranked list. mAP is the mean over all 55 queries.

query image names are read from inside the ground truth query text files (each file contains a line of the form `oxc1_imagename x1 y1 x2 y2`) rather than derived from the filename stem.

### alpha query expansion

after a first-pass retrieval the query embedding is averaged with its top-k retrieved embeddings weighted by cosine similarity raised to alpha=3.0 (Chum et al., 2011). the expanded query is used for a second-pass retrieval. this is an unsupervised reranking technique that works by assuming the top results are mostly relevant and refining the query toward their centroid.

---

## Results

### main results

| model | oxford5k mAP | paris6k mAP |
|---|---|---|
| I-JEPA ViT-H/14 | 0.1822 | 0.3161 |
| CLIP ViT-B/32 | 0.4884 | 0.6555 |
| ResNet-50 | 0.3706 | 0.5707 |

### oxford5k vs paris6k

![oxford vs paris mAP comparison](outputs/figures/oxford_vs_paris.png)

all three models perform better on Paris6k than Oxford5k. Paris images tend to be cleaner and less occluded which benefits all models. the relative ordering is unchanged across both datasets. the CLIP to I-JEPA gap is 0.307 on oxford and 0.339 on paris, showing the gap is consistent.

### per-query AP on oxford5k

![per query AP oxford5k](outputs/figures/per_query_ap_oxford.png)

I-JEPA is not uniformly bad. it performs best on the radcliffe camera queries where AP ranges from 0.58 to 0.70, which is well above its average of 0.18. it performs worst on cornmarket queries where AP is around 0.01 to 0.02. the per-query bar chart sorted by I-JEPA AP makes this pattern visible: there is a clear left-to-right improvement that does not track consistently with CLIP.

### per-landmark breakdown

![landmark AP breakdown](outputs/figures/landmark_ap.png)

averaging AP per landmark reveals the pattern more cleanly. radcliffe camera and hertford show the smallest gap between CLIP and I-JEPA. both landmarks have strong distinctive geometry (the radcliffe camera is a circular domed building, hertford has a recognizable bridge) that patch-level features can capture without semantic understanding. cornmarket, ashmolean, and keble show the largest gaps, all being scenes where retrieval requires understanding what kind of place it is rather than matching low-level structure.

### CLIP vs I-JEPA gap per query

![clip ijepa gap](outputs/figures/clip_ijepa_gap.png)

the gap chart shows that I-JEPA never beats CLIP by more than 0.1 AP on any query. CLIP beats I-JEPA by more than 0.1 AP on 47 out of 55 queries. the landmark pattern from above is visible here too with radcliffe camera and hertford clustered at the low-gap end.

### qualitative retrieval examples

the following grids show top-5 retrieval results for the same query across all three models. green border means relevant, red means irrelevant, blue border is the query.

**query 1**
![retrieval grid query 1](outputs/figures/grid_all_souls_1.png)

**query 2**
![retrieval grid query 2](outputs/figures/grid_all_souls_2.png)

**query 3**
![retrieval grid query 3](outputs/figures/grid_all_souls_3.png)

I-JEPA tends to retrieve architecturally similar but incorrect buildings. CLIP retrieves the correct building even across large viewpoint and lighting changes. this is consistent with the training objectives: I-JEPA captures the general character of stone gothic architecture but not which specific building it is.

### alpha query expansion

![AQE effect](outputs/figures/aqe_effect.png)

| model | before AQE | after AQE | delta |
|---|---|---|---|
| I-JEPA | 0.1381 | 0.1400 | +0.0019 |
| CLIP | 0.4059 | 0.4171 | +0.0112 |
| ResNet-50 | 0.3062 | 0.3172 | +0.0110 |

AQE helps CLIP and ResNet by about +0.011 each but barely moves I-JEPA (+0.002). this is a meaningful result because it shows the problem with I-JEPA is not just a scoring threshold issue. AQE works by assuming the top retrieved images are mostly relevant and using them to refine the query direction. for CLIP and ResNet this assumption holds well enough that expansion improves retrieval. for I-JEPA the top results are mostly irrelevant so expansion pulls the query further away from the relevant images rather than toward them. this confirms that I-JEPA's embedding space is not structured for visual similarity retrieval at a fundamental level.

### embedding dimension vs performance

![dim vs mAP](outputs/figures/dim_vs_map.png)

I-JEPA produces 1280-dimensional embeddings, CLIP 512-dimensional, ResNet-50 2048-dimensional. there is no correlation between dimensionality and retrieval performance. what matters is how the embedding space is structured relative to visual similarity, not the raw dimension count.

---

## Why I-JEPA Underperforms

the result makes sense from first principles. CLIP is trained with an explicit contrastive loss where similarity in embedding space is the training signal. ResNet-50 is trained with cross-entropy on ImageNet classes which indirectly clusters images by semantic category. I-JEPA is trained to predict masked patch representations within a single image, and nothing in this objective pushes visually similar images toward each other in embedding space.

Assran et al. acknowledge this directly. the paper notes that I-JEPA is particularly strong at low-level and local tasks (object counting, depth prediction) and requires fine-tuning for semantic classification. landmark retrieval is essentially a semantic instance matching task, which is the setting where I-JEPA's training objective provides the least benefit.

the AQE result adds to this picture. the fact that expanding the query does not help I-JEPA suggests the retrieval failures are not concentrated near the relevance threshold but are distributed throughout the ranked list. the relevant images are simply not in the neighbourhood of the query in I-JEPA's embedding space.

---

## Limitations

the I-JEPA checkpoint is in HuggingFace format (ViT-H/14, 224px, 1280-dim) because Meta's original .pth checkpoint was too large. the HuggingFace checkpoint has 256 position embeddings with no cls token, which required using AutoModel rather than timm. this is handled correctly in the code.

all images are resized to 224x224, discarding the high-resolution detail in the original Oxford5k images (typically 1024px or larger). running I-JEPA at 448px resolution could improve results, particularly for detail-sensitive queries.

evaluation uses the original Oxford5k ground truth rather than the revisited annotations (Radenovic et al., 2018). numbers here are not directly comparable to papers using the revisited benchmark.

---

## References

Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., and Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. CVPR 2023.

Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., and Sutskever, I. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.

Philbin, J., Chum, O., Isard, M., Sivic, J., and Zisserman, A. (2007). Object Retrieval with Large Vocabularies and Fast Spatial Matching. CVPR 2007.

Johnson, J., Douze, M., and Jegou, H. (2019). Billion-Scale Similarity Search with GPUs. IEEE Transactions on Big Data.

Radenovic, F., Iscen, A., Tolias, G., Avrithis, Y., and Chum, O. (2018). Revisiting Oxford and Paris: Large-Scale Image Retrieval Benchmarking. CVPR 2018.

Chum, O., Mikulik, A., Perdoch, M., and Matas, J. (2011). Total Recall II: Query Expansion Revisited. CVPR 2011.

---

## Steps to Replicate

### 1. environment setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install timm faiss-gpu matplotlib scikit-learn tqdm pyyaml pandas numpy pillow
pip install git+https://github.com/openai/CLIP.git
pip install transformers
```

replace cu121 with your CUDA version (check with `nvidia-smi`). use `faiss-cpu` if faiss-gpu fails on windows.

### 2. create folder structure

```powershell
New-Item -ItemType Directory -Force -Path data/oxford5k/images, data/oxford5k/gt_files, data/paris6k/images, data/paris6k/gt_files, checkpoints, src, outputs/embeddings, outputs/results, outputs/metrics, outputs/indices, outputs/figures, notebooks, report
```

### 3. download datasets

oxford5k

```powershell
$client = New-Object System.Net.WebClient
$client.DownloadFile("https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/oxbuild_images.tgz", "data/oxford5k/oxbuild_images.tgz")
tar -xzf data/oxford5k/oxbuild_images.tgz -C data/oxford5k/images/
$client.DownloadFile("https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/gt_files_170407.tgz", "data/oxford5k/gt_files.tgz")
tar -xzf data/oxford5k/gt_files.tgz -C data/oxford5k/gt_files/
```

paris6k

```powershell
$client.DownloadFile("https://www.robots.ox.ac.uk/~vgg/data/parisbuildings/paris_1.tgz", "data/paris6k/paris_1.tgz")
$client.DownloadFile("https://www.robots.ox.ac.uk/~vgg/data/parisbuildings/paris_2.tgz", "data/paris6k/paris_2.tgz")
$client.DownloadFile("https://www.robots.ox.ac.uk/~vgg/data/parisbuildings/paris_120310.tgz", "data/paris6k/gt_files.tgz")
tar -xzf data/paris6k/paris_1.tgz -C data/paris6k/images/
tar -xzf data/paris6k/paris_2.tgz -C data/paris6k/images/
tar -xzf data/paris6k/gt_files.tgz -C data/paris6k/gt_files/
```

paris images extract into a nested `paris/` subfolder, flatten them

```powershell
Get-ChildItem data/paris6k/images/paris -Recurse -Filter "*.jpg" | Move-Item -Destination data/paris6k/images/
```

### 4. I-JEPA checkpoint

place the HuggingFace I-JEPA checkpoint files in the `checkpoints/` folder

```
checkpoints/
    model.safetensors
    config.json
```

### 5. copy source files into src/

```
src/model_utils.py
src/feature_extraction.py
src/index.py
src/evaluate.py
src/visualize_results.py
src/per_query_analysis.py
src/reranker.py
```

### 6. extract features

oxford5k

```powershell
python src/feature_extraction.py -models ijepa clip resnet50 -ijepa_checkpoint checkpoints/model.safetensors
```

paris6k

```powershell
python src/feature_extraction.py -models ijepa clip resnet50 -ijepa_checkpoint checkpoints/model.safetensors -image_dir data/paris6k/images -output_dir outputs/embeddings_paris
```

### 7. build indices

```powershell
python src/index.py
python src/index.py -embeddings_dir outputs/embeddings_paris -output_dir outputs/indices_paris
```

### 8. evaluate

```powershell
python src/evaluate.py
python src/evaluate.py -indices_dir outputs/indices_paris -embeddings_dir outputs/embeddings_paris -gt_dir data/paris6k/gt_files -output_dir outputs/metrics_paris
```

### 9. per-query analysis and figures

```powershell
python src/per_query_analysis.py
```

### 10. query expansion

```powershell
python src/reranker.py -model ijepa
python src/reranker.py -model clip
python src/reranker.py -model resnet50
```

### 11. qualitative grids

```powershell
python src/visualize_results.py -model ijepa
python src/visualize_results.py -model clip
python src/visualize_results.py -model resnet50
```

### 12. notebook

```powershell
jupyter notebook
```

open `notebooks/analysis.ipynb` and run all cells. figures save to `outputs/figures/` automatically.