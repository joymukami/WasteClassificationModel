# Waste Classification Model

A supervised, multi-class image classification project that identifies the type of waste in a photo (plastic, glass, metal, paper, organic and more). It combines three public-style waste datasets, prepares the data in a leakage-safe pipeline, compares a **Decision Tree** with a **Random Forest** on hand-crafted image features, and extends the work with a fine-tuned **EfficientNet-B3** CNN.

> **Status:** the notebook runs end to end in Google Colab. The figures below come from our own runs; re-run the notebook to reproduce them.

---

## Table of contents
1. [Project goal](#project-goal)
2. [Datasets](#datasets)
3. [Data preparation](#data-preparation)
4. [Models](#models)
5. [Results](#results)
6. [Key findings and limitations](#key-findings-and-limitations)
7. [Repository contents](#repository-contents)
8. [How to run](#how-to-run)
9. [Requirements](#requirements)
10. [Future work](#future-work)
11. [Authors](#authors)

---

## Project goal
Given a photo of an item of waste, predict its **material class** so it can be sorted correctly. The project also answers two practical questions: *how should the data be prepared*, and *are these datasets enough to avoid overfitting?*

**Learning type:** supervised, multi-class classification (the label is the class folder each image comes from).

## Datasets
Four image datasets were supplied from Google Drive. **Three are used.**

| ID | Content | Images | Notes |
|---|---|---|---|
| ds1 | 10 folders: battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, trash | 17,513 | Internet-style photos |
| ds2 | Images with **no class folders** | 6,040 | **Excluded:** supervised training needs labels |
| ds3 | 30 fine-grained household-waste folders (e.g. aerosol cans, glass food jars, plastic straws), each with `default` / `real_world` sub-folders | 15,000 | Merged into broad material classes |
| ds4 | E-waste, automobile wastes, battery waste, glass waste, light bulbs, metal waste, organic waste, paper waste, plastic waste | 11,522 on disk | Adds e-waste and automobile classes |

**Merging the datasets** is done by stacking (row-wise concatenation) the image lists, not by a key-based join, because the datasets share no identifier. Class names are harmonised with a synonym map (`LABEL_MAP`) plus keyword rules (`RULES`), so fine-grained folders such as `glass food jars` become the broad class `glass`.

**Final table after cleaning:** 15,726 images in **11 classes**: automobile, cardboard, e-waste, glass, hazardous, metal, organic, paper, plastic, textile, trash (each class capped at 1,500 images).

## Data preparation
All fitted steps are learned on the **training split only**, so nothing leaks from the test set.

| Problem | Decision | Why |
|---|---|---|
| Duplicate images | Exact-file removal (MD5 hash) | The same photo in train and test would inflate accuracy |
| Missing values | Unreadable images become `NaN` rows; **KNN imputation (k = 5)** | Tested against median imputation on masked values: KNN had the lower error |
| Outliers | **IQR capping (winsorising)**, not deletion | Waste photos vary legitimately; deleting rows would remove real minority examples |
| Skewed features | **Yeo-Johnson power transform** | Handles zeros and negatives, unlike a log transform |
| Variance purging | Drop near-constant features (scaled variance < 0.001) | They carry no signal |
| Feature purging | Drop one of any pair with \|r\| > 0.95 | Redundant features add noise |
| Categorical features | **One-hot encoding** (feature hashing not needed: only a few categories each) | Interpretable, no hash collisions |
| Target labels | `LabelEncoder` | |
| Class size | Drop classes < 20 images; cap at 1,500 | Stratification and balance |

**Feature extraction.** Each image is resized to 64×64 and summarised as **40 numeric + 3 categorical features**: colour statistics (RGB and HSV means/stds, colourfulness, hue/saturation/value histograms), texture and shape (brightness, contrast, sharpness, edge density, entropy, intensity skew) and file-level descriptors (width, height, aspect ratio, megapixels, file size, extension, channel mode, orientation).

**Dataset-fingerprint features removed.** Width, height, aspect ratio, megapixels, file size and all three categorical features describe *how a photo was stored*, not what it shows, so they let a model recognise the dataset. They are dropped before modelling, leaving **35 numeric features** (see [Key findings](#key-findings-and-limitations)).

## Models

| Model | Input | Setup |
|---|---|---|
| **Decision Tree** | 35 tabular features | `max_depth=12`, `min_samples_leaf=5`, balanced class weights |
| **Random Forest** | 35 tabular features | 150 trees, `min_samples_leaf=2`, balanced-subsample class weights |
| **EfficientNet-B3** (optional) | 300×300 pixels | ImageNet weights, top 50 layers fine-tuned, learning rate 3e-5, augmentation, early stopping, learning-rate reduction |

- Stratified **80/20 train/test split** (`random_state=42`); the CNN uses the same split.
- The tree models are compared with **3-fold cross-validation (macro-F1)**, and the winner is chosen by the CV score, not the test score.
- Overfitting is checked with the train-test gap, a learning curve, and **leave-one-dataset-out** testing (train on two datasets, test on the third).

## Results

| Model | Features | Random-split test accuracy | Leave-one-dataset-out (ds1 / ds3 / ds4) |
|---|---|---|---|
| Decision Tree | all 40 + 3 | 48.1% | n/a |
| Random Forest | all 40 + 3 | 60.3% (macro-F1 0.604) | 20.2% / 17.7% / 26.5% |
| Decision Tree | reduced (35) | about 36% | n/a |
| Random Forest | reduced (35) | about 51% | 25.2% / 20.8% / 30.0% |
| EfficientNet-B3 (fine-tuned) | pixels | about 73% (earlier run; re-run to confirm after the file-path fix) | not evaluated |

Chance level for 11 balanced classes is about 9%.

## Key findings and limitations
- **Random Forest beats a single Decision Tree** (higher CV score and test accuracy), as expected for an averaged ensemble.
- **Dropping the fingerprint features cost about 10 points** on the random split (60.3% → about 51%) but slightly improved accuracy on unseen datasets. Those features were inflating the original score, so the lower figure is the honest one.
- **Generalisation across datasets is weak for the feature-based models** (about 18–30% on a dataset they never saw). The datasets differ in style, backgrounds and class definitions, so "plastic" can look very different between sources.
- **Hand-crafted colour and texture features have a ceiling.** The CNN, which sees actual pixels, scored clearly higher than the Random Forest.
- **Extra CNN tricks gave no further gain:** unfreezing the whole backbone (about 73.0%) and test-time augmentation (about 73.3%) matched the simpler fine-tune (about 73.4%). The remaining limit is probably data and label quality, not model size.
- **Data quantity is adequate, variety is not.** There are roughly 1,000–1,500 images per class, but more varied sources, especially real-world photos for plastic, metal, glass and paper, would help most.
- Classes such as e-waste and automobile appear in only one dataset, so their scores may partly reflect that dataset's style and cannot be validated across datasets.
- **Data caveat:** file names repeat across folders in some datasets, so images must always be read from their original path; never re-map files by file name.

## Repository contents

```
.
├── APT_3025_Waste_Classification_Model_clean.ipynb   # the full notebook (Google Colab)
└── README.md
```

Backups written to Google Drive by the notebook (`My Drive/Machine Learning/waste_project_backup/`):

| File | Contents | Approx. size |
|---|---|---|
| `features_cache.pkl` | Extracted features, labels and sources for every image | 7 MB |
| `waste_model.pkl` | Trained scikit-learn pipeline and class names | 34 MB |
| `data_backup.zip` | All downloaded images in one archive | 7.5 GB |
| `waste_cnn.keras` | Fine-tuned EfficientNet-B3 (optional) | varies |

## How to run
The notebook is designed for **Google Colab**. Run the cells **one at a time** and never use "Run all": the download cell deletes and re-downloads every image.

**First run (fresh session)**

| Order | Cell | What it does |
|---|---|---|
| 1 | `%pip install` | Installs libraries (fresh runtime only) |
| 2 | **A** | Mounts Drive, imports, settings |
| 3 | **B** | Downloads ds1, ds3 and ds4 from Drive (wipes local copies first) |
| 4 | **D** | Zips the images to Drive (set `BACKUP_IMAGES = True` once, then back to `False`) |
| 5 | **C** | Builds and cleans the master table |
| 6 | **G** | Extracts and caches image features |
| 7 | Diagnostics 5a–5e | Missing values, skew, outliers, encoding |
| 8 | **DROP** | Removes fingerprint features |
| 9 | **H** | Trains and compares the Decision Tree and Random Forest, report, confusion matrix, leave-one-dataset-out |
| 10 | Learning curve, LODO table, summary, verdict | Overfitting evidence and a data-sufficiency verdict |
| 11 | **E** | Saves features and the trained model to Drive |
| 12 | Image restore, then **CNN** (optional) | Needs a GPU runtime |

**After a reset or for a presentation:** run **A → Restore → H**. The Restore cell reloads the saved features and re-applies the DROP step. Skip B, C, D and G. For the CNN, switch to a GPU runtime first, then run A → Restore → the image-restore cell → the CNN cell.

## Requirements
- Google account with access to the dataset folders on Drive
- Google Colab (GPU runtime for the CNN only)
- Python 3 with `pandas`, `numpy`, `scikit-learn`, `scipy`, `opencv-python-headless`, `Pillow`, `joblib`, `matplotlib`, `seaborn`; `tensorflow` for the CNN. Colab provides most of these; the first cell installs the rest.
- About 8 GB of free Drive space if you back up the images

## Future work
- Upload-and-predict interface: show the predicted class, a confidence score and whether the item is recyclable, reusable or organic. The model only predicts the material class, so the disposal advice would come from a hand-written lookup table.
- Leave-one-dataset-out evaluation for the CNN, to measure real-world generalisation.
- Collect more varied real-world photos for the weakest classes, and merge or redefine classes that are frequently confused.
- Calibrate the prediction confidence and set a "not sure" threshold.

## Authors
Joy Mukami
