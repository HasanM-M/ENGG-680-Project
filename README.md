# Which patient metadata helps skin cancer detection? (PAD-UFES-20)

ENGG 680, Group 2 | [Team member names]

This project asks which kinds of patient information add reliable predictive value to an image-based skin cancer classifier, a question relevant to designing a triage tool that only asks patients for the information that helps. We use the PAD-UFES-20 smartphone dataset. A frozen, pretrained ResNet-50 turns each lesion photo into a feature vector, groups of clinical metadata are added, and an XGBoost classifier with patient-grouped cross-validation measures how much each metadata group improves detection over the image alone.

## Research question

Do lifestyle and exposure variables, or lesion symptom variables, improve skin cancer detection beyond what the image already provides, and can we trust the improvement?

## Repository contents

| File | Purpose |
|---|---|
| `Project_Preprocessing.ipynb` | Loads the metadata, then resizes every image to 224 × 224 RGB and caches them as one array (`images_224.npy`). |
| `Project_Data_Collection.ipynb` | Extracts ResNet-50 embeddings, encodes the metadata, runs all experiments with cross-validation, and produces the results tables and confusion matrices. |
| `README.md` | This file. |

Images, `images_224.npy` and `emb_resnet50.npy` are stored on Google Drive and are not committed to this repository.

## Data

- **Dataset:** PAD-UFES-20 (Pacheco et al., *Data in Brief*, 2020), a public collection of 2,298 smartphone photos of skin lesions from 1,373 patients, with clinical metadata. Download it from the dataset's public source (Mendeley Data) and accept its license terms.
- **Task:** binary classification. Basal cell carcinoma (BCC), squamous cell carcinoma (SCC) and melanoma (MEL) are labelled cancer (1). Actinic keratosis (ACK), melanocytic nevus (NEV) and seborrheic keratosis (SEK) are labelled benign (0). This gives 1,089 cancer and 1,209 benign images (47% cancer).
- **Metadata tested (11 variables, 2 groups):**
  - Lifestyle and exposure: `smoke`, `drink`, `pesticide`, `has_piped_water`, `has_sewage_system`
  - Lesion symptoms and characteristics: `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation`
- **Expected folder layout on Google Drive:**

```
ENGG 680 - Group 2/
  Project Dataset/
    PAD-UFES-20/
      metadata.csv
      images/            <- all images unzipped into one flat folder
      images_224.npy     <- created by Project_Preprocessing.ipynb
      emb_resnet50.npy   <- created by Project_Data_Collection.ipynb
```

## Method

1. **Image preprocessing.** Each image is opened with Pillow, converted to RGB, resized to 224 × 224 (aspect ratio not preserved), and stacked into one NumPy array (2,298 × 224 × 224 × 3).
2. **Image features.** A ResNet-50 pretrained on ImageNet (via `timm`) with its classification head removed outputs a 2,048-dimensional embedding per image. The network is used as a fixed feature extractor with no fine-tuning, and images are processed with timm's standard evaluation transform in batches of 64.
3. **Dimensionality reduction.** PCA reduces each embedding to 32 components so the image features do not overwhelm the metadata.
4. **Metadata encoding.** True/False entries become 1/0, and missing entries become -1 so that missing answers are kept rather than dropped.
5. **Complete-case filter.** Lesions with no lifestyle answers at all are removed (see Results for why). 1,494 lesions remain (73% cancer), and every configuration is evaluated on these same lesions.
6. **Model.** For each configuration the PCA features and the chosen metadata columns are concatenated and passed to an `XGBClassifier` with default hyperparameters (`random_state=42`).
7. **Validation.** Stratified, patient-grouped 5-fold cross-validation (`StratifiedGroupKFold`, shuffled, `random_state=42`), so every lesion from one patient stays in the same fold.
8. **Metrics.** AUROC (primary) and AUPRC, computed on each fold and averaged. Pooled out-of-fold predictions at a 0.5 threshold give precision, recall, F1 and row-normalized confusion matrices.

## Experiments

| # | Configuration | Inputs |
|---|---|---|
| 1 | Image only (baseline) | 32 PCA features |
| 2 | Image + lifestyle | PCA + 5 lifestyle variables |
| 3 | Image + symptoms | PCA + 6 symptom variables |
| 4 | Image + lifestyle + symptoms | PCA + all 11 variables |
| 5 | Lifestyle only | 5 lifestyle variables |
| 6 | Symptoms only | 6 symptom variables |
| 7 | Lifestyle + symptoms (no image) | all 11 variables |

## Results

Complete-case lesions (n = 1,494; 73% cancer). Values are the mean across 5 folds; SD is the fold-to-fold standard deviation of AUROC.

| Configuration | AUROC (mean ± SD) | AUPRC |
|---|---|---|
| Image only | 0.692 ± 0.031 | 0.841 |
| Image + lifestyle | 0.700 ± 0.029 | 0.852 |
| Image + symptoms | 0.825 ± 0.017 | 0.913 |
| Image + lifestyle + symptoms | 0.835 ± 0.021 | 0.920 |
| Lifestyle only | 0.508 ± 0.032 | 0.752 |
| Symptoms only | 0.806 ± 0.018 | 0.906 |
| Lifestyle + symptoms (no image) | 0.777 ± 0.013 | 0.892 |

AUPRC for a random classifier equals the cancer rate (0.73 here), so compare AUPRC across configurations, not against 0.

- **Lifestyle variables added little.** Adding them to the image model changed AUROC by +0.008, which is smaller than the fold-to-fold SD. On their own they performed at chance (0.508).
- **Symptom variables added much more.** Adding them raised AUROC from 0.692 to 0.825 (+0.133). Symptoms alone reached 0.806, so most of the signal in the combined model comes from the symptom variables.
- **Why complete-case.** Lifestyle answers were missing for 804 of the 2,298 lesions (35%), and all 804 were benign, so a model can use "was the questionnaire filled in" as a shortcut. On all lesions the lifestyle variables appeared to help a great deal, but that gain came from missingness, not from the answers.

## Limitations

- Results come from a single 5-fold run with one random seed. The `SEEDS` list in the notebook is defined but not used, and there are no confidence intervals or shuffled-metadata control.
- PCA was fit on all lesions before cross-validation. It uses no labels, but the validation images influenced the components.
- The image baseline is deliberately simple (frozen ImageNet features, default XGBoost), so absolute scores are modest and metadata gains may be smaller against a fine-tuned CNN.
- Complete-case results describe patients who answered the lifestyle questions, who are 73% cancer, so results do not transfer directly to the full dataset.
- Symptoms such as bleeding or recent change may partly reflect why a lesion was referred for biopsy, so they may not be available at early screening.
- This is a small dataset from one region, and darker skin types are under-represented in public dermatology datasets, which limits generalizability.

## How to run

1. Download PAD-UFES-20, unzip the image archives (`imgs_part_*.zip`) into a single `images/` folder, and place `metadata.csv` next to it. Upload everything to Google Drive using the layout above.
2. Open the notebooks in Google Colab. In the first cells, set `ROOT` to your own Drive path if it differs from `ENGG 680 - Group 2`. Paths are currently hard-coded to the team's Drive.
3. Run `Project_Preprocessing.ipynb` once. It creates `images_224.npy` and skips the step if the file already exists.
4. Run `Project_Data_Collection.ipynb` from top to bottom. A GPU runtime (Runtime > Change runtime type) speeds up the one-time embedding step, which saves `emb_resnet50.npy` so later runs load it directly.
5. Outputs: the results tables and confusion matrices appear in the notebook.

Dependencies: Python 3, pandas, NumPy, Pillow, PyTorch, timm, scikit-learn, XGBoost, Matplotlib and seaborn. All except `timm` are preinstalled on Colab, and the notebook installs `timm` itself.

## Team and acknowledgements

- [Name], [role]
- [Name], [role]
- [Name], [role]
- [Name], [role]

Course: ENGG 680 [term/year]. Dataset: PAD-UFES-20, Pacheco et al., 2020. Pretrained ResNet-50 weights and utilities from the `timm` library.
