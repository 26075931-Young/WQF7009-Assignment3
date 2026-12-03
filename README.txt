ASSIGNMENT 3 — PNEUMONIA CLASSIFICATION AND EXPLANATION
YangCaoHao | 26075931 | 25 November 2026

CONTENTS
Assignment3_Report_YangCaoHao.docx  Completed English report using the supplied template
Assignment3.ipynb                 Executed notebook, with figures and independent checks
pneumonia_assignment.py           Complete data, training and explanation implementation
download_data.py                  Download the source dataset and official VGG16 weights
render_figures.py                Regenerate paired report and notebook panels
requirements.txt                 Packages needed for an independent installation
Results/                         Metrics, manifests, checkpoints, raw maps and figures

The report covers all six assessed tasks. All model and explanation results are measured,
not illustrative. The executed notebook independently loaded all three saved estimators,
recomputed their 618 test predictions, and checked the first Grad-CAM and LIME maps.
Results/validation_checks.json records the successful checks.

MAIN RESULTS
Model                Test binary F1   Precision    Recall
Pixel logistic       0.8419           0.7397       0.9767
Small CNN            0.8721           0.7812       0.9871
VGG16 transfer       0.8784           0.7897       0.9897

PNEUMONIA is positive label 1 and the decision threshold is fixed at 0.5.
VGG16 was selected using validation F1. Its test confusion matrix is TN 129,
FP 102, FN 4, TP 383. Grad-CAM and LIME explain the same four cases and targets.
The report discusses the model's limitations and does not support hospital deployment.

VIEWING THE SUBMISSION
Open the DOCX report and the notebook. Notebook outputs are saved, so viewing the
results does not require re-downloading data or re-running training.
The supplied assignment brief, rubric and blank template are preserved separately.

RUNNING THE VERIFICATION NOTEBOOK
1. Use Python 3.12 in a suitable environment. Install packages:
   python -m pip install -r requirements.txt
   The actual run versions are recorded in Results/environment.json and
   Results/dependency_versions.json. Match these where possible for closest numerical
   reproducibility, particularly when loading the scikit-learn joblib estimator.
2. Place the canonical dataset at:
   data/train/NORMAL, data/train/PNEUMONIA,
   data/val/NORMAL, data/val/PNEUMONIA,
   data/test/NORMAL, data/test/PNEUMONIA.
   This dataset is already available locally in the assignment directory.
   After extracting the submission zip elsewhere, run:
   python download_data.py
   The download is approximately 2.46 GB for the Kaggle archive plus 553 MB for
   official VGG16 weights; extraction requires additional disk space. If Kaggle
   requests sign-in, download from the dataset page below and use its canonical
   chest_xray train/val/test tree. Do not count repeated archive copies as new images.
3. Open Assignment3.ipynb using Jupyter and run all cells from this directory:
   python -m notebook Assignment3.ipynb
   CPU execution is sufficient. The notebook uses supplied checkpoints; the full
   ImageNet weights file is not required for checkpoint inference.

REPRODUCING A FULL TRAINING RUN
Use a new directory containing the three Python scripts, requirements.txt and the data
tree. Do not copy Results or work feature caches into this new run directory.
Run:
   python download_data.py
   python pneumonia_assignment.py --stage all
   python render_figures.py
The script first audits and splits the data, then trains three models and generates
Grad-CAM and LIME outputs. Separate stages are prepare, train and explain. Existing
manifests, checkpoints and frozen-feature caches are reused if present; using a new
directory is the clearest way to force a full rerun. Seeds are 2026, with 2027 for
the second LIME run. Exact numerical equality across library versions is not promised.

DATA AUDIT
The canonical archive has 5,856 readable images, rather than the brief's 5,864.
After removing six within-test pixel duplicates, 457 development images whose
inferred patient groups overlap test and 22 within-development duplicates, the
final split contains 3,815 train, 938 validation and 618 test images.
Patient groups are inferred conservatively from filenames, not verified clinical IDs.
No decoded pixel hash or inferred group overlaps across the final splits.
Results/excluded_images.csv lists every removed image and reason.

EXPLANATION EVIDENCE
Results/xai_cases.csv            Exact TN, TP, FP and FN case register
Results/xai_results.json         All settings, timing and quantitative checks
Results/C1_maps.npz ... C4       Raw Grad-CAM and signed LIME coefficients
Results/explanation_fidelity.csv Fidelity, repeatability and occlusion results
Results/gradcam_audit.csv        Separate 24-image class-balanced audit
Results/figures/                 Original maps, comparison panels and model plots

LIME uses a regular 8 by 8 grid, not anatomical superpixels. Its low local fit and
seed sensitivity are reported explicitly. Artificial masking can create out-of-
distribution images. Heatmaps are not clinical diagnoses or lesion annotations.

DATA AND MODEL SOURCES
Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Weights: https://download.pytorch.org/models/vgg16-397923af.pth
Verified weight SHA-256:
397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0
Academic and clinical references are included in the report and notebook.

PACKAGE SCOPE
The submission zip includes the report, executed notebook, code, trained models
and result evidence. It excludes the large raw dataset and original ImageNet
checkpoint. FILES_SHA256.json records checksums for packaged files.
