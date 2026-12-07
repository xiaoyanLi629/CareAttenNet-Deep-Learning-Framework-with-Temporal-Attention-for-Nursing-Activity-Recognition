<div align="center">

# CareAttenNet

**Nursing activity recognition from wearable inertial sensors with feature selection, correlation-aware convolution and temporal attention**

<p>
  <a href="https://doi.org/10.1109/BIBM66473.2025.11356292"><img alt="Venue: IEEE BIBM 2025" src="https://img.shields.io/badge/IEEE%20BIBM-2025-1f6feb"></a>
  <a href="https://doi.org/10.1109/BIBM66473.2025.11356292"><img alt="DOI 10.1109/BIBM66473.2025.11356292" src="https://img.shields.io/badge/DOI-10.1109%2FBIBM66473.2025.11356292-00629b"></a>
  <img alt="Language: Python" src="https://img.shields.io/badge/language-Python-3776ab">
  <img alt="Framework: PyTorch" src="https://img.shields.io/badge/framework-PyTorch-ee4c2c">
  <a href="https://doi.org/10.5281/zenodo.7881952"><img alt="SONAR data: CC BY 4.0" src="https://img.shields.io/badge/SONAR%20data-CC%20BY%204.0-lightgrey"></a>
</p>

<p>
  <a href="https://lixiaoyan629.com/projects/careatten/"><img alt="Project page" src="https://img.shields.io/badge/Project%20page-lixiaoyan629.com-f277c8?style=for-the-badge"></a>
  <a href="https://doi.org/10.1109/BIBM66473.2025.11356292"><img alt="Paper" src="https://img.shields.io/badge/Paper-IEEE%20Xplore-1f6feb?style=for-the-badge"></a>
  <a href="https://doi.org/10.5281/zenodo.7881952"><img alt="Data" src="https://img.shields.io/badge/Data-SONAR%20on%20Zenodo-2ea44f?style=for-the-badge"></a>
</p>

<picture>
  <source srcset="docs/assets/hero.webp" type="image/webp">
  <img src="docs/assets/hero.gif" alt="Animated explainer in four parts. Five inertial sensors on the body give 70 values at every time step. The recording is cut into windows of 20 time steps. One window passes through feature selection, correlation-aware processing, temporal attention and classification. The last part lists the test accuracy of the seven ablation variants: temporal attention alone reaches 78.33 percent and the full model 60.00 percent." width="720">
</picture>

<sub>From sensor signals to one prediction, after Section III and Figure 1 of the paper, followed by the ablation result of Table II (Baseline row omitted). The signals are four seconds of one SONAR recording (Konak et al. 2023, CC BY 4.0), rescaled for display. The figure of the nurse, the gate values and the attention weights are schematic, and the activity at the output is the label of the example window, not a recorded prediction.</sub>

<sub>See the <a href="https://lixiaoyan629.com/projects/careatten/">project page</a> for the interactive figures.</sub>

</div>

## At a glance

| Item | Detail |
|---|---|
| Task | Classify windows of 20 time steps with 70 features each, recorded by five body-worn inertial sensors, into nursing activities. |
| Data | SONAR, a public dataset of 14 nurses recorded in an assisted-living facility in Potsdam, Germany (CC BY 4.0). |
| Full model, test accuracy | 60.00%, the highest of the five architectures compared (Table I, Section IV-B of the paper). |
| Temporal attention alone, test accuracy | 78.33% in the ablation study, 18.3 points above the full model (Table II, Section IV-B). |
| Code | PyTorch model definitions, experiment runner, ablation script, saved results and dataset-statistics scripts. |

The paper itself reports that the full model is not the best variant. This repository is research code whose settings differ in places from the paper's description, so the paper is the reference for the method and for the reported results.

## Contents

- [Overview](#overview)
- [Method](#method)
- [Data](#data)
- [Results](#results)
- [Installation and usage](#installation-and-usage)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Citation](#citation)
- [Licence](#licence)
- [Contact](#contact)

## Overview

Manual documentation of nursing activities is slow and error-prone. CareAttenNet addresses the recognition part of this problem: given a short window of readings from body-worn inertial measurement units (IMUs), it predicts which nursing activity is being performed, for example changing clothes, making a bed or serving food. The authors combine three ideas in one network, namely a learned gate over the input channels, convolutions that use correlations between channels, and a bidirectional LSTM with temporal attention, and they evaluate each idea separately in an ablation study.

The headline result has two parts. On the test set the full model reaches 60.00% accuracy, 1.7 points above the best of four baseline architectures (58.33%). In the ablation study a variant with temporal attention alone reaches 78.33%, and one with feature selection plus attention 77.40%. The authors report this and attribute it to interference between the correlation module and temporal attention. They do not test that explanation with a further experiment.

## Method

The paper describes four stages, shown below and in Figure 1 of the paper.

```mermaid
flowchart LR
    A["Five IMUs<br/>70 features per time step"] --> B["Window<br/>20 steps, no overlap"]
    B --> C["1. Adaptive feature selection<br/>sigmoid gate on input channels"]
    C --> D["2. Correlation-aware processing<br/>grouped convolution and<br/>channel correlations"]
    D --> E["3. Temporal attention<br/>bidirectional LSTM and<br/>attention over time steps"]
    E --> F["4. Classification<br/>softmax over activities"]
```

<div align="center">
  <img src="docs/assets/architecture.jpg" alt="Architecture diagram of CareAttenNet: input of 70 features, adaptive feature selection gate, four feature groups processed by convolutions, correlation-aware processing, a bidirectional LSTM with an attention block, global average pooling, concatenation and a classification layer." width="900">
  <br><sub>Figure 1 of the paper. Reproduced from the authors' paper, &copy; 2025 IEEE.</sub>
</div>

According to Section III-C of the paper:

1. A two-layer gating network with a sigmoid output multiplies each input channel by a learned weight between 0 and 1.
2. The correlation-aware stage computes a batch-wise correlation matrix of the gated features and passes the original and the correlation-weighted features jointly through a one-dimensional convolution.
3. A bidirectional LSTM encodes the sequence, and an attention layer assigns a weight to each time step.
4. The weighted sum of the LSTM outputs, the last LSTM state and a global average of the convolutional features are concatenated and classified through a softmax layer.

The two animations below follow one window through these stages. The first covers stages 1 and 2, which work across the 70 features; the second covers stages 3 and 4, which work across the 20 time steps.

<div align="center">
  <picture>
    <source srcset="docs/assets/features.webp" type="image/webp">
    <img src="docs/assets/features.gif" alt="Animation in two parts. Feature selection: a window of 20 time steps by 70 features is averaged over time, passes through fully connected layers of 70, 35 and 70 units, and gives a gate between 0 and 1 for each feature, which scales the rows of the window. Correlation-aware processing: the selected features go through four lanes named quaternions, quaternion derivatives, speed and magnetic field, each with Conv1d, BatchNorm and ReLU; six pairwise correlations fill a four-by-four grid and are fused with the features." width="720">
  </picture>
  <br><sub>Feature selection and correlation-aware processing, after Figure 1 and Equations 3 to 6 of the paper. The window and its average over time are 20 time steps of one SONAR recording (Konak et al. 2023, CC BY 4.0), rescaled for display. The gate values and the cyan cells are schematic, and the four groups are drawn as lanes of equal size.</sub>
</div>

<div align="center">
  <picture>
    <source srcset="docs/assets/attention.webp" type="image/webp">
    <img src="docs/assets/attention.gif" alt="Animation: the fused features of 20 time steps are read by a forward and a backward LSTM; each step has an output of 128 values; one weight per step is drawn as a bar; the weighted sum of the outputs forms a context vector c; c, the last LSTM state and the average of the convolutional features are joined and pass through layers of 128 and 64 units to one activity." width="720">
  </picture>
  <br><sub>Temporal attention and the classifier, after Figure 1 and Equations 7 to 12 of the paper. The attention weights are schematic (a softmax of invented scores), as are all cell values. The activity at the end is the label of the example window in the recording, not a recorded prediction.</sub>
</div>

Training uses AdamW (learning rate 1e-4, weight decay 1e-4), cross-entropy with label smoothing 0.1, batch size 8 and gradient clipping at 1.0. The paper lists four baselines: a CNN-LSTM, a correlation-aware CNN, an LSTM with eight-head self-attention and a feature-selective network.

## Data

The experiments use the machine-learning version of SONAR (Sensor-Oriented Nursing Activity Recognition), published by Konak et al. in *Scientific Data* (2023). According to the paper, nurses aged 24 to 59 wore five IMUs while caring for residents of a retirement and assisted-living facility in Potsdam, Germany. An observer who walked alongside them recorded the activity labels in real time and asked for verbal confirmation, and the labels were later checked against synchronised pose estimation from parallel video. The paper reports 7,631,843 measurements from 14 nurses, with 70 features per time step in four groups: quaternion orientation, quaternion derivatives, velocity and magnetic field.

The data are not part of this repository. The machine-learning version is available from Zenodo as `SONAR_ML.zip` (about 6 GB, licence CC BY 4.0): <https://doi.org/10.5281/zenodo.7881952>. The article describing the dataset is <https://doi.org/10.1038/s41597-023-02620-2>.

<div align="center">
  <img src="docs/assets/dataset_overview.jpg" alt="Seven-panel figure: IMU placement on the body, example signal heatmap for two activities, a feature correlation matrix with dendrograms, a treemap of activity sample counts, a chord diagram of activities, a UMAP scatter plot, and the confusion matrix of the model." width="900">
  <br><sub>Figure 2 of the paper (also in <code>figure.pdf</code>). (A) Data acquisition. (B) Example signals. (C) Feature correlations. (D) Samples per activity. (E) Activity co-occurrence. (F) UMAP projection. (G) Confusion matrix of CareAttenNet. &copy; 2025 IEEE.</sub>
</div>

## Results

All values are accuracies as printed in the paper.

**Comparison with baseline architectures** (Section IV-B and Table I of the paper):

| Architecture | Validation accuracy | Test accuracy |
|---|---:|---:|
| CareAttenNet (`HybridNet` in the code) | 77.36 | 60.00 |
| Attention LSTM | 76.53 | 58.33 |
| CNN-LSTM | 75.96 | 57.92 |
| Correlation-Aware CNN | 71.98 | 54.62 |
| Feature-Selective Network | 68.55 | 52.86 |

**Ablation of the three modules** (Table II of the paper, abridged to the test-accuracy column and without the Baseline row; the text of the paper gives 78.33%, 77.40% and 60.00% for the temporal-attention-only, feature-selection-plus-attention and full variants):

| Variant | Test accuracy |
|---|---:|
| Feature selection only | 0.69 |
| Correlation-aware only | 0.64 |
| Temporal attention only | 0.78 |
| Feature selection + correlation | 0.67 |
| Feature selection + attention | 0.77 |
| Correlation + attention | 0.55 |
| Full CareAttenNet | 0.60 |

The authors read Table II as evidence that temporal attention is the most effective single component and that the correlation module and temporal attention interfere when combined. Validation accuracy exceeds test accuracy by 16 to 18 points for every architecture in Table I, and the margin between CareAttenNet and the next baseline is 1.7 points from a single run on 14 subjects, without confidence intervals.

## Installation and usage

The repository has no requirements file. The model definitions were instantiated to confirm that they import with Python 3.9 and PyTorch 2.7. The full experiment was not re-run for this README, because it needs the 6 GB dataset; the training times stored in `results/pytorch_experimental_results.csv` are between 7 and 33 hours per model on the authors' hardware, which is not recorded.

```bash
git clone https://github.com/xiaoyanLi629/CareAttenNet-Deep-Learning-Framework-with-Temporal-Attention-for-Nursing-Activity-Recognition.git
cd CareAttenNet-Deep-Learning-Framework-with-Temporal-Attention-for-Nursing-Activity-Recognition

# model and experiment code
pip install torch numpy pandas scikit-learn matplotlib seaborn

# additional packages for the scripts in data_statistics/
pip install plotly scipy squarify umap-learn shap
```

Download `SONAR_ML.zip` from Zenodo and unpack it so that the CSV files are in `SONAR_ML/` next to `code/`:

```text
.
├── SONAR_ML/            # CSV files, one per recording, named like 123_sub7.csv
└── code/
```

Train and evaluate the five architectures (the ablation is switched off in this script):

```bash
cd code
python run.py
```

Run the ablation study over the three modules of the full model:

```bash
cd code
python ablation_study_sequential.py
```

Both scripts write logs to `logs/` and results to `results/` at the repository root. They read every CSV file in `SONAR_ML/`, keep files with more than 1,000 labelled rows, drop rows labelled `null - activity`, and cut the signals into non-overlapping windows of 20 time steps.

## Repository layout

```text
.
├── code/
│   ├── run.py                          # trains and evaluates the five architectures
│   ├── ablation_study_sequential.py    # ablation over the three modules of HybridNet
│   ├── models/models.py                # BaselineCNNLSTM, CorrelationAwareCNN, AttentionLSTM,
│   │                                   # FeatureSelectiveNet, HybridNet (the paper's CareAttenNet)
│   └── data_loader/data_loader.py      # exploratory loader with sensor and feature names
├── results/                            # comparison CSV and JSON, confusion matrices, ROC curves,
│                                       # training histories, SHAP outputs
├── data_statistics/                    # scripts and outputs behind the dataset statistics (Figure 2)
├── figure.pdf                          # composite of Figure 2 of the paper
└── docs/assets/                        # images used in this README
```

The outputs of the paper's ablation study (Table II) are not stored in `results/`; run `ablation_study_sequential.py` to regenerate comparable files in `results/ablation_study_sequential/`.

## Limitations

- **Single run, small margins.** The numbers come from one run on 14 subjects. The paper reports no confidence intervals or repeated runs, and the margin between CareAttenNet and the next baseline is 1.7 points.
- **Untested explanation.** The interference between the correlation module and temporal attention is the authors' interpretation of the ablation and is not tested with a further experiment.
- **Research code.** The scripts' settings differ in places from the paper's description. No licence or requirements file is included, the ablation outputs of the paper are not stored, and training takes many hours.
- **Scope.** The results are for one dataset recorded in one facility. The authors name fixed-length windows and the physics-informed feature grouping as limitations and list cross-domain generalisation, real-time processing and clinical deployment as future work. Nothing in this repository evaluates deployment.

## Citation

If you use this work, please cite the paper:

```bibtex
@inproceedings{li2025careattennet,
  author    = {Li, Xiaoyan and Jiang, Cuicui and Jiang, Zhiming and Li, Caihong and Xie, Zhenzhen and Liu, Li and Song, Chuan and Chen, Zijing},
  title     = {{CareAttenNet}: Deep Learning Framework with Temporal Attention for Automated Nursing Activity Recognition from Wearable Sensors},
  booktitle = {2025 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  pages     = {2403--2410},
  year      = {2025},
  publisher = {IEEE},
  address   = {Wuhan, China},
  doi       = {10.1109/BIBM66473.2025.11356292}
}
```

and the dataset:

```bibtex
@article{konak2023sonar,
  author  = {Konak, Orhan and D{\"o}ring, Valentin and Fiedler, Tobias and Liebe, Lucas and Masopust, Leander and Postnov, Kirill and Sauerwald, Franz and Treykorn, Felix and Wischmann, Alexander and Kalabakov, Stefan and Gjoreski, Hristijan and Lu{\v{s}}trek, Mitja and Arnrich, Bert},
  title   = {{SONAR}, a nursing activity dataset with inertial sensors},
  journal = {Scientific Data},
  volume  = {10},
  pages   = {727},
  year    = {2023},
  doi     = {10.1038/s41597-023-02620-2}
}
```

## Licence

The repository does not yet contain a licence file for the code, so no licence is granted by default. The SONAR dataset is distributed under CC BY 4.0 by its authors. The figures reproduced from the paper are &copy; 2025 IEEE.

## Contact

Questions and bug reports are welcome as [GitHub issues](https://github.com/xiaoyanLi629/CareAttenNet-Deep-Learning-Framework-with-Temporal-Attention-for-Nursing-Activity-Recognition/issues). The corresponding author of the paper is Zijing Chen (Tsinghua University). The project page is <https://lixiaoyan629.com/projects/careatten/>.
