# Domain Adaptation for Dark Matter Substructure Classification

Investigating the sim-to-real domain shift in gravitational lensing image classification using self-supervised pretraining and domain-adversarial training.

## Overview

Machine learning models trained on simulated gravitational lensing images (parametric Sérsic source galaxies) suffer severe performance degradation when applied to images with real galaxy morphologies. This project quantifies that domain gap using DeepLense datasets and demonstrates that combining SimCLR pretraining with DANN (Domain-Adversarial Neural Network) recovers 87% of the lost performance using only 5% labeled target data.

## Results

|Experiment|Method|ROC AUC (%)|
|-|-|:-:|
|Upper bound|Supervised on Model IV labeled (600 total)|82.2|
|Lower bound|Supervised on Model II → test on Model IV|63.8|
|SSL + source only|SimCLR pretrain → fine-tune on Model II|52.2|
|SSL + 5% target|SimCLR pretrain → fine-tune Model II + 5% Model IV|76.2|
|**SSL + DANN**|**SimCLR pretrain → DANN with labeled + unlabeled target**|**79.9**|

## Datasets

* **Source (Model II):** Simulated galaxy-galaxy strong lensing images with Sérsic light profile sources, Euclid instrument systematics, 64×64 pixels. 10,000 train + 3,000 val images per class.
* **Target (Model IV):** Same instrument and classes, but source galaxies are processed images of real galaxies. 4,000 images per class.
* **Classes:** No substructure, Axion (vortex), CDM (point mass subhalos)

Both datasets are produced by the [DeepLense](https://github.com/ML4SCI/DeepLense) collaboration using [lenstronomy](https://github.com/lenstronomy/lenstronomy).

## Method

### Architecture

* **Backbone:** ResNet-18 modified for 64×64 3-channel input (Model II images are single-channel duplicated to 3 channels, Model IV images are natively 3-channel)

### Self-Supervised Pretraining (SimCLR)

* Pretrained on combined unlabeled pool: Model II train (30k) + Model IV unlabeled (\~8.4k) + Model IV labeled (600, used without labels)
* Physics-aware augmentations: full 360° rotation, flips, small translations (±4px), Gaussian noise injection
* No color jitter or aggressive crops

### Domain Adaptation (DANN)

* Gradient reversal layer with sigmoid alpha schedule
* Classification loss on: Model II labeled (source) + 200/class Model IV labeled (target)
* Domain discrimination loss on: all source + all target (labeled + unlabeled)

### Target Data Budget

* 1,000/class held out for testing (never touched during training)
* 200/class labeled (5%) for few-shot supervision

\~2,800/class unlabeled for SSL pretraining and DANN domain branchKey Findings

* A model achieving 97.7% AUC on source validation collapses to 63.8% on target — confirming severe domain shift
* SSL pretraining without domain adaptation actually makes things worse (52.2%) — the model predicts all inputs as a single class after source-only fine-tuning
* DANN with 5% labeled target data achieves 79.9% AUC, closing 87% of the domain gap
* Axion substructure is the hardest class to transfer (73.2% per-class AUC vs 93.2% for no-substructure)

## Evaluation

* **Primary metric:** Macro-averaged ROC AUC (one-vs-rest)
* **Checkpointing:** Best validation AUC when validation set is Model IV data; last epoch when validation set is Model II data (to avoid biasing toward source-domain performance)

## 

