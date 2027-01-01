# Neighborhood Context for Building Damage Prediction after the 2015 Gorkha Earthquake

This project predicts how badly a building was damaged by the 2015 Gorkha earthquake in Nepal: low (1), medium (2) or high (3) damage. It uses the data of the DrivenData competition [Richter's Predictor: Modeling Earthquake Damage](https://www.drivendata.org/competitions/57/nepal-earthquake/).

The records do not say how strong the shaking was at each building. The idea of this project is to recover that missing information from the surrounding buildings.

## Method

1. **Neighborhood description.** Each building is compared with the other buildings of its ward and district: materials, age, size and typical construction. These 250 features need no damage labels.
2. **Damage encodings.** The damage rates of the region, district and ward are added as 22 features. Small areas are smoothed toward the larger area around them. The rates are always computed out of fold, so no building sees its own damage grade.
3. **Geo-attention network.** A neural network learns which labeled buildings of the same ward and district are most similar to a building. It is adapted from [TabR](https://arxiv.org/abs/2307.14338).
4. **Ensemble.** Five gradient-boosted tree models (LightGBM and XGBoost) and three attention networks are averaged with weights from greedy ensemble selection.

## Files

```
├── Dataset/                 data of the competition (see below)
├── src/
│   ├── common.py            data loading, folds, scoring
│   ├── features.py          neighborhood features and damage encodings
│   ├── train_lgb.py         LightGBM
│   ├── train_xgb.py         XGBoost
│   ├── train_geoattn.py     geo-attention network
│   ├── ensemble.py          greedy ensemble selection
│   ├── train_cat.py         CatBoost, for comparison
│   ├── train_mlp.py         multilayer perceptron, for comparison
│   ├── tune_lgb.py          search for the LightGBM settings
│   └── experiments.py       baselines, fewer labels, unseen districts
├── run_all.py               trains all models and writes the final predictions
└── requirements.txt
```

## Dataset

The competition rules do not allow participants to share the data. Please download the four files from the [competition page](https://www.drivendata.org/competitions/57/nepal-earthquake/data/) (a free account is needed) and put them in `Dataset/`:

| File | Content |
|---|---|
| `train_values.csv` | 38 attributes of 260,601 training buildings |
| `train_labels.csv` | damage grade of each training building |
| `test_values.csv` | 38 attributes of 86,868 test buildings |
| `submission_format.csv` | example of a submission file |

## Setup

Python 3.12 and an NVIDIA GPU are recommended.

```bash
pip install -r requirements.txt
```

For PyTorch with GPU support, follow the instructions on [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

Train all models and create the final predictions:

```bash
python run_all.py
```

The predictions are written to `submissions/final.csv`. If the run is interrupted, start it again with the same command: finished models are skipped. The complete run takes several hours.

Train or test a single model:

```bash
python src/train_lgb.py --name lgb_full                 # all five folds
python src/train_lgb.py --name lgb_full --n_folds 1     # quick test, nothing is saved
```

Run the additional experiments:

```bash
python src/experiments.py baselines labels districts
```

Every script explains its options with `--help`.

## Reproducibility

All models share the same five folds and use fixed random seeds. Small differences are possible with other hardware or library versions. The original commands of the tree models were not recorded. The settings in this code were recovered from the tuning log and checked against the saved predictions.

## Contact

Junaid Abbas: [junaid@siat.ac.cn](mailto:junaid@siat.ac.cn)

For any questions about this project, please send an email.

## License

The code is available under the [MIT License](LICENSE). The data belongs to its owners and is not covered by this license.
