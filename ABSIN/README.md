# ABSIN: Adaptation Blocks-Based Semi-Siamese Inference Network for Aspect Sentiment Triplet Extraction

This repository contains the PyTorch implementation of the paper 'ABSIN: Adaptation Blocks-Based Semi-Siamese Inference Network for Aspect Sentiment Triplet Extraction'

## 1. Requirements

To reproduce experimental environment.
```
conda create -n ABSIN python=3.9
conda activate ABSIN
python -m pip install -r requirements.txt
```

## 2. Data

We use `ASTE-Data-V2-EMNLP2020` from https://github.com/xuuuluuu/SemEval-Triplet-data.git ， and download the locally trained BERT model `bert-base-uncased`.

## 3. Train

We primarily use F1 score as the metric:
```
python run.py
```

## 4. Evaluate

Change model_path, dataset, version variants in `predict.py' and run:
```
python predict.py
```
Some of our experimental results are stored in log files.

