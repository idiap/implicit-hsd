# Datasets

This section provides instruction on how to:
- Download the datasets and place them correctly in the folder structure
- Process the datasets to ensure consistency  for experiments


Please make sure to complete these steps before starting any training.
<!-- It is crucial to follow these steps before attempting any training! -->

We support 4 different datasets: [IHC](https://aclanthology.org/2021.emnlp-main.29.pdf), [SBIC](https://aclanthology.org/2020.acl-main.486.pdf), [DynaHate](https://aclanthology.org/2021.acl-long.132.pdf) and [ToxiGen](https://arxiv.org/pdf/2203.09509).
You need to download them correctly and place them in their respective directory.

## IHC

IHC referes to the [Implicit Hate Corpus]((https://aclanthology.org/2021.emnlp-main.29.pdf)). You can download the data from their [github](https://github.com/SALT-NLP/implicit-hate).
After downloading the data, place the files under `ihc_pure` folder.

## SBIC

SBIC refers to [Social Bias Inference Corpus](https://aclanthology.org/2020.acl-main.486.pdf). You can download the dataset from their [website](https://maartensap.com/social-bias-frames/).
After downloading the data, place the files under `SBIC` folder.

## Dynahate

Dynahate refers to [Dynamically Generated Hate Speech Dataset](https://aclanthology.org/2021.acl-long.132.pdf). The dataset can be downloaded from the [github](https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset).
We use the `v0.2.3`. After downloading the data, place the files under `dynahate` folder.

## ToxiGen

ToxiGen is a [Large-Scale Machine-Generated Dataset for Implicit and Adversarial Hate Speech Detection](https://aclanthology.org/2022.acl-long.234.pdf). It is available on [HuggingFace](https://huggingface.co/datasets/toxigen/toxigen-data)
It is managed through the HuggingFace datasets library, so no manual download is required. Please refer to the instruction on their [github](https://github.com/microsoft/ToxiGen?tab=readme-ov-file) for additional information.

## Lauching data processing

Since datasets come in many formats, we provide a Python script to make them uniformm. It is especially useful
for cross-dataset evaluation. 

We assume that you have `uv` installed as requested. 

The script only works if the files were properly placed. Please place them in a flat style manner (no subdirs, no zip).

Run `uv run prepare_data.py` from this folder (otherwise imports will fail).


In case you encounter problems or want to add a new dataset, the data schema is the following :
- `post`: contains the text to classify
- `label_name`: {`hate`, `not_hate`} english name of the label
- `labels`: {1, 0} where 1 represents `hate` and 0 is `not_hate` (Note: we use `labels` and **not** `label` due to HuggingFace compatibility issues)
