# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import torch
import torch.nn as nn

from datasets import load_dataset
from tqdm import tqdm

from transformers import pipeline, set_seed
from transformers.pipelines.pt_utils import KeyDataset

# Set the seed to the reproducibility
set_seed(0)

device = "cuda" if torch.cuda.is_available() else "cpu"


def get_emotions(dataset, device):
    emotion_analysis = pipeline(
        model="finiteautomata/bertweet-base-emotion-analysis", device=device
    )
    dataset = dataset.map(
        lambda x: {"length": len(emotion_analysis.tokenizer.tokenize(x["post"]))}
    )
    dataset = dataset.filter(
        lambda x: x["length"] < emotion_analysis.tokenizer.model_max_length
    )
    dataset = dataset.sort("length", reverse=True)
    dataset = dataset.remove_columns(["length"])

    with tqdm(total=sum(dataset.num_rows.values())) as pbar:
        for split in dataset:
            result = {
                label: list()
                for label in emotion_analysis.model.config.id2label.values()
            }
            pbar.set_description(split)
            for out in emotion_analysis(
                KeyDataset(dataset[split], "post"), top_k=None, batch_size=512
            ):
                for res in out:
                    label = res["label"]
                    score = res["score"]
                    result[label].append(score)
                pbar.update()

            for label, score in result.items():
                dataset[split] = dataset[split].add_column(label, score)
    dataset = dataset.shuffle(seed=0)

    labels = emotion_analysis.model.config.id2label.values()

    del emotion_analysis
    torch.cuda.empty_cache()

    return dataset, labels


dataset = load_dataset("data/ihc_pure")
print("dataset loaded")

dataset, emotion_labels = get_emotions(dataset, device)

dataset = dataset.map(
    lambda x: {"emotions": [x[label] for label in emotion_labels]},
    remove_columns=emotion_labels,
)

for split in dataset:
    print("generating emotion for split ", split)
    dataset[split].to_json(f"data/ihc_pure/{split}.json")
