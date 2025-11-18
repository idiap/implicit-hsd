# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

from data.generate_context import generate_context
from data.generate_emotions import get_emotions
import torch
from datasets import load_dataset
from transformers import pipeline, set_seed

"""We currently only support emotions and context generations for IHC"""

set_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
dataset = load_dataset("data/ihc_pure")
print("dataset loaded")

dataset, emotion_labels = get_emotions(dataset, device)

dataset = dataset.map(
    lambda x: {"emotions": [x[label] for label in emotion_labels]},
    remove_columns=emotion_labels,
)
print("emotions generated")
for split in dataset:
    print("generating emotion for split ", split)
    dataset[split].to_json(f"data/ihc_pure/{split}.json")

print("generating context")
generate_context()
