# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import os

import torch
from transformers import set_seed
from datasets import load_dataset, ClassLabel, DatasetDict

from transformers.pipelines.pt_utils import KeyDataset
from tqdm import tqdm

from utils.context_utils import (
    create_chat,
    format_input,
    create_context_pipeline,
    handle_temp_files,
    dataset_preprocess,
    handle_split_and_save_files,
    save_final_and_remove_temp_files,
)


def generate_context():
    set_seed(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = 'cpu'
    print(f"device : {device}")

    batch_size = 64

    pipe, tokenizer, generation_args = create_context_pipeline(device, batch_size)

    dataset_name_at_dir = "data/ihc_pure"

    print("handle temp files")
    save, temps_dir_name = handle_temp_files(dataset_name_at_dir, dict())

    print("load and preprocess")
    dataset = dataset_preprocess(load_dataset(dataset_name_at_dir), tokenizer)

    print("handle split")
    dataset_processing, dataset_final = handle_split_and_save_files(save, dataset)

    with tqdm(total=sum(dataset_processing.num_rows.values())) as pbar:
        for split in dataset_processing:
            with open(f"{temps_dir_name}/{split}.txt", "a", encoding="utf-8") as f:
                pbar.set_description(split)
                context = save[split] if split in save else list()
                for out in pipe(
                    KeyDataset(dataset_processing[split], "input"), **generation_args
                ):
                    context.append(out[0]["generated_text"])
                    f.write(f"{out[0]['generated_text']}\n")
                    pbar.update()
            dataset_final[split] = dataset[split].add_column("context", context)

    print("saving final dataset")
    save_final_and_remove_temp_files(dataset_final, dataset_name_at_dir, temps_dir_name)
