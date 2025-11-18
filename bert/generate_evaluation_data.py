# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import os

import torch
import pandas as pd
import json

import argparse

from tqdm import tqdm

from transformers import pipeline, set_seed
from datasets import Dataset, DatasetDict

from transformers.pipelines.pt_utils import KeyDataset
from utils.context_utils import *


set_seed(0)

device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 4


def parse_args():
    parser = argparse.ArgumentParser(
        description="generate context and emotion features"
    )

    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="path of the dataset required a csv format",
    )

    parser.add_argument(
        "--save_path", type=str, required=True, help="path destination folder required"
    )

    parser.add_argument(
        "--text_column_name",
        type=str,
        default="text",
        help="indicat the name of the text colum",
    )

    parser.add_argument(
        "--text_label_name",
        type=str,
        default="label",
        help="indicat the name of the label column, use None if the data doesn't contain label",
    )

    parser.add_argument("--split", type=str, default=None, help="indicat the split")

    parser.add_argument(
        "--hate_label", type=str, default="hate", help="label used to describe hate"
    )

    parser.add_argument(
        "--no_hate_label",
        type=str,
        default="nothate",
        help="label used to describe hate",
    )

    args = parser.parse_args()

    # Sanity Check
    if args.hate_label is None != args.no_hate_label is None:
        raise ValueError("hate_label and no_hate_label need to be set together")

    if args.text_label_name.strip().lower() == "none":
        args.text_label_name = None

    return args


def load_data(path, text_column, label_column, split):

    with open(path, "r", encoding="utf8") as f:
        df = pd.read_csv(f)

    test_set = df
    if split is not None:
        test_set = df[df["split"] == split]

    columns = [text_column]
    if label_column is not None:
        columns.append(label_column)

    test_set = test_set[columns]

    return test_set


def get_context(dataset, pipe, generation_args, text_column, save_path):
    print("Getting the context...")
    save = dict()
    if not os.path.exists(f"{save_path}_tmp"):
        os.mkdir(f"{save_path}_tmp")
    else:
        for file in os.listdir(f"{save_path}_tmp"):
            with open(f"{save_path}_tmp/{file}", "r", encoding="utf-8") as f:
                data = json.load(f)
                save[file.split(".")[0]] = data
    dataset_final = DatasetDict()
    dataset_processing = DatasetDict()

    for split in dataset:
        if split in list(save.keys()) and len(save[split]) == len(dataset[split]):
            dataset_final[split] = dataset[split].add_column("context", save[split])
        elif split in list(save.keys()):
            dataset_processing[split] = dataset[split].select(
                range(len(save[split]), len(dataset[split]))
            )
        else:
            dataset_processing[split] = dataset[split]

    dataset_processing = dataset_processing.map(
        lambda x: {"input": format_input(x[text_column])}, batched=True
    )

    print("Generating the context")
    with tqdm(total=sum(dataset_processing.num_rows.values())) as pbar:
        count = 0
        for split in dataset_processing:
            file = f"{save_path}_tmp/{split}.json"
            pbar.set_description(split)
            context = save[split] if split in save else list()
            for out in pipe(
                KeyDataset(dataset_processing[split], "input"), **generation_args
            ):
                context.append(out[0]["generated_text"])
                if count % 10 == 0:
                    with open(file, "w", encoding="utf-8") as f:
                        json.dump(context, f)
                pbar.update()
                count += 1
            with open(file, "w", encoding="utf-8") as f:
                json.dump(context, f)
            dataset_final[split] = dataset[split].add_column("context", context)

    dataset_final = dataset_final.shuffle(seed=0)
    for split in dataset_final:
        dataset_final[split].to_json(f"{save_path}/{split}.json")
        os.remove(f"{save_path}_tmp/{split}.json")

    del pipe

    return dataset_final


def get_emotions(dataset, text_column):
    print("Getting the emotions")

    emotion_analysis = pipeline(
        model="finiteautomata/bertweet-base-emotion-analysis", device=device
    )
    dataset = dataset.map(
        lambda x: {"length": len(emotion_analysis.tokenizer.encode(x[text_column]))}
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
                KeyDataset(dataset[split], text_column), top_k=None, batch_size=512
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


def main():
    args = parse_args()

    print("Loading context pipeline...")
    pipe, tokenizer, generation_args = create_context_pipeline(device, batch_size)

    test_set = load_data(
        args.path, args.text_column_name, args.text_label_name, args.split
    )

    dataset = DatasetDict()
    dataset["test"] = Dataset.from_pandas(test_set)
    if "__index_level_0__" in dataset:
        dataset = dataset.remove_columns(["__index_level_0__"])

    dataset = dataset.map(
        lambda x: {"length": len(tokenizer.encode(x[args.text_column_name]))}
    )
    dataset = dataset.sort("length", reverse=True)
    dataset = dataset.remove_columns(["length"])


    dataset = get_context(
        dataset, pipe, generation_args, args.text_column_name, args.save_path
    )
    dataset, emotion_labels = get_emotions(dataset, args.text_column_name)
    dataset = dataset.map(
        lambda x: {"emotions": [x[label] for label in emotion_labels]},
        remove_columns=emotion_labels,
    )

    if args.text_label_name is not None:
        dataset = dataset.map(
            lambda x: {
                "label": 0 if x[args.text_label_name] == args.no_hate_label else 1
            }
        )
        dataset = dataset.rename_column("label", "labels")

    for split in dataset:
        dataset[split].to_json(f"{args.save_path}/{split}.json")


if __name__ == "__main__":
    main()
