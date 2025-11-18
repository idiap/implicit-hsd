# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import torch
import torch.nn as nn
import wandb
import numpy as np
from torch.utils.data import Subset
from torch.utils.data import DataLoader

from transformers.integrations import WandbCallback
from utils.TweetNormalizer import normalizeTweet

from sklearn.utils.class_weight import compute_class_weight

import pandas as pd


def prepare_dataset(tweet_tokenizer, dataset):
    print(f"initial size: {[len(dataset[split]) for split in dataset]}")
    dataset = dataset.map(lambda x: {"post": normalizeTweet(x["post"])})
    dataset = dataset.filter(
        lambda x: len(tweet_tokenizer.tokenize(x["post"]))
        < tweet_tokenizer.model_max_length
    )

    print(f"final size: {[len(dataset[split]) for split in dataset]}")
    return dataset

def convert_ISHate(data):
    data["post"] = data["text"]
    if data["hateful_layer"] == "HS":
        data["labels"] = 1
        data["label_name"] = "hate"
    elif data["hateful_layer"] == "Non-HS":
        data["labels"] = 0
        data["label_name"] = "not_hate"

    return data


def get_class_weights(train_set):
    classes = np.unique(train_set["labels"])
    y = train_set["labels"]

    return torch.as_tensor(
        compute_class_weight(class_weight="balanced", classes=classes, y=y),
        dtype=torch.float32,
    )


def idx2label(dataset):
    df = dataset["train"].to_pandas()

    return {
        idx: pd.unique(df[df["labels"] == idx]["label_name"])[0]
        for idx in np.sort(pd.unique(df["labels"]))
    }


def generate_qualitative_results(df, class_names, wandb_ref):
    """
    What is shown :
        For every type class
        shows :
            15 most confident and correct
            15 most confident but incorrect

        Additionally 20 from a manually selected set (that we chose manualy and we think are interesting)
    """

    n = 15

    for class_name in class_names:
        # 15 most confident and correct
        df_correct = (
            df[df["label"] == class_name]
            .sort_values(by=class_name, ascending=False)
            .head(n)
        )

        table = wandb_ref.Table(dataframe=df_correct)
        wandb_ref.log({f"test/confident_and_correct_{class_name}": table})

        # 15 most confident but incorrect
        df_incorrect = (
            df[df["label"] != class_name]
            .sort_values(by=class_name, ascending=False)
            .head(n)
        )
        table = wandb_ref.Table(dataframe=df_incorrect)
        wandb_ref.log({f"test/confident_but_incorrect_{class_name}": table})

    # 20 from a manually selected set
    temp_20_indices = range(200, 220)

    df_manual = df.iloc[temp_20_indices]
    table = wandb_ref.Table(dataframe=df_manual)
    wandb_ref.log({"test/manual_selection": table})


def apply_softmax(logits, labels):
    return torch.nn.functional.softmax(logits, dim=1)


class WandbPredictionCallback(WandbCallback):
    def __init__(self, trainer, test_dataset, class_names):
        super().__init__()
        self.trainer = trainer

        self.test_dataset = test_dataset
        self.class_names = class_names

    def on_train_end(self, args, state, control, **kwargs):
        predictions = self.trainer.predict(self.test_dataset)

        # Probability per class
        prob = nn.functional.softmax(torch.as_tensor(predictions.predictions), dim=1)

        df = pd.DataFrame(prob, columns=self.class_names)
        df.insert(0, "post", self.test_dataset["post"])

        df["label"] = self.test_dataset["label_name"]
        records_table = self._wandb.Table(dataframe=df)

        self._wandb.log({"test/probability": records_table})

        # Class prediction
        out = np.argmax(prob.numpy(), axis=1)
        self._wandb.log(
            {
                "test/conf_mat": wandb.plot.confusion_matrix(
                    y_true=self.test_dataset["labels"],
                    preds=out,
                    class_names=self.class_names,
                )
            }
        )

        # Log test metrics
        new_metrics = dict()
        test_prefix_len = len("test_")
        for k, v in predictions.metrics.items():
            new_metrics["test/" + k[test_prefix_len:]] = v
        self._wandb.log(new_metrics)

        #generate_qualitative_results(df, self.class_names, self._wandb)

        super().on_train_end(args, state, control, **kwargs)


class CustomDataCollator:
    def __init__(
        self,
        context_tokenizer,
        tweet_tokenizer,
    ):
        self.context_tokenizer = context_tokenizer
        self.tweet_tokenizer = tweet_tokenizer

    def __call__(self, data):

        tweet_ids = self.tweet_tokenizer(
            [d["post"] for d in data], padding="longest", return_tensors="pt"
        )
        tweet_ids["tweet_input_ids"] = tweet_ids.pop("input_ids")
        tweet_ids["tweet_attention_mask"] = tweet_ids.pop("attention_mask")

        context_ids = self.context_tokenizer(
            [d["context"] for d in data],
            padding="longest",
            return_tensors="pt",
            max_length=512,
        )
        context_ids["context_input_ids"] = context_ids.pop("input_ids")
        context_ids["context_attention_mask"] = context_ids.pop("attention_mask")

        output = dict(tweet_ids, **context_ids)

        if "labels" in data[0]:
            output["labels"] = torch.as_tensor([d["labels"] for d in data])
        output["emotions"] = torch.as_tensor([d["emotions"] for d in data])

        if "token_type_ids" in output:
            del output["token_type_ids"]

        # print('output ', output)
        return output