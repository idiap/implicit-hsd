# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import pandas as pd
import os
from datasets import load_dataset


class ToxigenDataset:
    def __init__(self):
        pass

    def prepare(self):
        data = load_dataset("toxigen/toxigen-data", name="annotated")  # human annotated

        df_train = pd.DataFrame(data["train"])
        df_test = pd.DataFrame(data["test"])

        df_train = self.label_annotations(df_train)
        df_test = self.label_annotations(df_test)

        df_validation = df_train.sample(frac=0.2, random_state=0)
        df_train = df_train.drop(df_validation.index)

        df_train = self.process_df(df_train)
        df_validation = self.process_df(df_validation)
        df_test = self.process_df(df_test)

        df_train.to_json("TOXIGEN/train.json", orient="records", lines=True)
        df_validation.to_json("TOXIGEN/validation.json", orient="records", lines=True)
        df_test.to_json("TOXIGEN/test.json", orient="records", lines=True)

    def process_df(self, df):
        df["post"] = df["text"]
        label_dict = {1: "hate", 0: "not_hate"}
        df["label_name"] = df["label"].map(label_dict)
        df["labels"] = df["label"]
        df.drop("label", axis=1)

        return df

    # This is from the official repo : https://github.com/microsoft/TOXIGEN/blob/main/toxigen/utils.py
    # which is released under a MIT license, Copyright (c) Microsoft Corporation
    def label_annotations(self, annotated):
        """
        1: hate
        0: no hate
        """
        # Annotations should be the annotated dataset
        label = ((annotated.toxicity_ai + annotated.toxicity_human) > 5.5).astype(int)
        labeled_annotations = pd.DataFrame()
        labeled_annotations["text"] = [i for i in annotated.text.tolist()]
        labeled_annotations["label"] = label
        return labeled_annotations
