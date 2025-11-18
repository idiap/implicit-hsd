# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import pandas as pd


class DynahateDataset:
    def __init__(self):
        self.file = "dynahate/Dynamically Generated Hate Dataset v0.2.3.csv"

    def prepare(self):
        df = pd.read_csv(self.file)
        df = self.process_df(df)

        df_train = df.sample(frac=0.6, random_state=0)
        df_validation = df.drop(df_train.index)
        df_test = df_validation.sample(frac=0.5, random_state=0)
        df_validation = df_validation.drop(df_test.index)

        df_train.to_json("dynahate/train.json", orient="records", lines=True)
        df_validation.to_json("dynahate/validation.json", orient="records", lines=True)
        df_test.to_json("dynahate/test.json", orient="records", lines=True)

    def process_df(self, df):
        label_name_dict = {
            "nothate": "not_hate",
            "hate": "hate",
        }
        label_dict = {"hate": 1, "not_hate": 0}

        df["label_name"] = df["label"]
        df["label_name"] = df["label_name"].map(label_name_dict)
        df["labels"] = df["label_name"].map(label_dict)
        df["post"] = df["text"]
        df = df.drop("label", axis=1)
        return df
