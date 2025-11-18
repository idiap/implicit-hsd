# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import pandas as pd


class SBICDataset:
    def __init__(self):
        self.train_file = "SBIC/SBIC.v2.agg.trn.csv"
        self.val_file = "SBIC/SBIC.v2.agg.dev.csv"
        self.test_file = "SBIC/SBIC.v2.agg.tst.csv"

    def prepare(self):
        df_train = pd.read_csv(self.train_file)
        df_validation = pd.read_csv(self.val_file)
        df_test = pd.read_csv(self.test_file)

        df_train = self.process_df(df_train)
        df_validation = self.process_df(df_validation)
        df_test = self.process_df(df_test)

        df_train.to_json("SBIC/train.json", orient="records", lines=True)
        df_validation.to_json("SBIC/validation.json", orient="records", lines=True)
        df_test.to_json("SBIC/test.json", orient="records", lines=True)

    def process_df(self, df):
        label_dict = {1: "hate", 0: "not_hate"}
        df["labels"] = df["offensiveYN"].apply(lambda x: 1 if x >= 0.5 else 0)
        df["label_name"] = df["labels"].map(label_dict)

        return df
