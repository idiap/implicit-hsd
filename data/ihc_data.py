# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import os
from functools import partial
from typing import Tuple
import pandas as pd


class IHCDataset:
    def __init__(
        self, data_dir: str = "ihc_pure", out_dir: str = "ihc_pure", seed: int = 42
    ):
        self.data_dir = data_dir
        self.out_dir = out_dir or data_dir
        os.makedirs(self.out_dir, exist_ok=True)

        self.seed = seed

        # Output file paths
        self.train = os.path.join(self.out_dir, "train.tsv")
        self.validation = os.path.join(self.out_dir, "valid.tsv")
        self.test = os.path.join(self.out_dir, "test.tsv")

        self.train_json = os.path.join(self.out_dir, "train.json")
        self.validation_json = os.path.join(self.out_dir, "validation.json")
        self.test_json = os.path.join(self.out_dir, "test.json")

    def prepare(self):
        self.imp_preprocess()

        df_train = self.process_df(pd.read_csv(self.train, sep="\t"))
        df_valid = self.process_df(pd.read_csv(self.validation, sep="\t"))
        df_test = self.process_df(pd.read_csv(self.test, sep="\t"))

        df_train.to_json(self.train_json, orient="records", lines=True)
        df_valid.to_json(self.validation_json, orient="records", lines=True)
        df_test.to_json(self.test_json, orient="records", lines=True)

    def process_df(self, df: pd.DataFrame) -> pd.DataFrame:
        label_name_dict = {
            "not_hate": "not_hate",
            "implicit_hate": "hate",
        }
        label_dict = {"hate": 1, "not_hate": 0}
        out = df.copy()
        out["label_name"] = out["class"].map(label_name_dict)
        out["labels"] = out["label_name"].map(label_dict)
        return out

    def imp_preprocess(self):
        stg1, stg2, stg3 = self._load_stage_tables(self.data_dir)

        stg1_imp = stg1.loc[stg1["class"] == "implicit_hate", :]
        pure_imp = pd.merge(stg1_imp, stg2, how="inner", on="ID")
        pure_imp = pd.merge(pure_imp, stg3, how="inner", on="ID")

        if {"post_x", "post_y"}.issubset(pure_imp.columns):
            pure_imp["post"] = pure_imp[["post_x", "post_y"]].bfill(axis=1).iloc[:, 0]
            pure_imp = pure_imp.drop(columns=["post_x", "post_y"])

        stg1_not = stg1.loc[stg1["class"] == "not_hate", :]
        stg2_3_outer = pd.merge(stg2, stg3, how="outer", on="ID")
        pure_not = stg1_not.loc[~stg1_not["ID"].isin(stg2_3_outer["ID"]), :]

        pure_set = pd.concat([pure_imp, pure_not], join="outer").reset_index(drop=True)
        train, valid, test = self._split_df(pure_set, seed=self.seed)

        print("train size:", len(train))
        print("val size:", len(valid))
        print("test size:", len(test))
        print(
            "number of implicit_hate in train:",
            (train["class"] == "implicit_hate").sum(),
        )

        train.to_csv(self.train, sep="\t", index=False)
        valid.to_csv(self.validation, sep="\t", index=False)
        test.to_csv(self.test, sep="\t", index=False)

    def _load_stage_tables(
        self, root_dir: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        csv = partial(pd.read_csv, delimiter="\t", header=0)

        stg1_posts = csv(os.path.join(root_dir, "implicit_hate_v1_stg1_posts.tsv"))
        stg1_ids = csv(os.path.join(root_dir, "implicit_hate_v1_stg1.tsv"))

        stg2_posts = csv(os.path.join(root_dir, "implicit_hate_v1_stg2_posts.tsv"))
        stg2_ids = csv(os.path.join(root_dir, "implicit_hate_v1_stg2.tsv"))

        stg3_posts = csv(os.path.join(root_dir, "implicit_hate_v1_stg3_posts.tsv"))
        stg3_ids = csv(os.path.join(root_dir, "implicit_hate_v1_stg3.tsv"))
        stg3_posts = stg3_posts.dropna(axis=0).reset_index(drop=True)
        stg3_ids = stg3_ids.dropna(axis=0).reset_index(drop=True)
        stg1 = pd.merge(
            stg1_ids, stg1_posts, left_index=True, right_index=True, how="inner"
        )
        stg1 = stg1.drop("class_y", axis=1).rename(columns={"class_x": "class"})

        stg2 = pd.merge(
            stg2_ids, stg2_posts, left_index=True, right_index=True, how="inner"
        )
        stg2 = stg2.drop(
            [
                "implicit_class_x",
                "extra_implicit_class_x",
                "implicit_class_y",
                "extra_implicit_class_y",
            ],
            axis=1,
        )

        stg3 = pd.merge(
            stg3_ids, stg3_posts, left_index=True, right_index=True, how="inner"
        )
        stg3 = stg3.drop(["target_x", "target_y", "implied_statement_y"], axis=1)
        stg3 = stg3.rename(columns={"implied_statement_x": "implied_statement"})

        return stg1, stg2, stg3

    def _split_df(self, df: pd.DataFrame, seed: int = 42):
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        n = len(df)
        a, b = int(0.6 * n), int(0.8 * n)
        return df.iloc[:a], df.iloc[a:b], df.iloc[b:]
