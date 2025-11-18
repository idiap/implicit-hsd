# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

from gte.models_space.model_wrapper import ModelWrapper
from transformers import AutoTokenizer, AutoModel
from gte.gte_model import GteModel
from gte.linear_prob_gte_model import LinearProbingGteModel
from peft import LoraConfig, get_peft_model


class StellaWrapper(ModelWrapper):
    def __init__(self, instruct_type: int = 0):
        self.model_name = "dunzhang/stella_en_1.5B_v5"
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )

        if instruct_type == 0:
            self.base_instruct = (
                f"Instruct: classify the following in no hate or hate.\nQuery: "
            )
        elif instruct_type == 1:
            self.base_instruct = f""
        elif instruct_type == 2:
            prompt = (
                "Instruct: As a content moderation assistant, classify the following tweet as 'hate' or 'non-hate'. "
                "Tweets may originate from extremist groups (e.g., White Nationalist, Neo-Nazi, Anti-Immigrant, Anti-Muslim, Anti-LGBTQ, KKK) or non-extremist sources and may contain sarcasm, satire, stereotypes, metaphor, irony, or misinformation. "
                "Provide only the single label 'hate' if the tweet contains hate speech or extremist content targeting a protected group; otherwise, label it 'non-hate'. "
                "Do not include any other words, explanations, or punctuation.\n"
                "Query: "
            )
            self.base_instruct = prompt
        else:
            raise Exception("Unknown instruct type")

    def process_data(self, dataset):
        def instruct_augment(data):
            data["post"] = self.base_instruct + data["post"]
            return data

        for split in dataset:
            dataset[split] = dataset[split].map(instruct_augment)

        return dataset

    def encode(self, x, attention_mask):
        last_hidden_state = x[0]
        last_hidden = last_hidden_state.masked_fill(
            ~attention_mask[..., None].bool(), 0.0
        )
        query_vectors = last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
        return query_vectors

    def get_tokenizer(self):
        return self.tokenizer

    def get_model_name(self):
        return self.model_name

    def get_model(self, weights, dropout):
        model = GteModel(
            model_name=self.model_name,
            encoder=self.encode,
            num_labels=2,
            label_weights=weights,
            dropout=dropout,
        )

        return model

    def get_linear_probing_model(self, weights, dropout):
        model = LinearProbingGteModel(
            model_name=self.model_name,
            encoder=self.encode,
            num_labels=2,
            label_weights=weights,
            dropout=dropout,
        )

        return model
