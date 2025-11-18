# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

from gte.models_space.model_wrapper import ModelWrapper
from transformers import AutoTokenizer, AutoModel
from gte.gte_model import GteModel
from gte.linear_prob_gte_model import LinearProbingGteModel
from peft import LoraConfig, get_peft_model


class JasperWrapper(ModelWrapper):
    def __init__(self):
        self.model_name = "infgrad/jasper_en_vision_language_v1"
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.base_instruct = (
            f"Instruct: classify the following in no hate or hate.\nQuery: "
        )

    def process_data(self, dataset):
        def instruct_augment(data):
            data["post"] = self.base_instruct + data["post"]
            return data

        for split in dataset:
            dataset[split] = dataset[split].map(instruct_augment)

        return dataset

    def encode(self, x, attention_mask):
        last_hidden_state = x["sentence_embedding"]
        query_vectors = last_hidden_state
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
            hidden_size=1024,
        )

        return model

    def get_linear_probing_model(self, weights, dropout):
        model = LinearProbingGteModel(
            model_name=self.model_name,
            encoder=self.encode,
            num_labels=2,
            label_weights=weights,
            dropout=dropout,
            hidden_size=1024,
        )

        return model
