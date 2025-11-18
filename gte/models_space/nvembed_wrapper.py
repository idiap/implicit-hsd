# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

from gte.models_space.model_wrapper import ModelWrapper
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
import torch.nn.functional as F
import torch
from gte.gte_model import GteModel
from gte.linear_prob_gte_model import LinearProbingGteModel
from peft import LoraConfig, get_peft_model


class NvEmbedWrapper(ModelWrapper):
    def __init__(self):
        self.model_name = "nvidia/NV-Embed-v2"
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

    def encode(self, data, attention_mask):
        query_embeddings = F.normalize(data["sentence_embeddings"], p=2, dim=1)
        return query_embeddings.sum(dim=1)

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

        config = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "to_q", "to_kv", "to_out"],
            lora_dropout=0.05,
            bias="none",
            modules_to_save=["classifier"],
        )

        model = get_peft_model(model, config)
        model.print_trainable_parameters()

        return model

    def get_linear_probing_model(self, weights, dropout):
        model = LinearProbingGteModel(
            model_name=self.model_name,
            encoder=self.encode,
            num_labels=2,
            label_weights=weights,
            dropout=dropout,
        )

        config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "to_q", "to_kv", "to_out"],
            lora_dropout=0.1,
            bias="none",
            modules_to_save=["classifier"],
        )

        model = get_peft_model(model, config)
        model.print_trainable_parameters()

        return model
