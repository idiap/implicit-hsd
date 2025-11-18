# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

from gte.models_space.model_wrapper import ModelWrapper
from transformers import AutoTokenizer, AutoModel
from gte.gte_model import GteModel
from peft import LoraConfig, get_peft_model
import torch


class Qwen27Wrapper(ModelWrapper):
    def __init__(self):
        self.model_name = "Alibaba-NLP/gte-Qwen2-7B-instruct"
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
        last_hidden_states = x.last_hidden_state
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device),
                sequence_lengths,
            ]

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
