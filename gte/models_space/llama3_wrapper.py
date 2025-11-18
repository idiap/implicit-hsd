# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

from gte.models_space.model_wrapper import ModelWrapper
from transformers import AutoTokenizer, AutoModel
from gte.gte_model import GteModel
from gte.linear_prob_generative_model import LinearProbingGenerativeModel
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, BitsAndBytesConfig
import torch


class Llama3Wrapper(ModelWrapper):
    def __init__(self):
        self.model_name = "meta-llama/Meta-Llama-3-8B"
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.pad_token = self.tokenizer.eos_token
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
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = GteModel(
            model_name=self.model_name,
            encoder=self.encode,
            num_labels=2,
            label_weights=weights,
            dropout=dropout,
            quantization_config=quantization_config,
        )

        return model

    def get_linear_probing_model(self, weights, dropout):
        model = LinearProbingGenerativeModel(
            model_name=self.model_name,
            encoder=self.encode,
            num_labels=2,
            label_weights=weights,
            dropout=dropout,
        )

        config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=0.1,
            bias="none",
            modules_to_save=["classifier"],
        )

        model = get_peft_model(model, config)
        model.print_trainable_parameters()

        return model
