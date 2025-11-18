# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import torch
import torch.nn as nn
from transformers import AutoModel, BitsAndBytesConfig


class GenerativeModel(nn.Module):
    def __init__(
        self,
        model_name,
        encoder,
        label_weights,
        num_labels=2,
        dropout=0.0,
        device="cuda",
        quantization_config=None,
        hidden_size=None,
    ):
        super().__init__()

        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            quantization_config=quantization_config,
            output_hidden_states=False,
            output_attentions=False,
            torch_dtype=torch.float16,
        )

        # Some models like Jasper have multiple output vectors and we choose it
        if hidden_size is not None:
            hidden_size = hidden_size
        else:
            hidden_size = self.model.config.hidden_size

        self.classifier = self.build_classifier(hidden_size, dropout, num_labels)
        self._init_weights(self.classifier)
        self.num_labels = num_labels
        self.loss_fct = nn.CrossEntropyLoss(weight=label_weights)
        self.encoder = encoder
        self.device = device

    def build_classifier(self, hidden_size, dropout, num_labels):
        """
        The classifier is a 2 layer MLP with dropout and LeakyRelu
        """
        dims = [hidden_size, hidden_size]
        layers = list()
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.Dropout(dropout))
            layers.append(nn.LeakyReLU())
            layers.append(nn.LayerNorm(dims[i + 1]))
        layers.append(nn.Linear(dims[-1], num_labels))
        return nn.Sequential(*layers)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight)
            module.bias.data.zero_()

    def forward(
        self,
        input_ids,
        attention_mask,
        labels: torch.LongTensor,
    ):
        x = self.model(input_ids=input_ids)
        x = self.encoder(x)
        # x = x[:, -1, :]
        x = x.mean(dim=1)
        logits = self.classifier(x)
        loss = self.loss_fct(logits, labels)
        print("logits.shape:", logits.shape)  # should be [8, num_labels]
        print("labels.shape:", labels.shape)  # should be [8]
        print("labels dtype:", labels.dtype)  # should be torch.long
        print("labels:", labels)
        print("logits ", logits)
        # loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        # loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        return loss, logits
