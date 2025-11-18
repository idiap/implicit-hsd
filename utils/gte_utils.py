# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import torch


class GteDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, data):
        if self.tokenizer is not None:
            data_ids = self.tokenizer(
                [datum["post"] for datum in data],
                padding="longest",
                max_length=512,
                truncation=True,
                return_tensors="pt",
            )
        else:
            data_ids = {
                "input_ids": torch.as_tensor([d["post"] for d in data]),
                "attention_mask": None,
            }

        output = dict(**data_ids)

        if "labels" in data[0]:
            output["labels"] = torch.as_tensor([d["labels"] for d in data])

        if "token_type_ids" in output:
            del output["token_type_ids"]

        return output
