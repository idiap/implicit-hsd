# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

from gte.models_space.stella_wrapper import StellaWrapper
from gte.models_space.nvembed_wrapper import NvEmbedWrapper
from gte.models_space.qwen2_1_5B_wrapper import Qwen215Wrapper
from gte.models_space.qwen2_7B_wrapper import Qwen27Wrapper
from gte.models_space.e5_wrapper import E5Wrapper
from gte.models_space.jasper_wrapper import JasperWrapper
from gte.models_space.modernbert_wrapper import ModernBertWrapper
from gte.models_space.llama3_wrapper import Llama3Wrapper
from gte.models_space.gemma3_wrapper import Gemma3Wrapper
from gte.models_space.qwen3_wrapper import Qwen3Wrapper


models = {
    "stella": StellaWrapper(),
    "e5": E5Wrapper(),
    "nvembed": NvEmbedWrapper(),
    "jasper": JasperWrapper(),
    "qwen2-1.5": Qwen215Wrapper(),
    "qwen2-7": Qwen27Wrapper(),
    "modernbert": ModernBertWrapper(),
    # "llama3": Llama3Wrapper(), # requires hf agreement
    # "gemma3": Gemma3Wrapper(), # requires hf agreement
    "qwen3": Qwen3Wrapper(),
}


def get_models(names: list[str]):
    try:
        return [models[name] for name in names]
    except KeyError:
        names = "".join([f"{keys} \n" for keys in models])
        print(
            "The model names specified does not exist. Add it or pick from :\n",
            names,
        )
        raise KeyError


def check_model_names(names: list[str]):
    for name in names:
        if name not in models.keys():
            raise Exception(
                f"Provided name : {name}, which is not available for a model's name"
            )
    print("Model names parsed correctly")


available_datasets = ("ihc_pure", "SBIC", "TOXIGEN", "dynahate")


def check_dataset_names(names: list[str]):
    for name in names:
        if name not in available_datasets:
            raise Exception(
                f"Provided name : {name}, which is not available for a dataset"
            )
    print("datasets  parsed correctly")
