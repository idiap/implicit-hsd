# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import os
import sys
import torch
import argparse

from transformers import TrainingArguments, Trainer, set_seed
from gte.registry import (
    get_models,
    check_model_names,
    check_dataset_names,
    available_datasets,
)

import wandb
from gte.gte_metrics import Metrics
from utils.utils import get_class_weights, WandbPredictionCallback
from data.dataset import HateDataset
from utils.gte_utils import GteDataCollator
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
from functools import partial

# Same hyperparameters for every experiments for the moment except nvembed needs bs=8 or we get cuda oom
batch_size = 16
dropout = 0.2
weight_decay = 0.5
lr = 2e-6
num_train_epoch = 4
device = "cuda" if torch.cuda.is_available() else "cpu"

fine_tune_conf = {"batch_size": 80, "lr": 2e-6, "num_train_epoch": 4}

debug_conf = {"batch_size": 40, "lr": 2e-6, "num_train_epoch": 1}

qwen_tune_conf = {"batch_size": 20, "lr": 2e-5, "num_train_epoch": 8}

nvembed_fine_tune_conf = {"batch_size": 8, "lr": 2e-6, "num_train_epoch": 4}

linear_probing_conf = {"batch_size": 512, "lr": 2e-3, "num_train_epoch": 20}

nvembed_linear_probing_conf = {"batch_size": 64, "lr": 2e-4, "num_train_epoch": 20}

current_conf = debug_conf
batch_size = current_conf["batch_size"]
lr = current_conf["lr"]
num_train_epoch = current_conf["num_train_epoch"]
number_of_run_per_experiment = 1


def main(models_list, datasets):
    """
    We support different in/cross datasets experiments with different wrappers. Everything is logged to wandb.

    A wrapper is just loading the model and do some specific things to the model to get the same training for every model.
    """
    experiment_list = [
        ("ihc_pure", "ihc_pure"),
        ("ihc_pure", "SBIC"),
        ("ihc_pure", "TOXIGEN"),
        ("ihc_pure", "dynahate"),  # cross dataset experiments from IHC
        ("SBIC", "SBIC"),
        ("SBIC", "ihc_pure"),
        ("SBIC", "TOXIGEN"),
        ("SBIC", "dynahate"),  # cross dataset experiments from SBIC
        (
            "TOXIGEN",
            "TOXIGEN",
        ),
        # in dataset experiments
        ("dynahate", "dynahate"),
    ]

    experiment_list = generate_experiment_list(datasets)

    # which models will be run, pay attention to configurations aswell
    wrappers = ["e5", "stella", "nvembed"]
    wrappers = models_list

    # available wrappers
    wrapper_dict = {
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

    # If set to false, we do fine-tunning on the model + classification layer
    linear_probing = False

    print("Start training")
    for wrapper in wrappers:
        for train_dataset_name, test_dataset_name in experiment_list:
            experiment_name = f"{wrapper}-{train_dataset_name}-{test_dataset_name}"
            if linear_probing:
                experiment_name += "-linear_probing"

            wrapper_train(
                wrapper_dict[wrapper],
                experiment_name,
                train_dataset_name,
                test_dataset_name,
                linear_probing,
            )


def generate_experiment_list(lists):
    ret = []
    for l in lists:
        current = []
        for dataset in available_datasets:
            current.append((l, dataset))
    return ret


def wrapper_train(wrapper, name, train_dataset_name, test_dataset_name, linear_probing):
    """
    For each wrapper and dataset, we do 5 runs with different seed. We then need to compute by hand the mean and std from wandb.
    """
    tokenizer = wrapper.get_tokenizer()

    """Available dataset : ihc_pure, SBIC, TOXIGEN, dynahate"""
    dataset_object = HateDataset(
        is_binary=True,
        path=os.path.join("data", train_dataset_name),
        test_path=os.path.join("data", test_dataset_name),
    )
    dataset = dataset_object.get(to_binary=True)
    dataset = wrapper.process_data(dataset)
    weights = get_class_weights(dataset["train"])  # data weights

    label_names = ["not_hate", "hate"]
    data_collator = GteDataCollator(tokenizer)

    if linear_probing:
        model_init_fn = partial(wrapper.get_linear_probing_model, weights, dropout)
    else:
        model_init_fn = partial(wrapper.get_model, weights, dropout)

    m = Metrics()
    for seed in range(number_of_run_per_experiment):
        # Set the seed to the reproducibility
        set_seed(seed)
        train(seed, name, model_init_fn, dataset, data_collator, m.compute, label_names)


def train(seed, name, model_init_fn, dataset, data_collator, compute_fn, label_names):
    wandb_name = f"{name}_seed-{seed}"
    wandb.init(name=wandb_name, project="DL_final")

    output_dir_path = os.path.join("model", name)
    training_args = TrainingArguments(
        output_dir=output_dir_path,
        learning_rate=lr,
        warmup_ratio=0.2,
        weight_decay=weight_decay,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epoch,
        logging_strategy="steps",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="overall/f1-weighted",
        greater_is_better=True,
        report_to="wandb",
        bf16=True,
        remove_unused_columns=False,
        label_names=["labels"],
    )

    def apply_softmax(logits, labels):
        torch.cuda.empty_cache()
        if isinstance(logits, tuple):  # weird format when using lora
            logits = logits[1]
        return torch.nn.functional.softmax(logits, dim=1)

    trainer = Trainer(
        model_init=model_init_fn,
        args=training_args,
        # for some reason using set_seed() was not sufficient
        train_dataset=dataset["train"].shuffle(seed=seed),
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_fn,
        preprocess_logits_for_metrics=apply_softmax,
    )

    trainer.can_return_loss = True  # need to inlcude it due to a bug in PEFT

    callback = WandbPredictionCallback(trainer, dataset["test"], label_names)
    trainer.add_callback(callback)

    try:
        trainer.train()

        save_name = name
        # shutil.rmtree(output_dir_path)
        torch.cuda.empty_cache()

        torch.save(trainer.model, f"{output_dir_path}/{save_name}.pth")
    except Exception as e:
        raise e
    finally:
        wandb.finish()
        del trainer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GTE training")
    models_default = ["e5", "stella", "nvembed"]
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        help="<Required> models to train",
        default=models_default,
    )
    parser.add_argument(
        "-d",
        "--datasets",
        nargs="+",
        help="<Required> datasets to use for training, the script performs in-dataset and cross-dataset in any case",
        default=["ihc_pure", "SBIC"],
    )

    args = parser.parse_args()

    models_list = args.models
    check_model_names(models_list)

    print("Model that will be trained : ", models_list)

    datasets = args.datasets
    check_dataset_names(datasets)
    print("Datasets that will be used : ", datasets)

    sys.exit(main(models_list, datasets))
