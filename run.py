# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import os
import sys

import torch

from tqdm import tqdm
import argparse

from transformers import AutoTokenizer, TrainingArguments, Trainer, set_seed
from datasets import load_dataset

import wandb

from bert.metrics import Metrics

from utils.utils import (
    CustomDataCollator,
    get_class_weights,
    prepare_dataset,
    apply_softmax,
    WandbPredictionCallback,
)



# Set the seed to the reproducibility
set_seed(0)

batch_size = 16
dropout = 0.2
weight_decay = 0.5
lr = 2e-6
device = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description="Run the training")

    parser.add_argument("--use_subset", action="store_true",
                    help="Set only a subset for the training")

    parser.add_argument("--run_ablation", action="store_true",
                    help="Enable the training of the ablation study")

    parser.add_argument(
        "--use_model",
        type=str,
        default="concat",   #concat, query, moe, adaptive
        help="Select the model to use for training",
    )

    parser.add_argument("--save_folder", type=str, default="model")

    args = parser.parse_args()

    return args


def main():
    args = parse_args()

    if args.use_model not in ["concat", "query", "moe", "adaptive"]:
        raise ValueError(f"Model {args.use_model} not recognized, possible values are: ['concat', 'query', 'moe', 'adaptive']")

    if (args.use_model != "concat") and args.run_ablation:
        raise ValueError("Ablation study is only possible with the 'concat' model")

    if not os.path.exists(args.save_folder):
        os.makedirs(args.save_folder, exist_ok=True)

    tweet_tokenizer = AutoTokenizer.from_pretrained("vinai/bertweet-base")
    context_tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")

    dataset = load_dataset("data/ihc_pureContext")

    dataset = prepare_dataset(tweet_tokenizer, dataset)
    if args.use_subset:
        for split in dataset:
            dataset[split] = dataset[split].select(range(500))

    


    weights = get_class_weights(dataset["train"])
    label2idx = dict()
    idx2label = dict()

    for sample in dataset["train"]:
        idx = sample["labels"]
        name = sample["label_name"]

        if idx not in idx2label:
            idx2label[idx] = name

        if name not in label2idx:
            label2idx[name] = idx

    label_names = list(label2idx.keys())

    data_collator = CustomDataCollator(
        context_tokenizer,
        tweet_tokenizer,
    )

    num_labels = 2
    print(f"num of labels {num_labels}")
    match args.use_model:
        case "concat":
            from bert.model_concatenation import CustomModel
        case "query":
            from bert.model_query import CustomModel
        case "moe":
            from bert.model_moe import CustomModel
        case "adaptive":
            from bert.model_adaptive_fusion import CustomModel
            

    def init_model():
        model = CustomModel(
            num_labels=num_labels,
            emotion_size=len(dataset["train"][0]["emotions"]),
            label_weights=weights,
            dropout=dropout,
            use_context=use_context,
            use_emotion=use_emotion,
        )
        return model

    context_param = [True]
    emotion_param = [True]

    if args.run_ablation:
        context_param.append(False)
        emotion_param.append(False)

    for use_context in context_param:
        for use_emotion in emotion_param:
            name = "TweetBERT"
            if args.use_model == "concat":
                if use_context:
                    name += " + context"
                if use_emotion:
                    name += " + emotions"
            else:
                name += f"_{args.use_model}"

            
            wandb.init(name=name, project="implicit-hsd")

            m = Metrics(idx2label)

            output_dir_path = os.path.join(args.save_folder, name)
            training_args = TrainingArguments(
                output_dir=output_dir_path,
                learning_rate=lr,
                warmup_ratio=0.2,
                weight_decay=weight_decay,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                num_train_epochs=14,
                logging_strategy="steps",
                logging_steps=100,
                eval_strategy="epoch",
                save_strategy="epoch",
                load_best_model_at_end=True,
                metric_for_best_model="overall/f1-weighted",
                greater_is_better=True,
                report_to="wandb",
                bf16=True,
                remove_unused_columns=False,
            )

            eval_dataset = dataset["validation"]

            trainer = Trainer(
                model_init=init_model,
                args=training_args,
                train_dataset=dataset["train"],
                eval_dataset=eval_dataset,
                data_collator=data_collator,
                compute_metrics=m.compute,
                preprocess_logits_for_metrics=apply_softmax,
            )

            test_dataset = dataset["test"]

            callback = WandbPredictionCallback(trainer, test_dataset, label_names)

            trainer.add_callback(callback)

            try:
                trainer.train()

                save_name = name

                torch.save(trainer.model, f"{args.save_folder}/{save_name}.pth")
            except Exception as e:
                raise e
            finally:
                wandb.finish()
                del trainer
                torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
