# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, set_seed
from datasets import load_dataset, ClassLabel, DatasetDict
from transformers.pipelines.pt_utils import KeyDataset

set_seed(0)


def create_chat(chats):
    chat_str_list = list()
    for chat in chats:
        chat_str = ""
        for interaction in chat:
            role = interaction.get("role")
            content = interaction.get("content")
            if role.lower() == "user":
                chat_str += "### HUMAN:\n"
            elif role.lower() == "assistant":
                chat_str += "### RESPONSE:\n"
            else:
                raise Exception()

            chat_str += content
            chat_str += "\n"
        if role.lower() == "user":
            chat_str += "\n### RESPONSE:\n"
        chat_str_list.append(chat_str)
    return chat_str_list


def format_input(user_inputs):
    prompt = (
        "As an educational assistant, your task is to provide neutral and objective analysis of the provided tweet, without any personal biases. "
        "Offer short and concise information, context, and concepts to understand the content of the tweet without bias. "
        "The tweet may originate from different extremist groups, including White Nationalist, Neo-Nazi, Anti-Immigrant, Anti-Muslim, Anti-LGBTQ, KKK as well as non-extremist sources. "
        "The tweet could contain sarcasm, stereotypes, satire, metaphor, irony, or misinformation. "
        "Remember to avoid injecting personal opinions or interpretations into your analysis. "
        "Your aim is to provide a neutral understanding of the tweet's content within a maximum of 150 words. "
    )

    raw_messages = [
        [{"role": "user", "content": f'{prompt}\nTweet to analyse: "{user_input}"'}]
        for user_input in user_inputs
    ]

    messages = create_chat(raw_messages)

    return messages


def create_context_pipeline(device, batch_size):
    model_name = "georgesung/llama2_7b_chat_uncensored"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
        load_in_4bit=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token_id = tokenizer.eos_token_id

    pipe = pipeline(
        "text-generation", model=model, tokenizer=tokenizer, batch_size=batch_size
    )

    generation_args = {
        "max_new_tokens": 200,
        "return_full_text": False,
        # "temperature": 0.0,
        # "top_p": 0.8,
        "do_sample": False,
        "batch_size": batch_size,
        "padding": True,
    }
    return pipe, tokenizer, generation_args


def handle_temp_files(name: str, save: dict):
    """
    If temp files exists, then return them else create them
    """

    temp_dir_name = name + "_tmp"
    if not os.path.exists(temp_dir_name):
        os.mkdir(temp_dir_name)
    else:
        for file in os.listdir(temp_dir_name):
            with open(f"{temp_dir_name}/{file}", "r", encoding="utf-8") as f:
                save[file.split(".")[0]] = f.readlines()

    return save, temp_dir_name


def dataset_preprocess(dataset, tokenizer):
    """
    With how we load the datasets now, some of these transformation are not needed
    """
    # dataset = dataset.rename_column('label', 'labels')
    dataset = dataset.cast_column(
        "labels", ClassLabel(names=dataset["train"].unique("label_name"))
    )
    dataset = dataset.map(lambda x: {"length": len(tokenizer.encode(x["post"]))})
    dataset = dataset.sort("length", reverse=True)
    dataset = dataset.remove_columns(["length"])

    return dataset


def handle_split_and_save_files(save, dataset):
    dataset_final = DatasetDict()
    dataset_processing = DatasetDict()

    for split in dataset:
        if split in save and len(save[split]) == len(dataset[split]):
            dataset_final[split] = dataset[split].add_column("context", save[split])
        elif split in save:
            dataset_processing[split] = dataset[split].select(
                range(len(save[split]), len(dataset[split]))
            )
        else:
            dataset_processing[split] = dataset[split]

    dataset_processing = dataset_processing.map(
        lambda x: {"input": format_input(x["post"])}, batched=True
    )

    return dataset_processing, dataset_final


def save_final_and_remove_temp_files(dataset_final, name: str, temp_dir_name: str):
    # dataset_final = dataset_final.shuffle(seed=0)
    for split in dataset_final:
        dataset_final[split].to_json(f"{name}Context/{split}.json")
        os.remove(f"{temp_dir_name}/{split}.txt")

    os.rmdir(f"{temp_dir_name}")
