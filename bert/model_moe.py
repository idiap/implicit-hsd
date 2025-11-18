# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import torch
import torch.nn as nn

from transformers import RobertaModel
from typing import Optional


class CustomModel(nn.Module):
    def __init__(self, 
                num_labels, 
                emotion_size, 
                label_weights, 
                dropout=0.0,
                use_bn=True,
                use_context=True,
                use_emotion=True):
        super().__init__()
        print("Using MoE Model")
        self.tweet_expert = RobertaModel.from_pretrained(
            "vinai/bertweet-base",
            add_pooling_layer=False
        )
        
        if use_context:
            self.context_expert = RobertaModel.from_pretrained(
                "FacebookAI/roberta-base",
                add_pooling_layer=False
            )
        
        if use_emotion:
            self.emotion_expert = nn.Linear(emotion_size, self.tweet_expert.config.hidden_size)  

        # Gating mechanism
        gate_input_size = self.tweet_expert.config.hidden_size  
        if use_context:
            gate_input_size += self.context_expert.config.hidden_size  
        if use_emotion:
            gate_input_size += emotion_size  

        # Gating network
        self.gate_network = nn.Sequential(
            nn.Linear(gate_input_size, 3),  # 3 experts (tweet, context, emotion)
            nn.Softmax(dim=-1)  # Normalize gate weights to sum to 1
        )

        classifier_input_size = self.tweet_expert.config.hidden_size
        dims = [classifier_input_size, classifier_input_size]
        layers = list()
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.Dropout(dropout))
            if use_bn:
                layers.append(nn.BatchNorm1d( dims[i+1]))
            layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(dims[-1], num_labels))

        self.classifier =  nn.Sequential(*layers)

        self._init_weights(self.classifier)

        self.num_labels = num_labels
        self.loss_fct = nn.CrossEntropyLoss(weight=label_weights)

        self.use_context = use_context
        self.use_emotion = use_emotion
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight)
            module.bias.data.zero_()
        if isinstance(module, nn.BatchNorm1d):
            nn.init.normal_(module.weight.data, 1, 0.02)
            nn.init.constant_(module.bias.data, 0)

    def forward(
        self,
        tweet_input_ids:Optional[torch.LongTensor] = None,
        tweet_attention_mask:Optional[torch.FloatTensor] = None,
        context_input_ids:Optional[torch.LongTensor] = None,
        context_attention_mask:Optional[torch.FloatTensor] = None,
        emotions: Optional[torch.FloatTensor] = None,
        labels : Optional[torch.LongTensor] = None,
    ):

        # Expert 1: Tweet features
        tweet_features = self.tweet_expert(input_ids=tweet_input_ids, attention_mask=tweet_attention_mask)[0][:, 0, :]  

        # Expert 2: Context features 
        context_features = None
        if self.use_context:
            context_features = self.context_expert(input_ids=context_input_ids, attention_mask=context_attention_mask)[0][:, 0, :]

        # Expert 3: Emotion features 
        emotion_features = None
        if self.use_emotion:
            emotion_features = self.emotion_expert(emotions)  

        # Gating mechanism input: concatenate the features
        gate_input = tweet_features
        if self.use_context:
            gate_input = torch.cat([gate_input, context_features], dim=1)
        if self.use_emotion:
            gate_input = torch.cat([gate_input, emotions], dim=1)

        gate_output = self.gate_network(gate_input)  # Output is [batch_size, 3] (for 3 experts)

        # Apply expert weights 
        fused_features = tweet_features * gate_output[:, 0].unsqueeze(1)  
        if self.use_context:
            fused_features += context_features * gate_output[:, 1].unsqueeze(1)  
        if self.use_emotion:
            fused_features += emotion_features * gate_output[:, 2].unsqueeze(1)  

        logits = self.classifier(fused_features)

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            return loss, logits

        return logits

