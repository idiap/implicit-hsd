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
        print("Using Adaptive Fusion Model")
        self.tweet = RobertaModel.from_pretrained(
            "vinai/bertweet-base",
            add_pooling_layer=False)
        if use_context:
            self.context = RobertaModel.from_pretrained(
                "FacebookAI/roberta-base", 
                add_pooling_layer=False)

        classifier_input_size = self.tweet.config.hidden_size 
        if use_context:
            classifier_input_size += self.context.config.hidden_size
        if use_emotion:
            classifier_input_size += emotion_size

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
        
        self.alpha_tweet = nn.Parameter(torch.ones(1)) 
        self.alpha_context = nn.Parameter(torch.ones(1))
        self.alpha_emotion = nn.Parameter(torch.ones(1)) 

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

        tweet_features = self.tweet(input_ids=tweet_input_ids, attention_mask=tweet_attention_mask)[0]
        classifier_input = tweet_features[:,0,:]
        classifier_input  = classifier_input * torch.sigmoid(self.alpha_tweet)

        if self.use_context:
            context_features = self.context(input_ids=context_input_ids, attention_mask=context_attention_mask)[0][:,0,:]* torch.sigmoid(self.alpha_context)

            classifier_input = torch.cat([classifier_input, context_features], axis=1)
        if self.use_emotion:
            emotions = emotions* torch.sigmoid(self.alpha_emotion)
            classifier_input = torch.cat([classifier_input, emotions], axis=1)

        logits = self.classifier(classifier_input)

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            return loss, logits

        return logits
