# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel
from typing import Optional


class CustomModel(nn.Module):
    def __init__(
        self, 
        num_labels, 
        emotion_size, 
        label_weights, 
        dropout=0.0,
        use_bn=True,
        use_context=True,
        use_emotion=True
    ):
        super().__init__()
        print("Using Shared Query Model")
        self.tweet = RobertaModel.from_pretrained(
            "vinai/bertweet-base",
            add_pooling_layer=False
        )
        if use_context:
            self.context = RobertaModel.from_pretrained(
                "FacebookAI/roberta-base", 
                add_pooling_layer=False
            )

        classifier_input_size = self.tweet.config.hidden_size
        # if use_context:
        #     classifier_input_size += self.context.config.hidden_size
        if use_emotion:
            classifier_input_size += emotion_size

        dims = [classifier_input_size, classifier_input_size]

        self.num_query = 8
        self.embed_dims = 768

        self.learnable_Q = nn.Parameter(torch.zeros(1, self.num_query, self.embed_dims))
        nn.init.kaiming_normal_(self.learnable_Q)

        self.query_positional_encoding = nn.Parameter(torch.zeros(1, self.num_query, self.embed_dims))
        nn.init.kaiming_normal_(self.query_positional_encoding)

        self.output_positional_encoding = nn.Parameter(torch.zeros(1, 1, self.embed_dims))
        nn.init.kaiming_normal_(self.output_positional_encoding)

        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.Dropout(dropout))
            if use_bn:
                layers.append(nn.BatchNorm1d(dims[i+1]))
            layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(dims[-1], num_labels))

        self.classifier = nn.Sequential(*layers)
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

    def multi_head_attention(self, query, key, value):
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) 
        attn_scores = attn_scores / (self.embed_dims ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)

        attended_output = torch.matmul(attn_weights, value)
        return attended_output

    def forward(
        self,
        tweet_input_ids: Optional[torch.LongTensor] = None,
        tweet_attention_mask: Optional[torch.FloatTensor] = None,
        context_input_ids: Optional[torch.LongTensor] = None,
        context_attention_mask: Optional[torch.FloatTensor] = None,
        emotions: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
    ):
        tweet_features = self.tweet(
            input_ids=tweet_input_ids, 
            attention_mask=tweet_attention_mask
        )[0]
        batch_size = tweet_features.size(0)

        queries_with_pos = self.learnable_Q + self.query_positional_encoding
        queries_with_pos = queries_with_pos.expand(batch_size, -1, -1)

        attention_output_tweet = self.multi_head_attention(
            queries_with_pos,
            tweet_features,
            tweet_features
        )

        if self.use_context:
            context_features = self.context(
                input_ids=context_input_ids,
                attention_mask=context_attention_mask
            )[0]
            attention_output_context = self.multi_head_attention(
                queries_with_pos,
                context_features,
                context_features
            )
        else:
            attention_output_context = torch.zeros_like(attention_output_tweet)

        fused_output = queries_with_pos + attention_output_tweet + attention_output_context
        fused_output = fused_output.mean(dim=1)

        if self.use_emotion:
            fused_output = torch.cat([fused_output, emotions], dim=-1)

        logits = self.classifier(fused_output)

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            return loss, logits

        return logits