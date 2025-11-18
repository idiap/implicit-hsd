# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import numpy as np
import wandb
import evaluate


class Metrics():
    def __init__(self):
        self.recall_metric = evaluate.load('recall')
        self.precision_metric = evaluate.load('precision')
        self.accuracy_metric = evaluate.load("accuracy")
        self.f1_metric = evaluate.load("f1")

    def compute(self, eval_pred):
        pred, labels = eval_pred
        model_prediction = np.argmax(pred, axis=1) # model ouputs logits for numerical stability
        metrics = dict()
        metrics.update(self.compute_binary(model_prediction, labels))

        return metrics

    def compute_binary(self, pred, labels):
        label_targets = [0, 1] # hate:1, not_hate:0
        label_dict = {
            0:'not_hate',
            1:'hate'
        }

        test_dict = {}
        for label_target in label_targets:
            pred_target = np.array(pred == label_target, dtype=np.int32)
            labels_target = np.array(labels == label_target, dtype=np.int32)
            current_dict = {
                f'{label_dict[label_target]}/recall' : self.recall_metric.compute(predictions=pred_target, references=labels_target)['recall'],
                f'{label_dict[label_target]}/accuracy' : self.accuracy_metric.compute(predictions=pred_target, references=labels_target)['accuracy'],
                f'{label_dict[label_target]}/precision' : self.precision_metric.compute(predictions=pred_target, references=labels_target)['precision'],
                f'{label_dict[label_target]}/f1' : self.f1_metric.compute(predictions=pred_target, references=labels_target)['f1'],
            }
            test_dict.update(current_dict)

        # overall (hate as positive)
        current_dict = {
            f'overall/recall-macro' : self.recall_metric.compute(predictions=pred, references=labels, average='macro')['recall'],
            f'overall/precision-macro' : self.precision_metric.compute(predictions=pred, references=labels, average='macro')['precision'],
            f'overall/f1-weighted' : self.f1_metric.compute(predictions=pred, references=labels, average='weighted')['f1'],
            f'overall/f1-macro' : self.f1_metric.compute(predictions=pred, references=labels, average='macro')['f1'],
            f'overall/accuracy-binary' : self.accuracy_metric.compute(predictions=pred, references=labels)['accuracy'],
        }
        test_dict.update(current_dict)

        return test_dict

