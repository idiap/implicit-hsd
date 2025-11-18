# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

import numpy as np

import wandb

import evaluate


class Metrics():
    def __init__(self, idx2label, binary=True) :
        self.recall_metric = evaluate.load('recall')
        self.precision_metric= evaluate.load('precision')
        self.accuracy_metric = evaluate.load("accuracy")
        self.f1_metric = evaluate.load("f1")
        self.binary = binary

        self.bin_label2idx = {'hate' : 1, 'not_hate' : 0}
        self.bin_idx2label = {idx:name for name, idx in self.bin_label2idx.items()}

        self.idx2label = idx2label

    def convert_to_binary_hateful(self, prediction):
        return [self.bin_label2idx['not_hate'] if 'not_hate' == self.idx2label[p] else self.bin_label2idx['hate'] for p in prediction]
    
    def get_only_hateful(self, prediction, labels):
        new_prediction = list()
        new_labels = list()

        for pred, l in zip(prediction, labels):
            if self.idx2label[l] != 'not_hate':
                new_prediction.append(pred)
                new_labels.append(l)

        return new_prediction, new_labels

    def compute(self, eval_pred):
        pred, labels = eval_pred

        model_prediction = np.argmax(pred, axis=1)

        metrics = dict()

        # hotfix for binary only:
        if self.binary:
            metrics.update(self.compute_binary(model_prediction, labels))
            return metrics
  

        label_targets = [0, 1]
        for label_target in label_targets:
            metrics.update(self.metric_per_label_type(model_prediction, labels, label_target))

        hate_metrics = self.compute_hateful(model_prediction, labels)
        metrics.update(hate_metrics)    

        return metrics

    def compute_binary(self, pred, labels):
        if len(self.idx2label) != 2: # only runs if we are in binary mode (hate, not_hate)
            return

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

        # overall (hata as positiv)
        current_dict = {
            f'overall/recall-macro' : self.recall_metric.compute(predictions=pred, references=labels, average='macro')['recall'],
            f'overall/precision-macro' : self.precision_metric.compute(predictions=pred, references=labels, average='macro')['precision'],
            f'overall/f1-weighted' : self.f1_metric.compute(predictions=pred, references=labels, average='weighted')['f1'],
            f'overall/f1-macro' : self.f1_metric.compute(predictions=pred, references=labels, average='macro')['f1'],
            f'overall/accuracy-binary' : self.accuracy_metric.compute(predictions=pred, references=labels)['accuracy'],
        }
        test_dict.update(current_dict)

        return test_dict

    def compute_hateful(self, pred, labels):
        model_prediction_bin = self.convert_to_binary_hateful(pred)
        labels_bin = self.convert_to_binary_hateful(labels)

        subsection = "hateful"

        return {
            f'{subsection}/recall' : self.recall_metric.compute(predictions=model_prediction_bin, references=labels_bin)['recall'],

            f'{subsection}/accuracy' : self.accuracy_metric.compute(predictions=model_prediction_bin, references=labels_bin)['accuracy'],

            f'{subsection}/precision' : self.precision_metric.compute(predictions=model_prediction_bin, references=labels_bin)['precision'],

            f'{subsection}/f1' : self.f1_metric.compute(predictions=model_prediction_bin, references=labels_bin)['f1'],
        }
    
    

    

    def metric_per_label_type(self, pred, labels, label_target):
        # change pred and labels to target
        pred_target = np.array(pred == label_target, dtype=np.int32)
        labels_target = np.array(labels == label_target, dtype=np.int32)
        label_str = self.convert_label_to_str(label_target)

        return {
            f'{label_str}/recall' : self.recall_metric.compute(predictions=pred_target, references=labels_target, average='micro')['recall'],
            f'{label_str}/precision' : self.precision_metric.compute(predictions=pred_target, references=labels_target, average='micro')['precision'],
            f'{label_str}/f1' : self.f1_metric.compute(predictions=pred_target, references=labels_target, average='micro')['f1'],
        }

    def convert_label_to_str(self, label_target):
        match label_target:
            case 0:
                return "no_hate"
            case 1:
                return "hate"
            case _:
                raise Exception("label target not defined")