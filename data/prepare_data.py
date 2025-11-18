# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

from ihc_data import IHCDataset
from dynahate_data import DynahateDataset
from toxigen_data import ToxigenDataset
from sbic_data import SBICDataset

available_datasets = {
    "ihc": IHCDataset,
    "dynahate": DynahateDataset,
    "toxigen": ToxigenDataset,
    "sbic": SBICDataset,
}
datasets_to_prepare = ["ihc", "dynahate", "toxigen", "sbic"]

if __name__ == "__main__":
    for dataset in datasets_to_prepare:
        dataset_object = available_datasets[dataset]()
        dataset_object.prepare()
        print(f"{dataset} prepared")

    print("All datasets have been processed. You are ready to train!")
