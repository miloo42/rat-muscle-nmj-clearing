"""ratmus8 trainers (added 2026-12-09, copy kept in X:\2026_10_ratmus8\4_nnUNet\custom_trainers).

nnUNetTrainer_100epochs_os66: 100 epochs, 66% of patches forced to contain foreground (default 33%).
Used to fine-tune from the round-1 model (Dataset005) on Dataset006 after a from-scratch run
collapsed to all-background output (sparse NMJs, many empty chunks).
"""
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_100epochs_os66(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.oversample_foreground_percent = 0.66


class nnUNetTrainer_1000epochs_os66(nnUNetTrainer):
    """2026-12-14: from scratch on Dataset007 (rounds 1-3 train, round 4 val), nnU-Net default length."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000
        self.oversample_foreground_percent = 0.66
