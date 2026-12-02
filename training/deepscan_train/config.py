"""Training settings. Change values in the notebook's first cell, not here."""
from dataclasses import dataclass, field, asdict
from pathlib import Path

CLASSES = ["real", "face_swap", "ai_edited", "ai_generated"]


@dataclass
class Config:
    # which model to train: "scratch" (our own network) or "finetuned" (pretrained backbone)
    model: str = "scratch"
    finetune_arch: str = "convnext_tiny.fb_in22k_ft_in1k"   # timm name; "efficientnet_b0" is lighter
    image_size: int = 224
    pretrained: bool = True                                  # start the fine-tuned model from ImageNet weights

    # where things go
    data_dir: Path = Path("/content/data")                   # prepared images (local disk, fast)
    out_dir: Path = Path("/content/drive/MyDrive/DeepScan")  # checkpoints + exported models (Google Drive, safe)

    # dataset size per class (keeps a free Colab session under its time limit)
    per_class_train: int = 20000
    per_class_val: int = 2500
    per_class_test: int = 2500
    store_short_side: int = 512                              # images are saved this size (keeps fine AI detail; v2 used 288)
    native_crop_p: float = 0.5                               # share of training views cut at full stored resolution (not shrunk)
    extra_weight: float = 3.0                                # your own images are shown this many times more often

    # training
    epochs: int = 12
    batch_size: int = 64
    lr: float = 0.0
    weight_decay: float = 0.05
    label_smoothing: float = 0.05
    workers: int = 2
    amp: bool = True                                         # mixed precision; switched off automatically on GTX 16xx cards
    ema: float = 0.999                                       # keep a smoothed copy of the weights; usually generalises better
    patience: int = 4                                        # stop early after this many epochs without improvement
    time_budget_min: int = 150                               # stop training safely before Colab's limit
    seed: int = 42

    classes: list = field(default_factory=lambda: list(CLASSES))

    def __post_init__(self):
        self.data_dir, self.out_dir = Path(self.data_dir), Path(self.out_dir)
        if not self.lr:
            if self.model == "scratch":
                self.lr = 1e-3
            elif "clip" in self.finetune_arch or "vit" in self.finetune_arch:
                self.lr = 3e-5      # big pretrained transformers need a gentle learning rate
            else:
                self.lr = 2e-4

    @property
    def run_dir(self) -> Path:
        return self.out_dir / self.model

    def to_dict(self):
        d = asdict(self)
        d["data_dir"], d["out_dir"] = str(self.data_dir), str(self.out_dir)
        return d
