"""
train_brats_ssa.py - Juhi's training script, cleaned up so it runs as pasted.

Only needed if you want to retrain. For the app you just need the finished checkpoint.

Changes from the pasted version (the training logic itself is untouched):
  * fixed `_name_` / `"_main_"` -> `__name__` / `"__main__"`
  * fixed the broken indentation before `train_ds = ...`
  * `--out` option for where the checkpoint is written (default: data/best_brats_ssa.pt)

Example:
    python train_brats_ssa.py --root data/BraTS-Africa --epochs 30
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ConcatItemsd,
    NormalizeIntensityd,
    CropForegroundd,
    ResizeD,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    EnsureTyped,
    AsDiscrete,
)

# Resize the volumes to reduce GPU memory requirements.
# The original MRI and segmentation labels are resized together.
SIZE = (96, 96, 64)

MODALITIES = ["t1n", "t1c", "t2w", "t2f"]


def find_cases(root):
    """Find patients that have all four MRI sequences and a segmentation."""
    root = Path(root)
    cases = []

    for seg_file in root.rglob("*-seg.nii.gz"):
        case_id = seg_file.name.replace("-seg.nii.gz", "")
        folder = seg_file.parent

        paths = {
            "seg": str(seg_file),
            "t1n": str(folder / f"{case_id}-t1n.nii.gz"),
            "t1c": str(folder / f"{case_id}-t1c.nii.gz"),
            "t2w": str(folder / f"{case_id}-t2w.nii.gz"),
            "t2f": str(folder / f"{case_id}-t2f.nii.gz"),
        }

        if all(Path(p).is_file() for p in paths.values()):
            cases.append({"id": case_id, **paths})

    return cases


def get_transforms(training):
    keys = MODALITIES + ["seg"]

    transforms = [
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys, channel_dim="no_channel"),
        ConcatItemsd(keys=MODALITIES, name="image", dim=0),
        CropForegroundd(
            keys=["image", "seg"],
            source_key="image",
            allow_smaller=True,
        ),
        NormalizeIntensityd(
            keys="image",
            nonzero=True,
            channel_wise=True,
        ),
        ResizeD(
            keys=["image", "seg"],
            spatial_size=SIZE,
            mode=("trilinear", "nearest"),
        ),
    ]

    if training:
        transforms += [
            RandFlipd(keys=["image", "seg"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "seg"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "seg"], prob=0.5, spatial_axis=2),
            RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        ]

    transforms += [
        EnsureTyped(keys="image", dtype=torch.float32),
        EnsureTyped(keys="seg", dtype=torch.long),
    ]

    return Compose(transforms)


def make_dataset(cases, training):
    return CacheDataset(
        data=cases,
        transform=get_transforms(training),
        cache_rate=0.05,
        num_workers=0,
    )


def main(args):
    cases = find_cases(args.root)

    print(f"Usable patients: {len(cases)}")

    if len(cases) < 10:
        raise RuntimeError(
            "Too few usable patients. Check the dataset folder and filenames."
        )

    train_cases, val_cases = train_test_split(
        cases,
        test_size=0.2,
        random_state=42,
    )

    print(f"Training patients: {len(train_cases)}")
    print(f"Validation patients: {len(val_cases)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = make_dataset(train_cases, training=True)
    val_ds = make_dataset(val_cases, training=False)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = SegResNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        init_filters=8,
        dropout_prob=0.2,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)

    loss_function = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)

    dice_metric = DiceMetric(include_background=False, reduction="mean_batch")

    post_prediction = AsDiscrete(argmax=True, to_onehot=4)
    post_label = AsDiscrete(to_onehot=4)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    best_dice = -1.0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["seg"].to(device)

            optimizer.zero_grad(set_to_none=True)

            predictions = model(images)
            loss = loss_function(predictions, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()
        dice_metric.reset()

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["seg"].to(device)

                predictions = model(images)

                dice_metric(
                    y_pred=[post_prediction(p) for p in decollate_batch(predictions)],
                    y=[post_label(y) for y in decollate_batch(labels)],
                )

        dice_values = dice_metric.aggregate().cpu().numpy()
        dice_metric.reset()

        mean_dice = float(np.nanmean(dice_values))

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"Core Dice: {dice_values[0]:.4f} | "
            f"Edema Dice: {dice_values[1]:.4f} | "
            f"Enhancing Dice: {dice_values[2]:.4f} | "
            f"Mean Dice: {mean_dice:.4f}"
        )

        if np.isfinite(mean_dice) and mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(model.state_dict(), out_path)
            print(f"Saved {out_path}")

    print(f"Training complete. Best mean Dice: {best_dice:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="BraTS-Africa folder")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--out", default="data/best_brats_ssa.pt", help="where to save the best checkpoint")
    args = parser.parse_args()
    main(args)
