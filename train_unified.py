import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

import utils.misc as utils
from models import build_model
from utils.dataset import Dataset_Creator


def get_args_parser():
    parser = argparse.ArgumentParser("Unified Frequency-Aware Alignment Training", add_help=False)

    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="cuda", help="device to use for training")

    # dataset
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="C:/Users/mjnsa/Downloads/SDP/FatFormer-main/dataset",
        help="Path containing 0_real, 1_gan, and 2_diff folders",
    )
    parser.add_argument("--img_resolution", type=int, default=256)
    parser.add_argument("--crop_resolution", type=int, default=224)
    parser.add_argument("--batchsize", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", action="store_true", default=True)

    # optimization
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--print_freq", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default="")

    # model
    parser.add_argument("--backbone", type=str, default="CLIP:ViT-L/14")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--num_vit_adapter", type=int, default=8)

    # text encoder
    parser.add_argument("--num_context_embedding", type=int, default=8)
    parser.add_argument("--init_context_embedding", type=str, default="")

    # frequency
    parser.add_argument("--hidden_dim", type=int, default=768)
    parser.add_argument("--clip_vision_width", type=int, default=1024)
    parser.add_argument("--frequency_encoder_layer", type=int, default=2)
    parser.add_argument("--decoder_layer", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=12)

    return parser


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def compute_generator_invariance(features, labels):
    gan_mask = labels == 1
    diff_mask = labels == 2

    if not gan_mask.any() or not diff_mask.any():
        return torch.zeros((), device=features.device, dtype=features.dtype)

    mean_feat_gan = features[gan_mask].mean(dim=0)
    mean_feat_diff = features[diff_mask].mean(dim=0)
    return torch.mean((mean_feat_gan - mean_feat_diff) ** 2)


def train_one_epoch(model, data_loader, optimizer, scaler, ce_loss_fn, device, epoch, args):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = f"Epoch: [{epoch + 1}/{args.epochs}]"

    for images, labels in metric_logger.log_every(data_loader, args.print_freq, header):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Binary CE target: 0 for real, 1 for synthetic (GAN or diffusion)
        binary_labels = (labels != 0).long()

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=(device.type == "cuda")):
            logits, features = model(images, labels=labels, return_features=True)
            ce_loss = ce_loss_fn(logits, binary_labels)
            invariance_loss = compute_generator_invariance(features, labels)
            total_loss = ce_loss + 0.1 * invariance_loss

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        metric_logger.update(
            total_loss=total_loss.item(),
            ce_loss=ce_loss.item(),
            inv_loss=invariance_loss.item(),
            lr=optimizer.param_groups[0]["lr"],
        )

    return {
        "total_loss": metric_logger.total_loss.global_avg,
        "ce_loss": metric_logger.ce_loss.global_avg,
        "inv_loss": metric_logger.inv_loss.global_avg,
        "lr": metric_logger.lr.global_avg,
    }


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    setup_seed(args.seed)

    dataset_creator = Dataset_Creator(
        dataset_path=args.dataset_path,
        batch_size=args.batchsize,
        num_workers=args.num_workers,
        img_resolution=args.img_resolution,
        crop_resolution=args.crop_resolution,
    )
    train_dataset, batch_sampler = dataset_creator.build_unified_train_dataset()

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=4,
        pin_memory=True,
    )

    model = build_model(args).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    ce_loss_fn = nn.CrossEntropyLoss()
    scaler = GradScaler(enabled=(device.type == "cuda"))

    print(f"Training dataset root: {os.path.abspath(args.dataset_path)}")
    print(f"Number of training samples: {len(train_dataset)}")

    for epoch in range(args.epochs):
        train_stats = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            ce_loss_fn=ce_loss_fn,
            device=device,
            epoch=epoch,
            args=args,
        )
        scheduler.step()

        print(
            "Epoch {}/{} | total_loss: {:.4f} | ce_loss: {:.4f} | inv_loss: {:.4f} | lr: {:.6f}".format(
                epoch + 1,
                args.epochs,
                train_stats["total_loss"],
                train_stats["ce_loss"],
                train_stats["inv_loss"],
                train_stats["lr"],
            )
        )

        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            ckpt = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "args": vars(args),
            }
            ckpt_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch + 1}.pth")
            torch.save(ckpt, ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("UFAA Unified Training", parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
