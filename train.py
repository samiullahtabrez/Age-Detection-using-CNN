import argparse
import os
import time
import torch
from torch.utils.data import DataLoader, random_split
from dataset import UTKFaceDataset, default_transforms
from model import AgeRegressionModel
from utils import mae, save_checkpoint

def train_one_epoch(model, loader, opt, device):
    model.train()
    total_loss = 0.0
    for imgs, ages in loader:
        imgs = imgs.to(device)
        ages = ages.to(device)
        preds = model(imgs)
        loss = torch.nn.functional.mse_loss(preds, ages)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)

def validate(model, loader, device):
    model.eval()
    total_mae = 0.0
    with torch.no_grad():
        for imgs, ages in loader:
            imgs = imgs.to(device)
            ages = ages.to(device)
            preds = model(imgs)
            total_mae += torch.sum(torch.abs(preds - ages)).item()
    return total_mae / len(loader.dataset)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--backbone', type=str, default='efficientnet_b0')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Using device:', device)

    transform = default_transforms(image_size=224, train=True)
    dataset = UTKFaceDataset(args.data_dir, transform=transform)
    n = len(dataset)
    val_size = int(0.1 * n)
    train_size = n - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = AgeRegressionModel(backbone_name=args.backbone, pretrained=True).to(device)

    # optional compile (PyTorch >= 2.4)
    try:
        model = torch.compile(model)
        print('Model compiled with torch.compile()')
    except Exception as e:
        print('torch.compile not available or failed:', e)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_mae = float('inf')
    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_mae = validate(model, val_loader, device)
        print(f"Epoch {epoch}/{args.epochs} - train_loss: {train_loss:.4f} - val_mae: {val_mae:.4f} - time: {time.time()-t0:.1f}s")
        if val_mae < best_mae:
            best_mae = val_mae
            os.makedirs('checkpoints', exist_ok=True)
            save_checkpoint(model, optimizer, epoch, f'checkpoints/best_epoch_{epoch}.pth')
