import torch
import numpy as np

def mae(preds, targets):
    return torch.mean(torch.abs(preds - targets))

def save_checkpoint(model, optimizer, epoch, path):
    torch.save({
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optim_state': optimizer.state_dict()
    }, path)
