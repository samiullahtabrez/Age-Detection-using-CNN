import torch
import torch.nn as nn
import timm

class AgeRegressionModel(nn.Module):
    def __init__(self, backbone_name='efficientnet_b0', pretrained=True, dropout=0.3):
        super().__init__()
        # create backbone from timm (feature extractor)
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool='avg')
        feat_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 1)  # predict age as continuous value (regression)
        )

    def forward(self, x):
        features = self.backbone(x)
        out = self.head(features).squeeze(1)
        return out
