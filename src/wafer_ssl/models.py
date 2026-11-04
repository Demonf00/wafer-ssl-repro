"""Small-image ResNets and learning heads used throughout experiments.

The dual-head variant here is a research scaffold, *not* an exact reconstruction
of the 2024 Dual-Head CNN paper (original implementation unavailable).
"""
from torch import nn
from torchvision.models.resnet import ResNet, BasicBlock


def encoder(name='resnet18'):
    depth = {'resnet18': [2, 2, 2, 2], 'resnet10': [1, 1, 1, 1]}
    if name not in depth:
        raise ValueError(f'Unknown encoder: {name}')
    m = ResNet(BasicBlock, depth[name], num_classes=9)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Identity()
    return m


class Supervised(nn.Module):
    def __init__(self, backbone='resnet18', n_classes=9):
        super().__init__()
        self.backbone = encoder(backbone)
        self.classifier = nn.Linear(512, n_classes)

    def forward(self, x):
        return self.classifier(self.backbone(x))


class DualHead(nn.Module):
    """Prototypical shared CNN with standard + class-balanced heads."""
    def __init__(self, backbone='resnet10', n_classes=9):
        super().__init__()
        self.backbone = encoder(backbone)
        self.head_standard = nn.Linear(512, n_classes)
        self.head_balanced = nn.Linear(512, n_classes)

    def forward_heads(self, x):
        z=self.backbone(x)
        return self.head_standard(z), self.head_balanced(z)

    def forward(self, x):
        a,b = self.forward_heads(x)
        return (a+b)/2


class SimCLR(nn.Module):
    def __init__(self, backbone='resnet18', projection_dim=128):
        super().__init__()
        self.backbone=encoder(backbone)
        self.projector=nn.Sequential(
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Linear(256, projection_dim))

    def forward(self,x):
        return self.projector(self.backbone(x))
