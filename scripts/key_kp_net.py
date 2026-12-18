"""Ring landmark network (Astra r1-r2): ResNet-18 (ImageNet) + three deconvolutions (SimpleBaseline) to 4 heatmaps
at 1/4 of the 384 px crop, decoded by a spatial soft-argmax (sub-pixel), plus a visibility logit per landmark.
Landmarks: key_skill.KP (top, bottom and the unordered lateral pair)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

STRIDE = 4
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class KeypointNet(nn.Module):
    def __init__(self, k=4, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        layers, c = [], 512
        for _ in range(3):
            layers += [nn.ConvTranspose2d(c, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)]
            c = 256
        self.up = nn.Sequential(*layers)
        self.head = nn.Conv2d(256, k, 1)
        self.vis = nn.Linear(512, k)

    def forward(self, x):
        """x: B x 3 x H x W uint8 or float in 0-1. Returns heatmap logits (B x K x H/4 x W/4), landmark px in
        the input (B x K x 2) and visibility logits (B x K)."""
        if x.dtype == torch.uint8:
            x = x.float() / 255
        f = self.stem((x - MEAN.to(x.device)) / STD.to(x.device))
        h = self.head(self.up(f))
        return h, soft_argmax(h), self.vis(f.mean((2, 3)))


def soft_argmax(h):
    B, K, H, W = h.shape
    p = F.softmax(h.float().flatten(2), -1).view(B, K, H, W)
    ys = torch.arange(H, device=h.device, dtype=torch.float32)
    xs = torch.arange(W, device=h.device, dtype=torch.float32)
    x = (p.sum(2) * xs).sum(-1)
    y = (p.sum(3) * ys).sum(-1)
    return torch.stack([x, y], -1) * STRIDE + (STRIDE - 1) / 2


def load(path, device="cpu"):
    net = KeypointNet(pretrained=False)
    net.load_state_dict(torch.load(path, map_location=device))
    return net.to(device).eval()
