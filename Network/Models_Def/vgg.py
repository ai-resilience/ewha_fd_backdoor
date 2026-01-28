import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_ch, out_ch, bias=False):
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=bias)


class VGGBlock(nn.Module):
    """
    VGG conv block: (Conv-BN-ReLU) × n
    """
    def __init__(self, in_ch, out_ch, num_convs=2, use_bn=True):
        super().__init__()
        layers = []
        for i in range(num_convs):
            conv_in = in_ch if i == 0 else out_ch
            layers.append(conv3x3(conv_in, out_ch, bias=False))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class VGG16(nn.Module):
    """
    VGG16 for 32x32 inputs (CIFAR-10/100, SVHN 등)
    - 구조: [64,64]-M-[128,128]-M-[256,256,256]-M-[512,512,512]-M-[512,512,512]-M
    - 5번의 2x2 MaxPool로 32→16→8→4→2→1, 마지막에 AdaptiveAvgPool(1x1)로 일반화
    """
    cfg = [
        (64,  2), 'M',
        (128, 2), 'M',
        (256, 3), 'M',
        (512, 3), 'M',
        (512, 3), 'M',
    ]

    def __init__(self, num_classes=10, use_bn=True, dropout=0.0):
        super().__init__()
        in_planes = 3
        layers = []
        for item in self.cfg:
            if item == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                out_planes, num_convs = item
                layers.append(VGGBlock(in_planes, out_planes, num_convs=num_convs, use_bn=use_bn))
                in_planes = out_planes

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # backbone: 특징 추출부
        self.backbone = nn.Sequential(
            self.features,
            self.avgpool
        )

        # 분류 헤드
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.linear = nn.Linear(512, num_classes, bias=True)

        # (옵션) projector 예시 - 필요하면 주석 해제
        # sizes = [512, 1024, 1024]
        # proj_layers = []
        # for i in range(len(sizes) - 2):
            # proj_layers += [
            #     nn.Linear(sizes[i], sizes[i + 1], bias=False),
            #     nn.BatchNorm1d(sizes[i + 1]),
            #     nn.ReLU(inplace=True),
            # ]
        # proj_layers += [
        #     nn.Linear(sizes[-2], sizes[-1], bias=False),
        #     nn.BatchNorm1d(sizes[-1], affine=False)
        # ]
        # self.projector = nn.Sequential(*proj_layers)

    def forward(self, x):
        # backbone
        feat = self.backbone(x)             # (N, 512, 1, 1)
        feat = torch.flatten(feat, 1)       # (N, 512)
        feat = self.dropout(feat)

        # heads
        logits = self.linear(feat)
        # emb = self.projector(feat) if hasattr(self, "projector") else None

        return logits  # , emb


if __name__ == "__main__":
    net = VGG16(num_classes=10, use_bn=True, dropout=0.0)
    x = torch.randn(2, 3, 32, 32)
    y = net(x)
    print(y.shape)  # torch.Size([2, 10])