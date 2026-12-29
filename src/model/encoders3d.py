from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def dual_window(hu: torch.Tensor) -> torch.Tensor:
    return torch.stack((((hu + 350) / 700).clamp(-1, 1),
                        ((hu - 20) / 220).clamp(-1, 1)), dim=1)


def block(source: int, width: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(source, width, 3, stride, 1, bias=False),
                         nn.BatchNorm3d(width), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, source: int, width: int | None = None, stride: int = 1):
        super().__init__()
        width = source if width is None else width
        self.branch = nn.Sequential(block(source, width, stride),
                                    nn.Conv3d(width, width, 3, padding=1, bias=False),
                                    nn.BatchNorm3d(width))
        self.skip = (nn.Identity() if source == width and stride == 1 else
                     nn.Sequential(nn.Conv3d(source, width, 1, stride, bias=False), nn.BatchNorm3d(width)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.skip(x) + self.branch(x))


class LIDCEncoder(nn.Module):
    width = 160

    def __init__(self, initial: Path):
        super().__init__()
        self.local = nn.Sequential(block(2, 16, 2), block(16, 32, 2), Residual(32))
        self.context = nn.Sequential(block(32, 64, 2), Residual(64))
        self.head = nn.Sequential(nn.Dropout(.25), nn.Linear(self.width, 10))
        self.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
        del self.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local(x)
        deep = self.context(local)
        mid = local.shape[-1] // 2
        core = local[:, :, mid-1:mid+1, mid-1:mid+1, mid-1:mid+1]
        dims = (2, 3, 4)
        return torch.cat((core.mean(dims), deep.mean(dims), deep.amax(dims)), dim=1)


class Up3D(nn.Module):
    def __init__(self, source: int, width: int):
        super().__init__()
        self.project = nn.Conv3d(source, width, 1, bias=False)
        self.fuse = block(2*width, width)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(self.project(x), size=skip.shape[2:], mode="nearest")
        return self.fuse(torch.cat((up, skip), dim=1))


class UNet3DEncoder(nn.Module):
    width = 184

    def __init__(self, initial: Path):
        super().__init__()
        encoder = LIDCEncoder(initial)
        self.full = block(2, 8)
        self.down1 = encoder.local[0]
        self.down2 = encoder.local[1:]
        self.bottom = encoder.context
        self.up2 = Up3D(64, 32)
        self.up1 = Up3D(32, 16)
        self.up0 = Up3D(16, 8)
        self.attention = nn.Conv3d(8, 1, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow = self.down1(x)
        middle = self.down2(shallow)
        deep = self.bottom(middle)
        u2 = self.up2(deep, middle)
        u1 = self.up1(u2, shallow)
        decoded = self.up0(u1, self.full(x))
        weights = self.attention(decoded).flatten(2).softmax(dim=-1)
        focused = (decoded.flatten(2) * weights).sum(dim=-1)
        dims = (2, 3, 4)
        return torch.cat((deep.mean(dims), deep.amax(dims), u2.mean(dims), u1.mean(dims), focused), dim=1)


class ResNet3DEncoder(nn.Module):
    def __init__(self, channels: tuple[int, ...], depths: tuple[int, ...]):
        super().__init__()
        self.width = channels[-1]
        source = channels[0]
        layers = [block(2, source, 2)]
        for i, (width, depth) in enumerate(zip(channels, depths, strict=True)):
            layers.append(nn.Sequential(Residual(source, width, 2 if i else 1),
                                        *(Residual(width) for _ in range(depth - 1))))
            source = width
        self.features = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).mean((2, 3, 4))


class ConvNeXt3DBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.spatial = nn.Conv3d(width, width, 7, padding=3, groups=width)
        self.channels = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                      nn.GELU(), nn.Linear(4 * width, width))
        self.scale = nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.channels(self.spatial(x).movedim(1, -1)) * self.scale
        return x + y.movedim(-1, 1)


class ConvNeXtTiny3DEncoder(nn.Module):
    width = 128

    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv3d(2, 16, 4, stride=4)]
        for i, (width, depth) in enumerate(zip((16, 32, 64, self.width), (3, 3, 9, 3), strict=True)):
            if i:
                layers.append(nn.Conv3d(width // 2, width, 2, stride=2))
            layers.extend(ConvNeXt3DBlock(width) for _ in range(depth))
        self.features = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).mean((2, 3, 4))


def separable_block(source: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(source, source, 3, 2, 1, groups=source, bias=False),
                         nn.BatchNorm3d(source), nn.SiLU(),
                         nn.Conv3d(source, width, 1, bias=False), nn.BatchNorm3d(width), nn.SiLU())


class TinyMobile3DEncoder(nn.Module):
    width = 48

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(2, 8, 2), separable_block(8, 16), separable_block(16, 24))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.features(x)
        return torch.cat((y.mean((2, 3, 4)), y.amax((2, 3, 4))), dim=1)


class TinyUNet3DEncoder(nn.Module):
    width = 40

    def __init__(self):
        super().__init__()
        self.shallow = block(2, 4, 2)
        self.middle = block(4, 8, 2)
        self.deep = block(8, 16, 2)
        self.up1 = Up3D(16, 8)
        self.up0 = Up3D(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow = self.shallow(x)
        middle = self.middle(shallow)
        deep = self.deep(middle)
        decoded = self.up0(self.up1(deep, middle), shallow)
        dims = (2, 3, 4)
        return torch.cat((deep.mean(dims), deep.amax(dims), decoded.mean(dims), decoded.amax(dims)), dim=1)


DiameterEncoder = (LIDCEncoder | UNet3DEncoder | ResNet3DEncoder | ConvNeXtTiny3DEncoder
                   | TinyMobile3DEncoder | TinyUNet3DEncoder)
DIAMETER_ENCODERS: dict[str, Callable[[Path], DiameterEncoder]] = {
    "resnet18": lambda _: ResNet3DEncoder((16, 32, 64, 128), (2, 2, 2, 2)),
    "unet3d": UNet3DEncoder,
    "convnext-tiny": lambda _: ConvNeXtTiny3DEncoder(),
    "lidc3d": LIDCEncoder,
    "tiny-resnet3d": lambda _: ResNet3DEncoder((8, 12, 16), (1, 1, 1)),
    "tiny-mobile3d": lambda _: TinyMobile3DEncoder(),
    "tiny-unet3d": lambda _: TinyUNet3DEncoder(),
}


class NeuralDiameterRuler(nn.Module):
    """Predict an estimated diameter in millimetres from a native 3D CT crop."""

    def __init__(self, encoder: DiameterEncoder):
        super().__init__()
        self.encoder = encoder
        self.regressor = nn.Sequential(nn.LayerNorm(encoder.width), nn.Linear(encoder.width, 1))

    def forward(self, hu: torch.Tensor) -> torch.Tensor:
        if hu.ndim != 4 or hu.shape[1:] != (48, 48, 48):
            raise ValueError("Neural diameter ruler expects a batch of 48^3 CT crops at 0.75 mm spacing")
        return 10 * F.softplus(self.regressor(self.encoder(dual_window(hu))).squeeze(1))


class NeuralDiameterFusionClassifier(nn.Module):
    image_width = 128
    image_encoder = "lidc3d"

    def __init__(self, initial: Path, clinical_width: int, dropout: float, crop_size: int,
                 diameter_model: str):
        super().__init__()

        self.ruler = NeuralDiameterRuler(DIAMETER_ENCODERS[diameter_model](initial))
        self.encoder = LIDCEncoder(initial)
        self.crop_size = crop_size
        self.detail = nn.Sequential(nn.LayerNorm(self.encoder.width),
                                    nn.Linear(self.encoder.width, self.image_width - 1))
        self.head = nn.Sequential(nn.Linear(self.image_width + clinical_width, 64),
                                  nn.SiLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def image_embedding(self, hu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diameter = self.ruler(hu)
        start = (hu.shape[-1] - self.crop_size) // 2
        detail_hu = hu[:, start:start+self.crop_size, start:start+self.crop_size, start:start+self.crop_size]
        detail = self.detail(self.encoder(dual_window(detail_hu)))

        image = torch.cat((diameter.detach()[:, None] / 10, detail), dim=1)
        return image, diameter

    def forward(self, hu: torch.Tensor, clinical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        image, diameter = self.image_embedding(hu)
        return self.head(torch.cat((image, clinical), dim=1)).squeeze(1), diameter
