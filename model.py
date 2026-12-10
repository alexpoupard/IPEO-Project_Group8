# Semantic segmentation model: U-Net
# UNet_1 is based on: Arora, Aman. 2020. “U-Net A PyTorch Implementation in 60 Lines of Code.” Aman Arora’s Blog. August 30, 2020. https://amaarora.github.io/posts/2020-09-13-unet.html.
# UNet_2 is the UNet2D from: Anastasiou, Nikolaos, Spyros Kondylatos, and Ioannis Papoutsis. 2026. “Wildfire Spread Forecasting with Deep Learning.” IEEE Access 14: 51361-51373. IEEE. https://github.com/Orion-AI-Lab/WildFireSpread/tree/main


# Both models: call as  UNet_x(n_channels)  ->  output (B, n_classes, H, W), raw logits (no sigmoid/softmax)

# n_classes=1 (binary segmentation: fire / no fire) 

# C (channels) set by Dataset --> C = 12 (lat/lon are dropped)
# x of shape (B, 12, 20, 20) and y of shape (B, 20, 20), with B = batch size (32 in the notebook)
# 20 can only be halved evenly twice (20 -> 10 -> 5), so the default depth is 2 (UNet_1: depth=2, UNet_2: two filter widths).
# For deeper vairants: the input is padded (reflect) to a multiple of the total pooling factor and the output is cropped back to H x W.
 

#---------------------------------------------------------------------------
# Imports
#---------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F


#---------------------------------------------------------------------------
# Allow for depth > 2
#---------------------------------------------------------------------------

def pad_to_multiple(x, m):
    """Pad H and W (bottom/right, reflect) up to a multiple of m."""
    ph, pw = (-x.shape[-2]) % m, (-x.shape[-1]) % m
    return F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x

#-------------------------------------------------------------------------------------------
# UNet_1 
# slightly adapted version of https://amaarora.github.io/posts/2020-09-13-unet.html
#-------------------------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))


class Encoder(nn.Module):
    def __init__(self, chs):                       # e.g. (C, 32, 64, 128)
        super().__init__()
        self.blocks = nn.ModuleList([Block(chs[i], chs[i + 1]) for i in range(len(chs) - 1)])
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feats = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            feats.append(x)
            if i < len(self.blocks) - 1:    # no pooling after the bottleneck          
                x = self.pool(x)
        return feats


class Decoder(nn.Module):
    def __init__(self, chs):                       # e.g. (128, 64, 32)
        super().__init__()
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i], chs[i + 1], 2, 2) for i in range(len(chs) - 1)])
        self.blocks = nn.ModuleList([Block(chs[i], chs[i + 1]) for i in range(len(chs) - 1)])

    def forward(self, x, skips):                   # skips ordered deepest-first
        for up, block, skip in zip(self.ups, self.blocks, skips):
            x = up(x)
            x = torch.cat([skip, x], dim=1)        # in_ch of block = 2 * out_ch of up
            x = block(x)
        return x


class UNet_1(nn.Module):
    def __init__(self, n_channels, n_classes=1, base=32, depth=2):
        super().__init__()
        self.depth = depth                                      # number of 2x downsamplings
        widths = [base * 2 ** i for i in range(depth + 1)]      # [32, 64, 128]
        self.encoder = Encoder([n_channels] + widths)
        self.decoder = Decoder(widths[::-1])
        self.head = nn.Conv2d(widths[0], n_classes, 1)

    def forward(self, x):                         
        H, W = x.shape[-2:]
        f = self.encoder(pad_to_multiple(x, 2 ** self.depth))
        out = self.head(self.decoder(f[-1], f[-2::-1]))
        return out[..., :H, :W]                                 # crop back to the input size

#----------------------------------------------------------------------------------------------------------------
# UNet_2 
# slightly adapted version of UNet2D from https://github.com/Orion-AI-Lab/WildFireSpread/blob/main/unet/model.py
#----------------------------------------------------------------------------------------------------------------

class UNet_2(nn.Module):

    def __init__(
        self,
        n_channels,
        n_classes=1,
        num_filters=(32, 64),               # one pooling per filter width: 2 widths -> 20 -> 10 -> 5
        kernel_size=3,
        pool_size=2,
        use_batchnorm=True,
        final_activation=None,
        dropout_rate=0.3,
        num_layers=2
    ):
        super().__init__()

        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.use_batchnorm = use_batchnorm
        self.final_activation = final_activation
        self.multiple = pool_size ** len(num_filters)       # total pooling factor

        # Encoder
        self.encoders = nn.ModuleList([
            self.conv_block(
                n_channels,
                num_filters[0],
                dropout_rate=dropout_rate,
                num_layers=num_layers
            )
        ])

        self.pools = nn.ModuleList([
            nn.MaxPool2d(kernel_size=pool_size)
        ])

        for i in range(1, len(num_filters)):
            self.encoders.append(
                self.conv_block(
                    num_filters[i - 1],
                    num_filters[i],
                    dropout_rate=dropout_rate,
                    num_layers=num_layers
                )
            )

            self.pools.append(
                nn.MaxPool2d(kernel_size=pool_size)
            )

        # Bottleneck
        self.bottleneck = self.conv_block(
            num_filters[-1],
            num_filters[-1] * 2,
            dropout_rate=dropout_rate,
            num_layers=num_layers
        )

        # Decoder
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for i in reversed(range(1, len(num_filters))):

            self.upconvs.append(
                nn.ConvTranspose2d(
                    num_filters[i] * 2,
                    num_filters[i],
                    kernel_size=pool_size,
                    stride=pool_size
                )
            )

            self.decoders.append(
                self.conv_block(
                    num_filters[i] * 2,
                    num_filters[i],
                    dropout_rate=dropout_rate,
                    num_layers=num_layers
                )
            )

        self.upconvs.append(
            nn.ConvTranspose2d(
                num_filters[0] * 2,
                num_filters[0],
                kernel_size=pool_size,
                stride=pool_size
            )
        )

        self.decoders.append(
            self.conv_block(
                num_filters[0] * 2,
                num_filters[0],
                dropout_rate=dropout_rate,
                num_layers=num_layers
            )
        )

        # Final convolution
        self.conv_final = nn.Conv2d(
            num_filters[0],
            n_classes,
            kernel_size=1
        )

    def conv_block(
        self,
        in_channels,
        out_channels,
        dropout_rate=0.3,
        num_layers=2
    ):

        layers = []

        layers.append(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=self.kernel_size,
                padding=1
            )
        )

        if self.use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))

        layers.append(nn.GELU())

        for _ in range(num_layers - 1):

            layers.append(
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=self.kernel_size,
                    padding=1
                )
            )

            if self.use_batchnorm:
                layers.append(nn.BatchNorm2d(out_channels))

            layers.append(nn.GELU())

        layers.append(
            nn.Dropout2d(p=dropout_rate)
        )

        return nn.Sequential(*layers)

    def forward(self, x):

        H, W = x.shape[-2:]
        x = pad_to_multiple(x, self.multiple)

        enc_outputs = []

        for enc, pool in zip(self.encoders, self.pools):

            x = enc(x)
            enc_outputs.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for upconv, decoder, enc_output in zip(
            self.upconvs,
            self.decoders,
            reversed(enc_outputs)
        ):

            x = upconv(x)

            x = torch.cat(
                [x, enc_output],
                dim=1
            )

            x = decoder(x)

        x = self.conv_final(x)

        if self.final_activation is not None:
            x = self.final_activation(x)

        return x[..., :H, :W]