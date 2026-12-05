# Semantic segmentation model: Unet
# UNet_1 is based on: Arora, Aman. 2020. “U-Net A PyTorch Implementation in 60 Lines of Code.” Aman Arora’s Blog. August 30, 2020. https://amaarora.github.io/posts/2020-09-13-unet.html.
# UNet_2 is the UNet2D from: https://github.com/Orion-AI-Lab/WildFireSpread/blob/main/unet/model.py 


# Its output must have exactly the same height and width as its input, with one channel per class

# variables required to define: n_channels

# call UNet as: UNet(n_channels)

#---------------------------------------------------------------------------
# UNet_1
#---------------------------------------------------------------------------

import torch
import torch.nn as nn
import numpy as np
import torch.nn.funcitonal as F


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
    def __init__(self, chs):                       # e.g. (C, 32, 64, 128, 256, 512)
        super().__init__()
        self.blocks = nn.ModuleList([Block(chs[i], chs[i + 1]) for i in range(len(chs) - 1)])
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feats = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            feats.append(x)
            if i < len(self.blocks) - 1:          
                x = self.pool(x)
        return feats


class Decoder(nn.Module):
    def __init__(self, chs):                       # e.g. (512, 256, 128, 64, 32)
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
    def __init__(self, n_channels, n_classes=2, base=32, depth=4):
        super().__init__()
        widths = [base * 2 ** i for i in range(depth + 1)]      # [32, 64, 128, 256, 512]
        self.encoder = Encoder([n_channels] + widths)
        self.decoder = Decoder(widths[::-1])
        self.head = nn.Conv2d(widths[0], n_classes, 1)

    def forward(self, x):                           # input H, W divisible by 2**depth
        f = self.encoder(x)
        return self.head(self.decoder(f[-1], f[-2::-1]))

#---------------------------------------------------------------------------
# UNet_2
#---------------------------------------------------------------------------


class UNet_2(nn.Module):
    def __init__(self, in_channels, out_channels, num_filters, kernel_size, pool_size, 
                 use_batchnorm=True, final_activation=None, dropout_rate=0.3, num_layers=1, n_classes=2):
        super(UNet2D, self).__init__()

        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.use_batchnorm = use_batchnorm
        self.final_activation = final_activation
        self.dropout_rate = dropout_rate
        self.num_layers = num_layers

        # Encoder
        self.encoders = nn.ModuleList([self.conv_block(in_channels, num_filters[0], dropout_rate=self.dropout_rate, num_layers=self.num_layers)])
        self.pools = nn.ModuleList([nn.MaxPool2d(kernel_size=self.pool_size)])
        for i in range(1, len(num_filters)):
            self.encoders.append(self.conv_block(num_filters[i-1], num_filters[i], dropout_rate=self.dropout_rate, num_layers=self.num_layers))
            self.pools.append(nn.MaxPool2d(kernel_size=self.pool_size))

        # Bottleneck
        self.bottleneck = self.conv_block(num_filters[-1], num_filters[-1] * 2, dropout_rate=self.dropout_rate)

        # Decoder
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for i in reversed(range(1, len(num_filters))):
            self.upconvs.append(nn.ConvTranspose2d(num_filters[i]*2, num_filters[i], kernel_size=self.pool_size, stride=self.pool_size))
            self.decoders.append(self.conv_block(num_filters[i]*2, num_filters[i], dropout_rate=self.dropout_rate, num_layers=self.num_layers))

        self.upconvs.append(nn.ConvTranspose2d(num_filters[0]*2, num_filters[0], kernel_size=self.pool_size, stride=self.pool_size))
        self.decoders.append(self.conv_block(num_filters[0]*2, num_filters[0], dropout_rate=self.dropout_rate, num_layers=self.num_layers))

        # Final convolution
        self.conv_final = nn.Conv2d(num_filters[0], out_channels, kernel_size=1)

    def conv_block(self, in_channels, out_channels, dropout_rate=0.3, num_layers=2):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=self.kernel_size, padding=1))
        if self.use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.GELU())
        for _ in range(num_layers - 1):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=self.kernel_size, padding=1))
            if self.use_batchnorm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.GELU())

        layers.append(nn.Dropout2d(p=dropout_rate))
        return nn.Sequential(*layers)

    def forward(self, x):
        # Encoder path
        enc_outputs = []
        for enc, pool in zip(self.encoders, self.pools):
            x = enc(x)
            enc_outputs.append(x)
            x = pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder path without attention in skip connections
        for upconv, decoder, enc_output in zip(self.upconvs, self.decoders, reversed(enc_outputs)):
            x = upconv(x)
            x = torch.cat([x, enc_output], dim=1)  # Skip connection without attention
            x = decoder(x)

        # Final convolution
        x = self.conv_final(x)

        # Apply final activation (if any)
        if self.final_activation:
            x = self.final_activation(x)

        return x        


