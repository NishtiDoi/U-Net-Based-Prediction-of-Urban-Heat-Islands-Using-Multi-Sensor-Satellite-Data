import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class ResNetUNet(nn.Module):
    def __init__(self, num_bands=8):
        super(ResNetUNet, self).__init__()

        # Load ResNet-50
        resnet = models.resnet50(weights="IMAGENET1K_V1")
        self.encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.encoder[0] = nn.Conv2d(num_bands, 64, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(self.encoder[0].weight, mode='fan_out', nonlinearity='relu')

        # Decoder
        self.up1 = self._up_block(2048, 1024)
        self.up2 = self._up_block(1024, 512)
        self.up3 = self._up_block(512, 256)
        self.up4 = self._up_block(256, 64)
        self.up5 = self._up_block(64, 64)

        self.final_conv = nn.Conv2d(64, 1, kernel_size=1)

    def _up_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2)
        )

    def forward(self, x):
        input_size = x.shape[2:]

        enc1 = self.encoder[:3](x)
        enc2 = self.encoder[3:5](enc1)
        enc3 = self.encoder[5](enc2)
        enc4 = self.encoder[6](enc3)
        enc4 = F.dropout(enc4, p=0.2, training=self.training)
        enc5 = self.encoder[7](enc4)
        enc5 = F.dropout(enc5, p=0.2, training=self.training)

        dec1 = self.up1(enc5)
        dec1 += F.interpolate(enc4, size=dec1.shape[2:], mode="bilinear", align_corners=False)

        dec2 = self.up2(dec1)
        dec2 += F.interpolate(enc3, size=dec2.shape[2:], mode="bilinear", align_corners=False)

        dec3 = self.up3(dec2)
        dec3 += F.interpolate(enc2, size=dec3.shape[2:], mode="bilinear", align_corners=False)

        dec4 = self.up4(dec3)
        dec4 += F.interpolate(enc1, size=dec4.shape[2:], mode="bilinear", align_corners=False)

        dec5 = self.up5(dec4)
        out = self.final_conv(dec5)
        out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)

        return out
