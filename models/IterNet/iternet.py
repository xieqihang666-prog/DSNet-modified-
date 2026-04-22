"""
IterNet - Iterative U-Net for segmentation
PyTorch implementation converted from original Keras version
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double convolution block with dropout and activation"""
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout2d(dropout)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout2d(dropout)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        return x


class BaseUNet(nn.Module):
    """Base U-Net architecture"""
    def __init__(self, in_channels=3, minimum_kernel=32, dropout=0.0):
        super(BaseUNet, self).__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, minimum_kernel, dropout)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.enc2 = ConvBlock(minimum_kernel, minimum_kernel * 2, dropout)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.enc3 = ConvBlock(minimum_kernel * 2, minimum_kernel * 4, dropout)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.enc4 = ConvBlock(minimum_kernel * 4, minimum_kernel * 8, dropout)
        self.pool4 = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = ConvBlock(minimum_kernel * 8, minimum_kernel * 16, dropout)

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(minimum_kernel * 16, minimum_kernel * 8, 2, stride=2)
        self.dec4 = ConvBlock(minimum_kernel * 16, minimum_kernel * 8, dropout)

        self.upconv3 = nn.ConvTranspose2d(minimum_kernel * 8, minimum_kernel * 4, 2, stride=2)
        self.dec3 = ConvBlock(minimum_kernel * 8, minimum_kernel * 4, dropout)

        self.upconv2 = nn.ConvTranspose2d(minimum_kernel * 4, minimum_kernel * 2, 2, stride=2)
        self.dec2 = ConvBlock(minimum_kernel * 4, minimum_kernel * 2, dropout)

        self.upconv1 = nn.ConvTranspose2d(minimum_kernel * 2, minimum_kernel, 2, stride=2)
        self.dec1 = ConvBlock(minimum_kernel * 2, minimum_kernel, dropout)

    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        enc4 = self.enc4(self.pool3(enc3))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool4(enc4))

        # Decoder
        dec4 = self.dec4(torch.cat([self.upconv4(bottleneck), enc4], dim=1))
        dec3 = self.dec3(torch.cat([self.upconv3(dec4), enc3], dim=1))
        dec2 = self.dec2(torch.cat([self.upconv2(dec3), enc2], dim=1))
        dec1 = self.dec1(torch.cat([self.upconv1(dec2), enc1], dim=1))

        return dec1, enc1


class IterationModule(nn.Module):
    """Iterative refinement module (smaller U-Net)"""
    def __init__(self, in_channels, minimum_kernel=32, dropout=0.0):
        super(IterationModule, self).__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, minimum_kernel, dropout)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.enc2 = ConvBlock(minimum_kernel, minimum_kernel * 2, dropout)
        self.pool2 = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = ConvBlock(minimum_kernel * 2, minimum_kernel * 4, dropout)

        # Decoder
        self.upconv2 = nn.ConvTranspose2d(minimum_kernel * 4, minimum_kernel * 2, 2, stride=2)
        self.dec2 = ConvBlock(minimum_kernel * 4, minimum_kernel * 2, dropout)

        self.upconv1 = nn.ConvTranspose2d(minimum_kernel * 2, minimum_kernel, 2, stride=2)
        self.dec1 = ConvBlock(minimum_kernel * 2, minimum_kernel, dropout)

    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool2(enc2))

        # Decoder
        dec2 = self.dec2(torch.cat([self.upconv2(bottleneck), enc2], dim=1))
        dec1 = self.dec1(torch.cat([self.upconv1(dec2), enc1], dim=1))

        return dec1


class IterNet(nn.Module):
    """
    IterNet: Iterative U-Net for vessel segmentation

    Args:
        num_classes: number of output classes (default: 1 for binary segmentation)
        input_channels: number of input channels (default: 3 for RGB)
        minimum_kernel: base number of filters (default: 32)
        dropout: dropout rate (default: 0.1)
        iterations: number of iterative refinements (default: 3)
    """
    def __init__(self, num_classes=1, input_channels=3, minimum_kernel=32,
                 dropout=0.1, iterations=3):
        super(IterNet, self).__init__()

        self.num_classes = num_classes
        self.iterations = iterations
        self.minimum_kernel = minimum_kernel

        # Base U-Net
        self.base_unet = BaseUNet(input_channels, minimum_kernel, dropout)

        # Iterative refinement modules (shared weights across iterations)
        self.iter_module = IterationModule(minimum_kernel, minimum_kernel, dropout)

        # 1x1 conv to reduce concatenated features for each iteration
        # Iteration 1: enc1(32) + base(32) = 64
        # Iteration 2: enc1(32) + base(32) + iter1(32) = 96
        # Iteration 3: enc1(32) + base(32) + iter1(32) + iter2(32) = 128
        self.reduce_convs = nn.ModuleList([
            nn.Conv2d(minimum_kernel * (i + 2), minimum_kernel, kernel_size=1)
            for i in range(iterations)
        ])

        # Output layers for each iteration
        self.iter_outputs = nn.ModuleList([
            nn.Conv2d(minimum_kernel, num_classes, kernel_size=1)
            for _ in range(iterations)
        ])

        # Final output layer
        self.final_output = nn.Conv2d(minimum_kernel, num_classes, kernel_size=1)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass with iterative refinement

        Returns:
            outputs: list of [iter_out1, iter_out2, ..., final_out]
        """
        # Base U-Net
        base_features, enc1_features = self.base_unet(x)

        outputs = []
        accumulated_features = [enc1_features]
        current_features = base_features

        # Iterative refinement
        for i in range(self.iterations):
            # Output from current iteration (logits)
            iter_out = self.iter_outputs[i](current_features)
            # iter_out = torch.sigmoid(iter_out)  # Removed to avoid double sigmoid
            outputs.append(iter_out)

            # Concatenate all accumulated features
            concat_features = torch.cat(accumulated_features + [current_features], dim=1)

            # Reduce to base channel size (use iteration-specific reduce_conv)
            reduced_features = self.reduce_convs[i](concat_features)

            # Iterative refinement
            refined_features = self.iter_module(reduced_features)

            # Update for next iteration
            accumulated_features.append(current_features)
            current_features = refined_features

        # Final output (logits)
        final_out = self.final_output(current_features)
        # final_out = torch.sigmoid(final_out)  # Removed to avoid double sigmoid
        outputs.append(final_out)

        return outputs


def get_iternet(num_classes=1, input_channels=3, minimum_kernel=32,
                dropout=0.1, iterations=3):
    """Factory function to create IterNet model"""
    return IterNet(
        num_classes=num_classes,
        input_channels=input_channels,
        minimum_kernel=minimum_kernel,
        dropout=dropout,
        iterations=iterations
    )


if __name__ == '__main__':
    # Test model
    model = IterNet(num_classes=1, input_channels=3, iterations=3)
    x = torch.randn(2, 3, 224, 224)
    outputs = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Number of outputs: {len(outputs)}")
    for i, out in enumerate(outputs):
        print(f"Output {i+1} shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
