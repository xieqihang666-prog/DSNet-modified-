"""
Segmenter model for semantic segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import padding, unpadding
from .vit import VisionTransformer
from .decoder import DecoderLinear, MaskTransformer


class Segmenter(nn.Module):
    """
    Segmenter model with Vision Transformer encoder and various decoder options

    Args:
        image_size: Input image size (H, W)
        patch_size: Patch size for ViT
        n_cls: Number of output classes
        d_model: Dimension of transformer
        n_layers: Number of transformer layers
        n_heads: Number of attention heads
        d_ff: Dimension of feedforward network
        dropout: Dropout rate
        decoder_type: Type of decoder ('linear' or 'mask')
    """
    def __init__(
        self,
        image_size=(224, 224),
        patch_size=16,
        n_cls=1,
        d_model=384,
        n_layers=12,
        n_heads=6,
        d_ff=1536,
        dropout=0.1,
        drop_path_rate=0.1,
        decoder_type='mask',
        decoder_layers=2,
        channels=3,
    ):
        super().__init__()
        self.n_cls = n_cls
        self.patch_size = patch_size

        # Vision Transformer Encoder
        self.encoder = VisionTransformer(
            image_size=image_size,
            patch_size=patch_size,
            n_layers=n_layers,
            d_model=d_model,
            d_ff=d_ff,
            n_heads=n_heads,
            n_cls=n_cls,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
            distilled=False,
            channels=channels,
        )

        # Decoder
        if decoder_type == 'linear':
            self.decoder = DecoderLinear(
                n_cls=n_cls,
                patch_size=patch_size,
                d_encoder=d_model,
            )
        elif decoder_type == 'mask':
            self.decoder = MaskTransformer(
                n_cls=n_cls,
                patch_size=patch_size,
                d_encoder=d_model,
                n_layers=decoder_layers,
                n_heads=n_heads,
                d_model=d_model,
                d_ff=d_ff,
                drop_path_rate=drop_path_rate,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown decoder type: {decoder_type}")

    def forward(self, im):
        H_ori, W_ori = im.size(2), im.size(3)
        im = padding(im, self.patch_size)
        H, W = im.size(2), im.size(3)

        x = self.encoder(im, return_features=True)

        # Remove CLS token for decoding
        num_extra_tokens = 1 + self.encoder.distilled
        x = x[:, num_extra_tokens:]

        masks = self.decoder(x, (H, W))

        masks = F.interpolate(masks, size=(H, W), mode="bilinear")
        masks = unpadding(masks, (H_ori, W_ori))

        return masks


def create_segmenter_tiny(num_classes=1, img_size=224):
    """Create a tiny Segmenter model"""
    return Segmenter(
        image_size=(img_size, img_size),
        patch_size=16,
        n_cls=num_classes,
        d_model=192,
        n_layers=6,
        n_heads=3,
        d_ff=768,
        dropout=0.0,
        drop_path_rate=0.1,
        decoder_type='mask',
        decoder_layers=2,
    )


def create_segmenter_small(num_classes=1, img_size=224):
    """Create a small Segmenter model"""
    return Segmenter(
        image_size=(img_size, img_size),
        patch_size=16,
        n_cls=num_classes,
        d_model=384,
        n_layers=12,
        n_heads=6,
        d_ff=1536,
        dropout=0.0,
        drop_path_rate=0.1,
        decoder_type='mask',
        decoder_layers=2,
    )


def create_segmenter_base(num_classes=1, img_size=224):
    """Create a base Segmenter model"""
    return Segmenter(
        image_size=(img_size, img_size),
        patch_size=16,
        n_cls=num_classes,
        d_model=768,
        n_layers=12,
        n_heads=12,
        d_ff=3072,
        dropout=0.0,
        drop_path_rate=0.1,
        decoder_type='mask',
        decoder_layers=2,
    )
