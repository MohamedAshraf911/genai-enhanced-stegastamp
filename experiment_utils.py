"""Model-independent strength, image-quality, and message-recovery helpers."""

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_cover(path):
    # Match Student A's encoder preprocessing, including Pillow's default fit filter.
    with Image.open(path) as image:
        return np.asarray(ImageOps.fit(image.convert('RGB'), (400, 400)),
                          dtype=np.float32) / 255.0


def quantize(image):
    """Match encode_image.py's clipping and uint8 truncation."""
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def apply_strength(cover, residual, strength):
    if not math.isfinite(strength) or strength < 0:
        raise ValueError('Strength must be finite and nonnegative.')
    if cover.shape != residual.shape or not np.isfinite(residual).all():
        raise ValueError('Residual must be finite and match the cover shape.')
    return np.clip(cover + strength * residual, 0, 1)


def quality_metrics(reference, candidate):
    """RGB uint8 PSNR and local-window SSIM; identical images have infinite PSNR."""
    from skimage.metrics import structural_similarity

    if reference.shape != candidate.shape:
        raise ValueError('Quality metrics require images with identical dimensions.')
    if reference.dtype != np.uint8 or candidate.dtype != np.uint8:
        raise ValueError('Quality metrics expect uint8 images.')
    mse = np.mean((reference.astype(np.float64) - candidate.astype(np.float64)) ** 2)
    return {
        'psnr_db': math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse),
        'ssim': float(structural_similarity(reference, candidate, data_range=255,
                                           channel_axis=-1)),
    }


def message_packet(message):
    from ecc import create_bch

    payload = message.encode('utf-8')
    if len(payload) > 7:
        raise ValueError('Message must fit in seven UTF-8 bytes (not characters).')
    payload = payload.ljust(7, b' ')
    bch = create_bch()
    packet = payload + bch.encode(bytearray(payload))
    bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))
    if len(bits) != 96:
        raise ValueError('Expected a 96-bit BCH packet.')
    return payload, np.concatenate([bits, np.zeros(4, dtype=np.uint8)])


def recovery_metrics(expected_payload, expected_bits, predicted):
    from ecc import create_bch, decode_inplace

    predicted = np.asarray(predicted).reshape(-1)
    if predicted.size != 100 or not np.isin(predicted, [0, 1]).all():
        raise ValueError('Expected 100 binary decoder outputs.')
    # Exclude the four fixed padding bits from the primary raw accuracy metric.
    packet = bytearray(np.packbits(predicted[:96].astype(np.uint8)).tobytes())
    bch = create_bch()
    payload, parity = packet[:-bch.ecc_bytes], packet[-bch.ecc_bytes:]
    corrected = decode_inplace(bch, payload, parity)
    return {
        'packet_bit_accuracy': float(np.mean(predicted[:96] == expected_bits[:96])),
        'payload_bit_accuracy': float(np.mean(predicted[:56] == expected_bits[:56])),
        'bch_decode_success': int(corrected >= 0),
        'message_success': int(corrected >= 0 and bytes(payload) == expected_payload),
        'corrected_bits': int(corrected),
    }
