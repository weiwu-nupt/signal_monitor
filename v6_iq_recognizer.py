"""Closed-set V6 IQ recognition from the checkpoint's TF224 configuration."""
from dataclasses import replace
from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn

from recognition_results import IQ_PACKET_SAMPLES, WindowPrediction, majority_result


PREPROCESSING_ID = "tf224_canonical_v1"
WINDOW_SAMPLES = 28_800
IMAGE_SIZE = 224
FFT_LENGTH = 1024
_MEAN = (.485, .456, .406)
_STD = (.229, .224, .225)
_TF_CONTRACT = dict(
    slice_num_samples=WINDOW_SAMPLES, window="hann", window_length=256,
    hop_length=128, fft_length=FFT_LENGTH, two_sided=True, fftshift=True,
    detrend=False, scaling="spectrum", mode="magnitude", remove_mean=False,
    rms_normalization=False, dc_suppress_bins=0, db="20*log10(magnitude+1e-12)",
    resize="scipy_zoom_order1_before_percentiles", percentiles=[1.0, 99.8],
    gamma=.85, colormap="viridis_bytes_RGB", iq_dtype="complex64",
    db_resize_dtype="float32",
)


class ImageFsFusion(nn.Module):
    """ResNet18 features fused with the actual sample rate supplied in Hz."""

    def __init__(self, class_count, dropout):
        super().__init__()
        from torchvision.models import resnet18

        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.fs_mlp = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(544, class_count))
        for name, value in (
            ("fs_log_mean", 0.), ("fs_log_std", 1.), ("fs_log_raw_std", 0.),
            ("fs_std_threshold", 1e-6), ("fs_stats_count", 0),
            ("fs_stats_fitted", False), ("fs_stats_used_fallback", False),
        ):
            self.register_buffer(name, torch.tensor(value))

    def forward(self, images, fs_hz):
        with torch.autocast(device_type=fs_hz.device.type, enabled=False):
            log_rate = (torch.log10(fs_hz) - self.fs_log_mean) / self.fs_log_std
            rate_features = self.fs_mlp(log_rate)
        return self.classifier(torch.cat((self.backbone(images), rate_features), dim=1))


@lru_cache(maxsize=1)
def _tf224_backend():
    try:
        from scipy.ndimage import zoom
        from scipy.signal import spectrogram
        from matplotlib import colormaps
    except ImportError as exc:
        raise RuntimeError("V6 时频图生成需要 SciPy 和 Matplotlib") from exc
    return spectrogram, zoom, colormaps["viridis"]


def tf224_rgb(iq, sample_rate_hz):
    """Render exactly one 28,800-complex-point window using the saved contract."""
    spectrogram, zoom, viridis = _tf224_backend()
    iq = np.asarray(iq, dtype=np.complex64)
    if iq.shape != (WINDOW_SAMPLES,) or not np.isfinite(iq).all():
        raise ValueError(f"V6 每张图需要 {WINDOW_SAMPLES:,} 个有效复数 IQ 点")
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("V6 需要实际 IQ 采样率（Hz）")
    _, _, magnitude = spectrogram(
        iq, fs=sample_rate_hz, window="hann", nperseg=256, noverlap=128,
        nfft=FFT_LENGTH, detrend=False, return_onesided=False, scaling="spectrum", mode="magnitude",
    )
    db = (20*np.log10(np.fft.fftshift(magnitude, axes=0) + 1e-12)).astype(np.float32)
    image = zoom(db, (IMAGE_SIZE/db.shape[0], IMAGE_SIZE/db.shape[1]), order=1, prefilter=False)
    low, high = np.percentile(image, (1, 99.8))
    if high > low:
        levels = np.clip((image - low) / (high - low), 0, 1) ** .85
    else:
        levels = np.zeros_like(image)
    return np.ascontiguousarray(viridis(levels, bytes=True)[..., :3])


class V6ClosedSetRecognizer:
    preprocessing_id = PREPROCESSING_ID
    window_samples = WINDOW_SAMPLES
    iq_device = torch.device("cpu")

    def __init__(self, model, raw_classes, classes, raw_to_business, *, device, batch_size=12):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda:0")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("V6 实时识别需要可用的 CUDA GPU")
        # Report missing preprocessing dependencies at model load, before issuing capture tasks.
        _tf224_backend()
        self.model = model.to(self.device).eval()
        self.raw_class_names = tuple(raw_classes)
        self.class_names = tuple(classes)
        self.raw_to_business = tuple(raw_to_business[name] for name in self.raw_class_names)
        self._business_indices = np.array([self.class_names.index(name) for name in self.raw_to_business])
        self._mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)
        self.batch_size = batch_size

    @classmethod
    def from_saved(cls, saved, *, device="cuda"):
        config = saved.get("preprocessing_config") or {}
        network = config.get("network") or {}
        if (saved.get("model_type") != "image_fs_fusion" or saved.get("architecture") != "resnet18"
                or saved.get("preprocessing_id") != PREPROCESSING_ID
                or config.get("preprocessing_id") != PREPROCESSING_ID
                or config.get("image_size") != IMAGE_SIZE or config.get("color_mode") != "RGB"
                or network.get("resize") != "PIL_bilinear" or network.get("antialias") is not True
                or network.get("augmentation") != "none"
                or tuple(network.get("mean", ())) != _MEAN or tuple(network.get("std", ())) != _STD
                or config.get("tf") != _TF_CONTRACT
                or saved.get("metadata_fields") != ["fs_tf_hz"] or saved.get("metadata_unit") != "Hz"):
            raise ValueError("不支持该 V6 权重的网络结构或 TF224 预处理配置")
        mapping = saved.get("output_mapping") or {}
        raw_classes = tuple(saved.get("class_names") or ())
        classes = tuple(saved.get("business_class_names") or ())
        raw_to_business = mapping.get("raw_to_business") or {}
        if (saved.get("num_classes") != 20 or len(raw_classes) != 20 or len(set(raw_classes)) != 20
                or saved.get("class_to_idx") != {name: i for i, name in enumerate(raw_classes)}
                or len(classes) != 14 or len(set(classes)) != 14
                or tuple(mapping.get("raw_class_names") or ()) != raw_classes
                or tuple(mapping.get("business_class_names") or ()) != classes
                or set(raw_to_business) != set(raw_classes) or set(raw_to_business.values()) != set(classes)
                or saved.get("prediction_policy") != "map_top1" or mapping.get("prediction_policy") != "map_top1"):
            raise ValueError("V6 权重缺少有效的 20 类到 14 类映射")
        model = ImageFsFusion(len(raw_classes), float(saved.get("dropout", .3)))
        model.load_state_dict(saved["model_state"], strict=True)
        if (not bool(model.fs_stats_fitted) or not math.isfinite(float(model.fs_log_mean))
                or not math.isfinite(float(model.fs_log_std)) or not 0 < float(model.fs_log_std)):
            raise ValueError("V6 权重缺少有效的采样率训练统计量")
        return cls(model, raw_classes, classes, raw_to_business, device=device)

    def _window_predictions(self, logits, first_index, batch_count):
        if logits.shape != (batch_count, len(self.raw_class_names)):
            raise ValueError("V6 模型输出必须是每张图对应的 20 个原始分数")
        scores = torch.softmax(logits.float(), dim=1).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("V6 模型输出包含无效分数")
        for index, row in enumerate(scores, first_index):
            totals = np.zeros(len(self.class_names), dtype=np.float64)
            np.add.at(totals, self._business_indices, row)
            totals /= totals.sum()
            probs = dict(zip(self.class_names, map(float, totals)))
            winner = self.raw_to_business[int(np.argmax(row))]
            yield WindowPrediction(index*WINDOW_SAMPLES, WINDOW_SAMPLES, winner, probs[winner], probs)

    @torch.inference_mode()
    def infer_packet_iq(self, iq_i16, sample_rate_hz, *, cancelled=None, progress=None, preview=None):
        if iq_i16.shape != (IQ_PACKET_SAMPLES, 2) or iq_i16.dtype != torch.int16:
            raise ValueError("V6 实时识别需要完整的 4 MiB int16 交错 IQ")
        if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0 or int(sample_rate_hz) != sample_rate_hz:
            raise ValueError("V6 需要有效的实际 IQ 采样率（整数 Hz）")
        if cancelled and cancelled():
            raise InterruptedError("IQ recognition cancelled")
        iq = iq_i16.detach().cpu().numpy()
        count = len(iq)
        window_count = count // WINDOW_SAMPLES
        predictions = []
        for first in range(0, window_count, self.batch_size):
            images = []
            for index in range(first, min(first+self.batch_size, window_count)):
                if cancelled and cancelled():
                    raise InterruptedError("IQ recognition cancelled")
                start = index*WINDOW_SAMPLES
                parts = iq[start:start+WINDOW_SAMPLES].astype(np.float32) / 32768
                samples = parts[:, 0] + 1j*parts[:, 1]
                images.append(tf224_rgb(samples, sample_rate_hz))
            batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32) / 255
            inputs = (batch - self._mean) / self._std
            rates = torch.full((len(images), 1), float(sample_rate_hz), device=self.device, dtype=torch.float32)
            votes = list(self._window_predictions(self.model(inputs, rates), first, len(images)))
            predictions.extend(votes)
            if cancelled and cancelled():
                raise InterruptedError("IQ recognition cancelled")
            if preview and first < 8:
                preview([dict(image_index=first+i+1, start_sample=vote.start_sample,
                              sample_count=vote.sample_count, rgb=images[i],
                              class_name=vote.class_name, confidence=vote.confidence)
                         for i, vote in enumerate(votes[:8-first])])
            if progress:
                progress(len(predictions), window_count)
        result = majority_result(predictions, self.class_names, window_count*WINDOW_SAMPLES,
                                 int(sample_rate_hz), WINDOW_SAMPLES*1000/sample_rate_hz, FFT_LENGTH,
                                 require_window_max=False)
        # The short tail is not an input window. Preserve the entire original IQ packet for playback.
        return replace(result, sample_count=count)
