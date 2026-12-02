"""Exercise V6 fixed-size inputs and raw-top1 mapping independently of a board."""
from importlib.util import find_spec
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from gpu_iq_recognizer import SigRecGpuRecognizer
from recognition_pipeline import PacketRecognitionPipeline
from recognition_results import IQ_PACKET_SAMPLES
from v6_iq_recognizer import V6ClosedSetRecognizer, WINDOW_SAMPLES, tf224_rgb


@unittest.skipUnless(find_spec("scipy") and find_spec("matplotlib"), "V6 image dependencies are unavailable")
class V6ClosedSetTests(unittest.TestCase):
    def test_tf224_resolves_frequency_and_rejects_partial_windows(self):
        samples = np.exp(2j*np.pi*.25*np.arange(WINDOW_SAMPLES)).astype(np.complex64)
        rgb = tf224_rgb(samples, 400_000)
        self.assertEqual(rgb.shape, (224, 224, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        # The +Fs/4 FFT bin lies near the 75% row of the fftshifted image.
        ridge = np.argmax(rgb[..., 0].astype(np.float64).mean(axis=1))
        self.assertLessEqual(abs(ridge - 167), 2)
        with self.assertRaises(ValueError):
            tf224_rgb(samples[:-1], 400_000)

    def test_maps_raw_winner_then_votes_and_saves_full_iq(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.batches = []

            def forward(self, images, rate):
                self.batches.append((tuple(images.shape), rate.clone()))
                # GSM is the raw top1, even though DMR+PDT have greater summed mass.
                logits = torch.full((len(images), 20), -25.)
                logits[:, :3] = torch.tensor([3., 2.8, 2.8])
                return logits

        model = Model()
        raw_classes = ("GSM", "DMR", "PDT", *(f"raw_{i}" for i in range(17)))
        classes = ("GSM", "数字集群", *(f"business_{i}" for i in range(12)))
        mapping = {name: classes[2+min(index, 11)] for index, name in enumerate(raw_classes[3:])}
        mapping.update(GSM="GSM", DMR="数字集群", PDT="数字集群")
        recognizer = V6ClosedSetRecognizer(model, raw_classes, classes, mapping, device="cpu", batch_size=10)
        iq = torch.zeros((IQ_PACKET_SAMPLES, 2), dtype=torch.int16)
        rate = 123_456
        meta = {"center_hz": 700_000_000, "bandwidth_hz": 20_000}
        progress = []
        store = Mock()
        store.save.return_value = 15
        pipeline = PacketRecognitionPipeline(recognizer, store, "test")
        with patch("v6_iq_recognizer.tf224_rgb", return_value=np.zeros((224, 224, 3), np.uint8)) as image:
            result, packet_id = pipeline.recognize_iq(iq, rate, meta, progress=lambda a, b: progress.append((a, b)))
        self.assertEqual(packet_id, 15)
        self.assertEqual(result.class_name, "GSM")
        self.assertGreater(result.probabilities["数字集群"], result.probabilities["GSM"])
        self.assertEqual(result.vote_counts["GSM"], 36)
        self.assertEqual(result.sample_count, IQ_PACKET_SAMPLES)
        self.assertEqual(result.sample_rate_hz, rate)
        self.assertEqual(result.windows[-1].start_sample+result.windows[-1].sample_count, 36*WINDOW_SAMPLES)
        self.assertEqual(image.call_count, 36)
        self.assertTrue(all(call.args[0].shape == (WINDOW_SAMPLES,) and call.args[1] == rate
                            for call in image.call_args_list))
        self.assertEqual(progress[-1], (36, 36))
        self.assertEqual([shape for shape, _ in model.batches],
                         [(10, 3, 224, 224)]*3 + [(6, 3, 224, 224)])
        self.assertTrue(all(torch.all(rates == rate) for _, rates in model.batches))
        self.assertIs(store.save.call_args.args[3], iq)

    def test_live_loader_routes_v6_but_does_not_guess_legacy_format(self):
        saved = {"model_type": "image_fs_fusion"}
        with (patch("gpu_iq_recognizer.torch.load", return_value=saved) as load,
              patch.object(V6ClosedSetRecognizer, "from_saved") as v6):
            self.assertIs(SigRecGpuRecognizer.from_checkpoint("best.pt", allow_v6=True), v6.return_value)
            v6.assert_called_once_with(saved, device=torch.device("cuda"))
            self.assertTrue(load.call_args.kwargs["weights_only"])
            with self.assertRaisesRegex(ValueError, "supported ResNet"):
                SigRecGpuRecognizer.from_checkpoint("best.pt")
