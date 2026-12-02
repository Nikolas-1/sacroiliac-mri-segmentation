import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import nibabel as nib
import numpy as np
from streamlit.testing.v1 import AppTest
import torch

from sij_io import Volume, _order_slices, nifti_bytes, normalize_volume, read_nifti
from sij_model import segment


class NiftiTests(TestCase):
    def test_mask_preserves_geometry_with_clean_header(self):
        voxels = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        affine = np.array([[0, -2, 0, 5], [3, 0, 0, 4], [0, 0, 4, 3], [0, 0, 0, 1]])
        original = nib.Nifti1Image(voxels.transpose(2, 1, 0), affine)
        original.header["descrip"] = "private metadata"
        original.header.set_xyzt_units("mm")
        volume = read_nifti(original.to_bytes())
        mask = (volume.voxels > 11).astype(np.uint8)
        result = read_nifti(nifti_bytes(mask, volume))
        np.testing.assert_array_equal(result.voxels, mask)
        np.testing.assert_allclose(result.affine, affine)
        self.assertEqual(result.units, "mm")
        self.assertNotIn(b"private metadata", gzip.decompress(nifti_bytes(mask, volume)))

    def test_rejects_a_time_series(self):
        data = np.ones((2, 2, 2, 2), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "tridimensional"):
            read_nifti(nib.Nifti1Image(data, np.eye(4)).to_bytes())

    def test_normalization_produces_float32(self):
        values = normalize_volume(np.arange(64).reshape(4, 4, 4))
        self.assertEqual(values.dtype, np.float32)
        self.assertEqual((values.min(), values.max()), (0, 1))


class GeometryTests(TestCase):
    def series(self, positions):
        orientation = np.array([1, 0, 0, 0, 1, 0])
        return [
            (Path(f"{i}.dcm"), orientation, np.array([0, 0, z]), np.array([1, 1]), (32, 32))
            for i, z in enumerate(positions)
        ]

    def test_sorts_by_spatial_position(self):
        paths, _ = _order_slices(self.series([3, 0, 1, 2]))
        self.assertEqual(tuple(p.name for p in paths), ("1.dcm", "2.dcm", "3.dcm", "0.dcm"))

    def test_rejects_duplicates_and_missing_slices(self):
        for positions in ([0, 1, 1, 2], [0, 1, 2, 4]):
            with self.subTest(positions=positions), self.assertRaisesRegex(ValueError, "saltos"):
                _order_slices(self.series(positions))


class EnsembleTests(TestCase):
    def test_averages_probabilities_and_repeats_edge_cuts(self):
        class CentralScore:
            def __init__(self, shift):
                self.shift = shift

            def __call__(self, batch):
                torch.testing.assert_close(batch[0, 0], batch[0, 1])
                torch.testing.assert_close(batch[-1, 1], batch[-1, 2])
                return batch[:, 1:2] + self.shift

        volume = np.array([-1, 1], dtype=np.float32).reshape(2, 1, 1)
        result = segment(volume, [CentralScore(-1), CentralScore(1)], "cpu")
        np.testing.assert_array_equal(result[:, 0, 0], (0, 1))


class ViewTests(TestCase):
    def test_public_mode_defaults_to_public_case(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {
            "SIJ_DEMO_DIR": directory, "SIJ_PUBLIC_HOST": "1", "SIJ_FSFB_AUTHORIZED": "0",
        }):
            volume = Volume(np.arange(24, dtype=np.float32).reshape(2, 3, 4), np.eye(4), "mm")
            for kind in ("fsfb", "public"):
                folder = Path(directory) / kind
                folder.mkdir()
                (folder / "volume.nii.gz").write_bytes(nifti_bytes(volume.voxels, volume))
                (folder / "mask.nii.gz").write_bytes(nifti_bytes((volume.voxels > 12).astype(np.uint8), volume))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
            self.assertFalse(app.exception)
            next(b for b in app.button if b.label == "Abrir caso de demostración").click().run()
            self.assertFalse(app.exception)
            titles = {heading.value for heading in app.subheader}
            self.assertIn("Ejemplo de demostración · dataset público", titles)
            self.assertNotIn("Caso de demostración · FSFB", titles)
            self.assertEqual(app.slider[0].value, 2)
            app.radio[0].set_value("RM original").run()
            self.assertFalse(app.exception)
            self.assertIn("RM original", app.radio[0].value)
