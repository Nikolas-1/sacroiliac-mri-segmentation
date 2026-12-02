"""Prepare a volume and its mask locally for instant review in Streamlit."""

import argparse
from pathlib import Path

import torch

from sij_io import inspect_dicom, load_dicom, nifti_bytes, normalize_volume, read_nifti, remove_frame_artifact
from sij_model import load_models, segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="DICOM folder or NIfTI file")
    parser.add_argument("destination", type=Path, help="New output directory for the prepared case")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.destination.exists() and (not args.destination.is_dir() or any(args.destination.iterdir())):
        parser.error("elige una carpeta de destino vacía")

    if args.source.is_dir():
        available = inspect_dicom(sorted(args.source.rglob("*")), require_deidentified=False)
        candidates = [series for series in available if series.recommended]
        if len(candidates) != 1:
            parser.error("se esperaba una sola serie STIR semicoronal con geometría válida")
        volume = load_dicom(candidates[0].files)
    elif args.source.is_file():
        volume = read_nifti(args.source.read_bytes())
    else:
        parser.error("indica una carpeta DICOM o un archivo NIfTI existente")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(device)
    mask = remove_frame_artifact(segment(normalize_volume(volume.voxels), models, device))
    prepared_volume = nifti_bytes(volume.voxels, volume)
    prepared_mask = nifti_bytes(mask, volume)
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "volume.nii.gz").write_bytes(prepared_volume)
    (args.destination / "mask.nii.gz").write_bytes(prepared_mask)
    print(f"Listo · {len(mask)} cortes · {int(mask.any(axis=(1, 2)).sum())} con predicción · {device}")


if __name__ == "__main__":
    main()
