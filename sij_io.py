"""Input volumes, DICOM series selection and geometry-preserving NIfTI export."""

from collections import defaultdict
from dataclasses import dataclass
import gzip
from io import BytesIO
from math import prod
from pathlib import Path
import re

import nibabel as nib
import numpy as np
import SimpleITK as sitk

MAX_UPLOAD_BYTES = 200 * 1024**2
MAX_DICOM_FILES = 1024
MAX_VOXELS = 16 * 1024**2
MAX_NIFTI_BYTES = 8 * MAX_VOXELS + 1024**2


@dataclass(frozen=True)
class Volume:
    voxels: np.ndarray  # (slice, row, column)
    affine: np.ndarray  # NIfTI voxel (column, row, slice) to RAS+
    units: str = "unknown"


@dataclass(frozen=True)
class Series:
    files: tuple[Path, ...]
    plane: str
    sequence: str
    error: str = ""

    @property
    def recommended(self):
        return not self.error and self.sequence == "STIR" and self.plane == "Semicoronal"


def _check_shape(shape):
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("Selecciona un volumen tridimensional con una sola secuencia.")
    if max(shape[:2]) > 1024 or prod(shape) > MAX_VOXELS:
        raise ValueError("El volumen supera el tamaño que admite la demostración.")


def read_nifti(content):
    try:
        if content[:2] == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=BytesIO(content)) as compressed:
                content = compressed.read(MAX_NIFTI_BYTES + 1)
        if len(content) > MAX_NIFTI_BYTES:
            raise ValueError("El volumen NIfTI descomprimido supera el tamaño permitido.")
        is_nifti2 = content[:4] in ((540).to_bytes(4, "little"), (540).to_bytes(4, "big"))
        image_type = nib.Nifti2Image if is_nifti2 else nib.Nifti1Image
        image = image_type.from_bytes(content)
        _check_shape(image.shape)
        affine = image.affine
        if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) != 3:
            raise ValueError("La geometría NIfTI está incompleta o es inválida.")
        voxels = image.get_fdata(dtype=np.float32).transpose(2, 1, 0)
        units = image.header.get_xyzt_units()[0]
    except (OSError, EOFError, KeyError, nib.spatialimages.HeaderDataError, nib.filebasedimages.ImageFileError):
        raise ValueError("No se pudo leer el volumen NIfTI. Comprueba que el archivo esté completo.") from None
    if not np.isfinite(voxels).all():
        raise ValueError("El volumen contiene intensidades no válidas.")
    return Volume(voxels, affine, units)


def normalize_volume(voxels):
    lo, hi = (float(value) for value in np.percentile(voxels, [0.5, 99.5]))
    return np.ascontiguousarray(np.clip((voxels - lo) / (hi - lo + 1e-8), 0.0, 1.0), dtype=np.float32)


def nifti_bytes(voxels, volume):
    if voxels.shape != volume.voxels.shape:
        raise ValueError("El volumen y la máscara tienen dimensiones distintas.")
    image = nib.Nifti1Image(voxels.transpose(2, 1, 0), volume.affine)
    image.header.set_xyzt_units(volume.units)
    return gzip.compress(image.to_bytes(), mtime=0)


def read_aligned_mask(content, volume):
    mask = read_nifti(content)
    if (
        mask.voxels.shape != volume.voxels.shape
        or not np.allclose(mask.affine, volume.affine, rtol=0, atol=1e-4)
        or mask.units != volume.units
    ):
        raise ValueError("La máscara debe usar las mismas dimensiones, orientación y espaciado que la resonancia.")
    if not np.logical_or(mask.voxels == 0, mask.voxels == 1).all():
        raise ValueError("Carga una máscara binaria con valores 0 para el fondo y 1 para las articulaciones.")
    return mask.voxels.astype(np.uint8)


def remove_frame_artifact(mask):
    # The artifact spans all four in-plane faces and stays at the outer edge.
    faces = (mask[:, 0, :], mask[:, -1, :], mask[:, :, 0], mask[:, :, -1])
    if any(np.count_nonzero(face) < face.size / 2 for face in faces):
        return mask
    margin = max(1, int(min(mask.shape[1:]) * 0.02))
    if min(mask.shape[1:]) <= 2 * margin:
        return mask
    labels = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(mask)))
    candidates = None
    for face in (labels[:, 0, :], labels[:, -1, :], labels[:, :, 0], labels[:, :, -1]):
        ids, counts = np.unique(face, return_counts=True)
        spanning = set(ids[(ids != 0) & (counts >= face.size / 2)])
        candidates = spanning if candidates is None else candidates & spanning
    interior = set(np.unique(labels[:, margin:-margin, margin:-margin]))
    frame = candidates - interior
    if not frame:
        return mask
    return np.where(np.isin(labels, list(frame)), 0, mask).astype(np.uint8)


def dice_by_cut(predicted, reference):
    axes = (1, 2)
    intersection = np.count_nonzero(predicted & reference, axis=axes)
    denominator = np.count_nonzero(predicted, axis=axes) + np.count_nonzero(reference, axis=axes)
    by_cut = np.divide(
        2 * intersection, denominator,
        out=np.full(len(denominator), np.nan), where=denominator != 0,
    )
    total = int(denominator.sum())
    return 2 * int(intersection.sum()) / total if total else np.nan, by_cut


def _vector(value, length):
    items = np.array([float(item) for item in value.split("\\")])
    if len(items) != length or not np.isfinite(items).all():
        raise ValueError("Metadatos espaciales inválidos.")
    return items


def _order_slices(group):
    # DICOM locates pixels in the patient coordinate system. Filenames and instance
    # numbers are insufficient for ordering, especially after re-export.
    orientation = group[0][1]
    spacing = group[0][3]
    normal = np.cross(orientation[:3], orientation[3:])
    if not (
        np.allclose(np.linalg.norm(orientation.reshape(2, 3), axis=1), 1, atol=1e-3)
        and np.isclose(np.linalg.norm(normal), 1, atol=1e-3)
        and (spacing > 0).all()
    ):
        raise ValueError("La orientación o el espaciado de la serie es inválido.")
    if any(
        not np.allclose(item[1], orientation, atol=1e-4)
        or not np.allclose(item[3], spacing, atol=1e-4)
        or item[4] != group[0][4]
        for item in group
    ):
        raise ValueError("La serie mezcla cortes con distinta orientación, tamaño o espaciado.")
    _check_shape((*group[0][4], len(group)))
    ordered = sorted(group, key=lambda item: float(np.dot(item[2], normal)))
    if len(ordered) < 3:
        raise ValueError("La serie debe tener al menos tres cortes.")
    steps = np.diff([item[2] for item in ordered], axis=0)
    distances = steps @ normal
    median = np.median(distances)
    if (distances <= 0.01).any() or not np.allclose(steps, median * normal, atol=0.10):
        raise ValueError("La serie tiene cortes duplicados o saltos de posición.")
    axis = int(np.argmax(np.abs(normal)))
    plane = ("Sagital", "Coronal", "Axial")[axis]
    if axis == 1 and abs(normal[2]) > 0.1:
        plane = "Semicoronal"
    return tuple(item[0] for item in ordered), plane


def inspect_dicom(paths, *, require_deidentified=True):
    groups = defaultdict(list)
    rejected = set()
    for path in paths:
        if path.name.startswith("._") or path.suffix.lower() != ".dcm":
            continue
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        try:
            reader.ReadImageInformation()
        except RuntimeError:
            continue

        def tag(key):
            return reader.GetMetaData(key).strip() if reader.HasMetaDataKey(key) else ""

        if tag("0008|0060") != "MR":
            continue
        key = (tag("0020|000d"), tag("0020|000e"))
        if not all(key):
            continue
        if require_deidentified and (
            tag("0012|0062") != "YES" or tag("0028|0301") == "YES"
            or tag("0010|0010").strip("^ ").upper() not in {"", "ANON", "ANONYMOUS", "ANONYMIZED"}
        ):
            raise ValueError("Carga una copia DICOM desidentificada y marcada como tal en sus encabezados.")
        description = f"{tag('0008|103e')} {tag('0018|1030')}".upper()
        match = re.search(r"\b(STIR|TIRM|T1|T2)\b", description)
        sequence = {"TIRM": "STIR"}.get(match[0], match[0]) if match else "Sin etiqueta"
        try:
            size = reader.GetSize()
            if tag("0028|0008") not in ("", "1") or len(size) not in (2, 3) or (len(size) == 3 and size[2] != 1):
                raise ValueError("Se requiere un archivo DICOM por corte.")
            groups[key].append((
                path, _vector(tag("0020|0037"), 6), _vector(tag("0020|0032"), 3),
                _vector(tag("0028|0030"), 2), size[:2], sequence,
            ))
        except ValueError:
            rejected.add(key)
    result = []
    for key, slices in groups.items():
        sequence = slices[0][5]
        try:
            if key in rejected:
                raise ValueError("Faltan datos de geometría en algunos cortes.")
            ordered, plane = _order_slices(slices)
            result.append(Series(ordered, plane, sequence))
        except ValueError as error:
            result.append(Series(tuple(item[0] for item in slices), "Sin verificar", sequence, str(error)))
    if not result:
        raise ValueError("No se encontraron series DICOM de resonancia compatibles.")
    return result


def load_dicom(files):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(path) for path in files])
    try:
        image = reader.Execute()
    except RuntimeError:
        raise ValueError("No se pudo reconstruir la serie. Comprueba que los cortes se puedan abrir.") from None
    _check_shape(image.GetSize())
    voxels = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    if voxels.ndim != 3 or not np.isfinite(voxels).all():
        raise ValueError("La serie contiene datos de imagen que no se pueden procesar.")
    lps = np.eye(4)
    lps[:3, :3] = np.reshape(image.GetDirection(), (3, 3)) @ np.diag(image.GetSpacing())
    lps[:3, 3] = image.GetOrigin()
    return Volume(voxels, np.diag([-1, -1, 1, 1]) @ lps, "mm")
