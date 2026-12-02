from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import os

import numpy as np
import streamlit as st

from sij_io import (
    MAX_DICOM_FILES,
    MAX_UPLOAD_BYTES,
    inspect_dicom,
    load_dicom,
    nifti_bytes,
    normalize_volume,
    read_nifti,
)

BASE = Path(__file__).resolve().parent
DEMO_DIR = Path(os.environ.get("SIJ_DEMO_DIR", BASE / ".demo"))
PUBLIC_HOST = os.environ.get("SIJ_PUBLIC_HOST") == "1" or os.environ.get("RENDER") == "true"
SHOW_FSFB = not PUBLIC_HOST or os.environ.get("SIJ_FSFB_AUTHORIZED") == "1"

st.set_page_config(page_title="Segmentación sacroilíaca", layout="wide")


@st.cache_resource(show_spinner=False)
def get_models():
    import torch
    from sij_model import load_models

    device = os.environ.get("SIJ_DEVICE", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_models(device), device


@st.cache_resource
def inference_lock():
    return Lock()


@contextmanager
def temporary_dicom(uploads, indices):
    with TemporaryDirectory(prefix="sij-series-") as directory:
        paths = []
        for i in indices:
            path = Path(directory) / f"{i:05d}.dcm"
            path.write_bytes(uploads[i].getbuffer())
            paths.append(path)
        yield paths


def suggested_slice(voxels, mask):
    if mask is not None:
        positive = np.flatnonzero(mask.any(axis=(1, 2)))
        if positive.size:
            return int(positive[len(positive) // 2]) + 1
    return (len(voxels) + 1) // 2


def set_study(volume, title, note, can_segment, mask=None):
    st.session_state.study = {
        "volume": volume,
        "display": normalize_volume(volume.voxels),
        "title": title,
        "note": note,
        "can_segment": can_segment,
        "mask": mask,
    }
    st.session_state.slice_number = suggested_slice(volume.voxels, mask)
    st.session_state.pop("correct_orientation", None)
    st.session_state.pop("display_mode", None)
    st.session_state.pop("mask_download", None)


def demo_available(kind):
    return all((DEMO_DIR / kind / name).is_file() for name in ("volume.nii.gz", "mask.nii.gz"))


def load_demo():
    kind = "fsfb" if SHOW_FSFB and demo_available("fsfb") else "public"
    if not demo_available(kind):
        raise ValueError("El caso preparado todavía no está disponible. Puedes cargar otro estudio.")
    folder = DEMO_DIR / kind
    volume = read_nifti((folder / "volume.nii.gz").read_bytes())
    mask = read_nifti((folder / "mask.nii.gz").read_bytes())
    if (
        mask.voxels.shape != volume.voxels.shape
        or not np.allclose(mask.affine, volume.affine, atol=1e-5)
        or mask.units != volume.units
        or not np.logical_or(mask.voxels == 0, mask.voxels == 1).all()
    ):
        raise ValueError("La máscara guardada no coincide con el volumen preparado.")
    title = "Caso de demostración · FSFB" if kind == "fsfb" else "Ejemplo de demostración · dataset público"
    note = (
        "STIR semicoronal · Predicción precalculada · Caso sin anotaciones de referencia"
        if kind == "fsfb" else
        "Predicción precalculada · Ejemplo del conjunto utilizado para entrenar el modelo"
    )
    set_study(volume, title, note, False, mask.voxels.astype(np.uint8))


def clear_session():
    for key in list(st.session_state):
        del st.session_state[key]


def show_upload():
    if not st.checkbox("Confirmo que los archivos están desidentificados y autorizados para esta aplicación."):
        return
    fmt = st.radio("Formato", ("Carpeta DICOM", "Archivo NIfTI"), horizontal=True)
    if fmt == "Archivo NIfTI":
        upload = st.file_uploader("Volumen NIfTI 3D", type=["nii", "nii.gz"], key="nifti_upload")
        if st.button("Leer volumen", disabled=upload is None, width="stretch"):
            try:
                if upload.size > MAX_UPLOAD_BYTES:
                    raise ValueError("El archivo supera 200 MiB.")
                volume = read_nifti(upload.getvalue())
                set_study(volume, "Volumen NIfTI", "Estudio cargado", True)
            except ValueError as error:
                st.error(str(error))
        return

    uploads = st.file_uploader(
        "Carpeta del estudio", type=["dcm"], accept_multiple_files="directory",
        key="dicom_upload", on_change=lambda: st.session_state.pop("series_list", None),
        help="Elige la carpeta que contiene los archivos DICOM. Se admiten hasta 200 MiB en total.",
    )
    if st.button("Buscar series", disabled=not uploads, width="stretch"):
        st.session_state.pop("series_list", None)
        try:
            if len(uploads) > MAX_DICOM_FILES or sum(file.size for file in uploads) > MAX_UPLOAD_BYTES:
                raise ValueError("La carpeta supera el límite de 200 MiB o contiene más de 1024 archivos.")
            indices = [i for i, file in enumerate(uploads) if not file.name.replace("\\", "/").split("/")[-1].startswith("._")]
            with temporary_dicom(uploads, indices) as paths:
                st.session_state.series_list = inspect_dicom(paths)
        except ValueError as error:
            st.error(str(error))
    series_list = st.session_state.get("series_list")
    if uploads and series_list:
        labels = [
            f"Serie {i + 1} · {item.sequence} · {item.plane} · {len(item.files)} cortes"
            for i, item in enumerate(series_list)
        ]
        recommended = next((i for i, item in enumerate(series_list) if item.recommended), 0)
        choice = st.selectbox("Serie de resonancia", range(len(labels)), index=recommended, format_func=labels.__getitem__)
        series = series_list[choice]
        if series.recommended:
            st.caption("Serie de referencia para el modelo: STIR semicoronal.")
        elif series.error:
            st.warning(series.error)
        else:
            st.caption("Disponible para revisión. Para segmentar, elige una serie STIR semicoronal.")
        if st.button("Abrir serie", disabled=bool(series.error), width="stretch"):
            try:
                with temporary_dicom(uploads, [int(path.stem) for path in series.files]) as paths:
                    volume = load_dicom(paths)
                set_study(volume, labels[choice], "Estudio cargado", series.recommended)
            except ValueError as error:
                st.error(str(error))


def make_prediction(study):
    from sij_model import segment

    lock = inference_lock()
    if not lock.acquire(blocking=False):
        st.info("El servidor está procesando otro estudio. Intenta de nuevo en unos segundos.")
        return
    bar = None
    try:
        bar = st.progress(0, text="Preparando los nueve modelos")
        models, device = get_models()
        mask = segment(
            study["display"], models, device,
            progress=lambda done, total: bar.progress(done / total, text=f"Modelo {done} de {total}"),
        )
        study["mask"] = mask
        st.session_state.slice_number = suggested_slice(study["display"], mask)
        st.session_state.pop("display_mode", None)
        st.session_state.pop("mask_download", None)
    except ValueError as error:
        st.error(str(error))
    except (OSError, RuntimeError):
        st.error("La segmentación se interrumpió. Puedes seguir revisando la resonancia e intentarlo de nuevo.")
    finally:
        lock.release()
        if bar is not None:
            bar.empty()


with st.sidebar:
    st.subheader("Estudio")
    if st.button("Abrir caso de demostración", type="primary", width="stretch"):
        try:
            load_demo()
        except (OSError, ValueError) as error:
            st.error(str(error) if isinstance(error, ValueError) else "No se pudo abrir el caso preparado.")
    with st.expander("Cargar otro estudio"):
        show_upload()
    if st.session_state.get("study"):
        st.button("Limpiar sesión", on_click=clear_session, width="stretch")

st.title("Segmentación sacroilíaca")
st.caption("Visor de resonancia · Prototipo académico")
study = st.session_state.get("study")
if study is None:
    with st.container(border=True):
        st.subheader("Visor")
        st.markdown("Abre el caso de demostración para recorrer los cortes y revisar la máscara del modelo.")
        st.caption("También puedes cargar una serie DICOM o un volumen NIfTI.")
    st.stop()

st.subheader(study["title"])
st.caption(study["note"])
if study["can_segment"]:
    confirmed = True
    if study["title"] == "Volumen NIfTI":
        confirmed = st.checkbox(
            "El volumen es STIR semicoronal y los cortes están en el tercer eje.", key="correct_orientation"
        )
    if st.button("Segmentar", type="primary", disabled=not confirmed):
        make_prediction(study)

mask = study["mask"]
voxel_data = study["display"]
total, height, width = voxel_data.shape
metadata = f"{total} cortes · {width} × {height} píxeles"
view, controls = st.columns([3, 1], gap="large")
with controls:
    st.markdown("**Vista**")
    if mask is not None:
        mode = st.radio(
            "Vista de la resonancia", ("Superposición", "RM original"),
            key="display_mode", label_visibility="collapsed",
        )
    else:
        mode = "RM original"
    st.caption(metadata)
    if mask is not None:
        st.caption("Turquesa · Región marcada por el modelo")
        if "mask_download" not in st.session_state:
            st.session_state.mask_download = nifti_bytes(mask, study["volume"])
        st.download_button(
            "Descargar máscara NIfTI", data=st.session_state.mask_download, file_name="mascara-sacroiliaca.nii.gz",
            mime="application/gzip", on_click="ignore", width="stretch",
        )
        if not mask.any():
            st.warning("El modelo devolvió una máscara vacía. Puedes revisar el volumen original.")

with view:
    if total > 1:
        cut = st.slider("Corte", 1, total, key="slice_number")
    else:
        cut = 1
        st.caption("Corte 1 de 1")
    grey = np.asarray(voxel_data[cut - 1] * 255, dtype=np.uint8)
    frame = grey
    if mode == "Superposición":
        frame = np.repeat(grey[:, :, None], 3, axis=2)
        region = mask[cut - 1].astype(bool)
        frame[region] = (frame[region] * 0.45 + np.array([48, 224, 191]) * 0.55).astype(np.uint8)
    st.image(frame, caption=f"Corte {cut} de {total} · {mode}", width=560)
