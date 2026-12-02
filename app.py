from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
import os

import numpy as np
import streamlit as st

from sij_io import (
    MAX_DICOM_FILES,
    MAX_UPLOAD_BYTES,
    dice_by_cut,
    inspect_dicom,
    load_dicom,
    nifti_bytes,
    normalize_volume,
    read_aligned_mask,
    read_nifti,
    remove_frame_artifact,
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
    if mask is not None:
        mask = remove_frame_artifact(mask)
    st.session_state.study = {
        "volume": volume,
        "display": normalize_volume(volume.voxels),
        "title": title,
        "note": note,
        "can_segment": can_segment and len(volume.voxels) > 1,
        "mask": mask,
    }
    st.session_state.slice_number = suggested_slice(volume.voxels, mask)
    st.session_state.pop("correct_orientation", None)
    st.session_state.pop("display_mode", None)
    st.session_state.pop("mask_download", None)
    st.session_state.pop("reference_upload", None)
    st.session_state.upload_open = False


def demo_available(folder):
    return all((folder / name).is_file() for name in ("volume.nii.gz", "mask.nii.gz"))


def load_demo():
    folders = [DEMO_DIR / "public", BASE / "demo" / "public"]
    if SHOW_FSFB:
        folders.insert(0, DEMO_DIR / "fsfb")
    folder = next((candidate for candidate in folders if demo_available(candidate)), None)
    if folder is None:
        raise ValueError("El caso preparado todavía no está disponible. Puedes cargar otro estudio.")
    volume = read_nifti((folder / "volume.nii.gz").read_bytes())
    mask = read_aligned_mask((folder / "mask.nii.gz").read_bytes(), volume)
    fsfb = folder.name == "fsfb"
    title = "Caso de demostración · FSFB" if fsfb else "Ejemplo de demostración · dataset público"
    note = (
        "STIR semicoronal · Predicción precalculada · Caso sin anotaciones de referencia"
        if fsfb else "Predicción precalculada · Ejemplo del conjunto de entrenamiento · Daniel Gut, CC BY 4.0"
    )
    set_study(volume, title, note, False, mask)


def clear_session():
    for key in list(st.session_state):
        del st.session_state[key]


def show_upload():
    st.subheader("Carga la resonancia")
    fmt = st.radio("Formato de entrada", ("Archivo NIfTI", "Carpeta DICOM"), horizontal=True)
    st.caption(
        "Sube un archivo 3D con todos los cortes de la serie STIR semicoronal."
        if fmt == "Archivo NIfTI" else
        "Selecciona la carpeta con los archivos .dcm del estudio. Después podrás elegir la serie STIR semicoronal."
    )
    if not st.checkbox("Confirmo que los archivos están desidentificados y autorizados para esta aplicación."):
        return
    if fmt == "Archivo NIfTI":
        upload = st.file_uploader("Volumen NIfTI 3D", type=["nii", "nii.gz"], key="nifti_upload")
        if st.button("Leer volumen", disabled=upload is None, width="stretch"):
            try:
                if upload.size > MAX_UPLOAD_BYTES:
                    raise ValueError("El archivo supera 200 MiB.")
                with st.spinner("Leyendo volumen NIfTI…", show_time=True):
                    volume = read_nifti(upload.getvalue())
                set_study(volume, "Volumen NIfTI", "Estudio cargado", True)
                st.rerun()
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
            with st.spinner("Leyendo encabezados DICOM…", show_time=True), temporary_dicom(uploads, indices) as paths:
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
            st.caption("La serie STIR semicoronal es la indicada para segmentar.")
        elif series.error:
            st.warning(series.error)
        else:
            st.caption("Disponible para revisión. Para segmentar, elige una serie STIR semicoronal.")
        if st.button("Abrir serie", disabled=bool(series.error), width="stretch"):
            try:
                indices = [int(path.stem) for path in series.files]
                with st.spinner("Reconstruyendo la serie…", show_time=True), temporary_dicom(uploads, indices) as paths:
                    volume = load_dicom(paths)
                set_study(volume, labels[choice], "Estudio cargado", series.recommended)
                st.rerun()
            except ValueError as error:
                st.error(str(error))


def make_prediction(study):
    start = perf_counter()
    status = st.status("Preparando el modelo…", expanded=True)
    bar = status.progress(0, text="Verificando los pesos entrenados")

    def update_progress(done, total):
        bar.progress(0.95 * done / total, text=f"Modelo {done} de {total} · {perf_counter() - start:.0f} s")

    lock = inference_lock()
    if not lock.acquire(blocking=False):
        status.empty()
        st.info("El servidor está procesando otro estudio. Intenta de nuevo en unos segundos.")
        return
    try:
        from sij_model import segment

        models, device = get_models()
        status.update(label="Ejecutando modelo…")
        bar.progress(0, text=f"Modelo 1 de {len(models)} en curso")
        raw_mask = segment(study["display"], models, device, progress=update_progress)
        status.update(label="Preparando resultado…")
        mask = remove_frame_artifact(raw_mask)
        study["mask"] = mask
        study["elapsed"] = perf_counter() - start
        st.session_state.slice_number = suggested_slice(study["display"], mask)
        bar.progress(1.0, text="Máscara lista para revisar")
        status.update(label="Segmentación lista", state="complete", expanded=False)
    except ValueError as error:
        status.update(label="La segmentación se interrumpió", state="error", expanded=False)
        st.error(str(error))
    except (OSError, RuntimeError):
        status.update(label="La segmentación se interrumpió", state="error", expanded=False)
        st.error("La segmentación se interrumpió. Puedes seguir revisando la resonancia e intentarlo de nuevo.")
    finally:
        lock.release()


def show_case_quality(study, cut):
    st.subheader("Evaluación del estudio")
    with st.expander("Comparar con una máscara de referencia"):
        st.caption("Sube una anotación manual desidentificada en NIfTI binario del mismo estudio y con la misma geometría.")
        reference = st.file_uploader(
            "Máscara de referencia", type=["nii", "nii.gz"], key="reference_upload",
            on_change=lambda: study.pop("dice", None),
        )
        if st.button("Calcular Dice", disabled=reference is None):
            try:
                if reference.size > MAX_UPLOAD_BYTES:
                    raise ValueError("La máscara supera 200 MiB.")
                with st.spinner("Comparando máscaras…"):
                    aligned = read_aligned_mask(reference.getvalue(), study["volume"])
                    study["dice"] = dice_by_cut(study["mask"], aligned)
            except ValueError as error:
                st.error(str(error))
    if "dice" not in study:
        st.info("Segmentación sin referencia manual. Puedes revisar la predicción y su extensión. El Dice requiere una anotación del mismo estudio.")
        return
    volume_dice, per_cut = study["dice"]
    cut_dice = per_cut[cut - 1]
    st.metric("Dice del volumen", "—" if np.isnan(volume_dice) else f"{volume_dice:.3f}")
    st.metric(f"Dice del corte {cut}", "—" if np.isnan(cut_dice) else f"{cut_dice:.3f}")
    st.caption("El Dice mide el solapamiento desde 0 (ninguno) hasta 1 (total). Se muestra «—» cuando ambas máscaras están vacías.")


def show_area_profile(areas, volume, cut):
    unit = "mm²" if volume.units == "mm" else "píxeles"
    scale = np.linalg.norm(np.cross(volume.affine[:3, 0], volume.affine[:3, 1])) if unit == "mm²" else 1
    st.subheader("Área segmentada por corte")
    st.caption(f"{np.count_nonzero(areas)} de {len(areas)} cortes con predicción. El punto oscuro identifica el corte abierto.")
    axes = {
        "x": {"field": "corte", "type": "quantitative", "title": "Corte", "axis": {"format": "d", "tickMinStep": 1}},
        "y": {"field": "area", "type": "quantitative", "title": f"Área ({unit})"},
        "tooltip": [
            {"field": "corte", "type": "quantitative", "title": "Corte"},
            {"field": "area", "type": "quantitative", "title": f"Área ({unit})", "format": ".1f"},
        ],
    }
    st.vega_lite_chart(spec={
        "data": {"values": [{"corte": i, "area": float(area * scale)} for i, area in enumerate(areas, 1)]},
        "height": 190,
        "encoding": axes,
        "layer": [
            {"mark": {"type": "line", "point": True, "color": "#00786A"}},
            {"transform": [{"filter": {"field": "corte", "equal": cut}}],
             "mark": {"type": "point", "filled": True, "size": 100, "color": "#142C27"}},
        ],
    }, width="stretch")

st.title("Segmentación sacroilíaca")
st.caption("Visor académico de resonancia magnética")
st.write("El modelo marca las articulaciones sacroilíacas en una serie STIR semicoronal y genera una máscara que puedes revisar y descargar.")

demo_action, upload_action, reset_action = st.columns(3)
with demo_action:
    if st.button("Abrir caso de demostración", type="primary", width="stretch"):
        try:
            with st.spinner("Abriendo el caso preparado…", show_time=True):
                load_demo()
        except (OSError, ValueError):
            st.error("El caso preparado no está disponible o sus archivos no coinciden. Puedes cargar otro estudio.")
with upload_action:
    if st.button("Segmentar mi estudio", width="stretch"):
        st.session_state.upload_open = True
with reset_action:
    if st.session_state.get("study"):
        st.button("Limpiar sesión", on_click=clear_session, width="stretch")

study = st.session_state.get("study")
with st.expander("Cómo usar la aplicación", expanded=study is None):
    st.markdown(
        "1. **Elige un estudio.** El caso de demostración abre una predicción ya preparada. Para analizar un caso nuevo, usa una copia desidentificada.\n"
        "2. **Carga una serie STIR semicoronal completa.** Usa un solo archivo NIfTI 3D (`.nii` o `.nii.gz`) o selecciona la carpeta con los cortes DICOM (`.dcm`). Si hay varias series, elige la STIR semicoronal.\n"
        "3. **Pulsa Segmentar.** En una prueba local en CPU, un estudio de 23 cortes tardó cerca de 1 min 40 s. El tiempo depende del estudio y del equipo. La app muestra el avance y el tiempo de tu resultado.\n"
        "4. **Revisa la máscara.** Recorre los cortes, compara con la RM original y descarga el NIfTI. Si tienes una anotación del mismo estudio, puedes calcular el Dice."
    )
if st.session_state.get("upload_open"):
    with st.container(border=True):
        show_upload()
if study is None:
    st.stop()

st.subheader(study["title"])
st.caption(study["note"])
if study["can_segment"] and study["mask"] is None:
    confirmed = True
    if study["title"] == "Volumen NIfTI":
        confirmed = st.checkbox(
            "El volumen es STIR semicoronal y los cortes están en el tercer eje.", key="correct_orientation"
        )
    if st.button("Segmentar", type="primary", disabled=not confirmed):
        make_prediction(study)
elif study["mask"] is None and len(study["display"]) < 2:
    st.warning("Carga la serie completa. El modelo usa cortes vecinos para segmentar.")
elif study["mask"] is None:
    st.info("Para segmentar este estudio, abre la serie STIR semicoronal.")
if "elapsed" in study:
    st.caption(f"Tiempo de segmentación · {study['elapsed']:.1f} s")

mask = study["mask"]
voxel_data = study["display"]
total, height, width = voxel_data.shape
metadata = f"{total} cortes · {width} × {height} píxeles"
view, controls = st.columns([3, 1], gap="large")
with controls:
    st.markdown("**Vista**")
    if mask is not None:
        mode = st.radio(
            "Vista de la resonancia", ("RM con máscara", "RM original"),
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
    if mode == "RM con máscara":
        frame = np.repeat(grey[:, :, None], 3, axis=2)
        region = mask[cut - 1].astype(bool)
        frame[region] = (frame[region] * 0.45 + np.array([48, 224, 191]) * 0.55).astype(np.uint8)
    st.image(frame, caption=f"Corte {cut} de {total} · {mode}", width=560)
    if mask is not None and not mask[cut - 1].any():
        st.caption("Sin predicción en este corte")

if mask is not None:
    with controls:
        show_case_quality(study, cut)
    with view:
        show_area_profile(np.count_nonzero(mask, axis=(1, 2)), study["volume"], cut)
