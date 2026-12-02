# Segmentación sacroilíaca en RM

Proyecto académico de MINE-4210 · Análisis con Deep Learning. Documenta la anotación asistida con SAM y MedSAM y compara variantes de U-Net 2.5D para segmentar la región anatómica de ambas articulaciones sacroilíacas en RM.

La [aplicación Streamlit](#aplicación-streamlit) usa un **ensamble de nueve U-Net 2.5D con encoder ResNet34 preentrenado en ImageNet**, entrenadas con *data augmentation*. La evaluación interna usa nueve pacientes con validación *leave-one-patient-out*. El Dice 3D medio de los modelos de fold fue **0.747 ± 0.065**. El ensamble sigue pendiente de evaluación externa. [Resultados agregados](resultados/unet_encoder/comparacion_global.csv)

## Contenido

| Archivo o carpeta | Uso |
|---|---|
| [models/](models/README.md) | Pesos del ensamble y especificación de entrada, inferencia y salida |
| [notebooks/](notebooks/) | Anotación con SAM/MedSAM, U-Net desde cero y U-Net con encoder preentrenado, con sus salidas guardadas |
| [METODOLOGIA.md](METODOLOGIA.md) | Datos, validación, decisiones y resultados |
| [resultados/](resultados/) | Figuras y tablas principales para el artículo, organizadas por experimento |
| [docs/](docs/) | [Artículo](docs/articulo.pdf) y [presentación](docs/presentacion.pptx) de la entrega final |
| [app.py](app.py) | Aplicación Streamlit, con `sij_io.py` (lectura y escritura de volúmenes) y `sij_model.py` (inferencia del ensamble) |

## Descargar el proyecto y los pesos

Con [Git LFS](https://git-lfs.com/) instalado, ejecuta:

```bash
git lfs install
git clone https://github.com/Nikolas-1/sacroiliac-mri-segmentation.git
cd sacroiliac-mri-segmentation
git lfs pull
```

Los nueve archivos de pesos tienen unos 841 MiB en conjunto.

## Aplicación Streamlit

Abre el **caso de demostración** para recorrer una máscara precalculada o elige **Segmentar mi estudio**. Carga una serie STIR semicoronal completa y desidentificada como un archivo NIfTI 3D (`.nii` o `.nii.gz`) o como una carpeta de archivos `.dcm`. Tras abrir el estudio, pulsa **Segmentar**. La app muestra el progreso y el tiempo de ejecución.

**Comparar** muestra el mismo corte lado a lado, con y sin máscara. También puedes abrir cada vista por separado y ajustar la opacidad. La gráfica muestra cuánto marcó el modelo en cada corte y permite abrirlo al seleccionar un punto. Puedes descargar la máscara o cargar una anotación manual binaria en NIfTI con la misma geometría para ver la coincidencia del volumen y del corte abierto.

### Preparar y abrir el caso de demostración

Desde la raíz del repositorio y con el entorno instalado:

```powershell
python prepare_demo.py "ruta/a/la/carpeta-dicom" .demo/fsfb
python -m streamlit run app.py
```

El script toma la única serie STIR semicoronal con geometría válida y produce `volume.nii.gz` y `mask.nii.gz` con encabezados nuevos. El visor indica cuándo un resultado está precalculado y cuál es su origen. La carpeta `.demo/` es local. Para alojar el caso FSFB hace falta autorización para ese medio y revisión de posibles identificadores visibles en los píxeles.

### Streamlit Community Cloud

1. En [Streamlit Community Cloud](https://share.streamlit.io/), conecta la cuenta de GitHub que tiene acceso al repositorio y elige **Create app**.
2. Selecciona este repositorio, la rama `main` y el archivo `cloud/streamlit_app.py`. En **Advanced settings**, elige **Python 3.13**. El archivo de dependencias junto a ese punto de entrada instala PyTorch para CPU. Los nueve checkpoints se recuperan mediante Git LFS. [Documentación de despliegue](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
3. Abre el ejemplo preparado y prueba también **Segmentar mi estudio** con un volumen desidentificado. El tiempo depende de los recursos del servidor y del tamaño del estudio.

La copia incluida en `demo/public/` es el volumen SIJ_5 de Daniel Gut, convertido a NIfTI, acompañado de la máscara predicha por el modelo. El volumen y la máscara se incluyen para que el ejemplo pueda abrirse al desplegar la app. [Datos originales](https://data.mendeley.com/datasets/425fcppvkn/1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es)

### Docker local

```powershell
git lfs pull
docker build -t sacroiliac-demo .
$demo = (Resolve-Path .demo).Path
docker run --rm -p 127.0.0.1:8501:8501 --mount "type=bind,source=$demo,target=/var/data/demo,readonly" -e SIJ_PUBLIC_HOST=0 sacroiliac-demo
```

Abre `http://127.0.0.1:8501`. Docker ejecuta la inferencia en CPU. La ejecución local de Streamlit usa CUDA cuando está disponible.

## Entorno

El modelo se entrenó con Python 3.13, PyTorch 2.10 y CUDA 12.8. Para preparar un entorno de inferencia:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Para CUDA 12.8, instala PyTorch y TorchVision desde el índice oficial antes de instalar los demás paquetes.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Para ejecutar los notebooks, instala también `requirements-notebooks.txt`. Abre el kernel desde la raíz del repositorio o desde `notebooks/`. Las rutas se construyen a partir de la raíz del proyecto. Coloca las entradas bajo `data/` y los pesos de anotación bajo `checkpoints/`. El notebook 01 requiere también el repositorio de [MedSAM](https://github.com/bowang-lab/MedSAM).

Las salidas guardadas permiten consultar los resultados de las corridas sin entrenar. Si vas a lanzar una corrida nueva, aparta primero su carpeta de resultados publicada. Para reanudar una corrida existente, necesitas una copia completa de sus artefactos, incluidos los pesos y los volúmenes de predicción.

Las tablas principales son la [comparación de SAM y MedSAM](resultados/anotacion/comparacion_sam_medsam.csv), la [comparación de 80 y 150 épocas desde cero](resultados/unet/comparacion_80_vs_150_epocas.csv) y la [comparación global con ResNet34](resultados/unet_encoder/comparacion_global.csv). Los CSV `metricas.csv` permiten revisar el Dice por paciente y reproducir los contrastes pareados. Las figuras están en las subcarpetas de cada corrida.

Las figuras y salidas que muestran resonancias se basan en el conjunto de Daniel Gut (2022), *Knee and sacroiliac joints MRI scans*, DOI `10.17632/425fcppvkn.1`. Las visualizaciones del proyecto incluyen recortes, ajustes de intensidad y superposiciones de máscaras. [Dataset original](https://data.mendeley.com/datasets/425fcppvkn/1) · [Licencia CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es)
