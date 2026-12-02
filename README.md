# Segmentación sacroilíaca en RM

Proyecto académico de MINE-4210 · Análisis con Deep Learning. Documenta la anotación asistida con SAM y MedSAM y compara variantes de U-Net 2.5D para segmentar la región anatómica de ambas articulaciones sacroilíacas en RM.

El modelo candidato para la futura aplicación es un **ensamble de nueve U-Net 2.5D con encoder ResNet34 preentrenado en ImageNet**, entrenadas con *data augmentation*. La evaluación interna usa nueve pacientes con validación *leave-one-patient-out*. El Dice 3D medio de los modelos de fold fue **0.747 ± 0.065**. El ensamble sigue pendiente de evaluación externa. [Resultados agregados](resultados/unet_encoder/comparacion_global.csv)

## Contenido

| Archivo o carpeta | Uso |
|---|---|
| [models/](models/README.md) | Pesos del ensamble y especificación de entrada, inferencia y salida |
| [notebooks/](notebooks/) | Anotación con SAM/MedSAM, U-Net desde cero y U-Net con encoder preentrenado, con sus salidas guardadas |
| [METODOLOGIA.md](METODOLOGIA.md) | Datos, validación, decisiones y resultados |
| [resultados/](resultados/) | Figuras y tablas principales para el artículo, organizadas por experimento |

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

Carga un volumen NIfTI o una carpeta DICOM desidentificada. Para DICOM, revisa las series y abre la STIR semicoronal. Con **Segmentar** se genera una máscara binaria que puedes revisar corte a corte y descargar en NIfTI. La aplicación también abre un caso preparado con su máscara ya calculada.

### Preparar y abrir el caso de demostración

Desde la raíz del repositorio y con el entorno instalado:

```powershell
python prepare_demo.py "ruta/a/la/carpeta-dicom" .demo/fsfb
python -m streamlit run app.py
```

El script toma la única serie STIR semicoronal con geometría válida y produce `volume.nii.gz` y `mask.nii.gz` con encabezados nuevos. Para preparar el respaldo público, usa un volumen del dataset de Daniel Gut como entrada y `.demo/public` como destino. El visor indica cuándo un resultado está precalculado y cuál es su origen. Para mostrar el caso FSFB mediante el enlace en línea, hace falta autorización para ese medio y revisión de nombres u otros identificadores visibles en los píxeles.

### Docker y Render

```powershell
git lfs pull
docker build -t sacroiliac-demo .
$demo = (Resolve-Path .demo).Path
docker run --rm -p 127.0.0.1:8501:8501 --mount "type=bind,source=$demo,target=/var/data/demo,readonly" -e SIJ_PUBLIC_HOST=0 sacroiliac-demo
```

Abre `http://127.0.0.1:8501`. Docker ejecuta la inferencia en CPU. La ejecución local de Streamlit usa CUDA cuando está disponible.

En GitHub, ejecuta el workflow **Docker de la demostración**. Publica una imagen privada en `ghcr.io/nikolas-1/sacroiliac-mri-segmentation:demo`. Crea un Web Service **Existing Image** en Render con credenciales de lectura de GHCR, el plan inicial de 2 CPU y 4 GB, y la comprobación de salud `/_stcore/health`. Monta un disco persistente en `/var/data/demo`, concede acceso de lectura al usuario del contenedor y transfiere el par preparado a `public/` o `fsfb/` dentro del disco. Activa `SIJ_FSFB_AUTHORIZED=1` solo para la copia FSFB aprobada para ese enlace. Si falta esa configuración, el visor en línea usa `public/`. Las cargas de los visitantes usan almacenamiento temporal del contenedor y no se guardan en el disco de la demo.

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
