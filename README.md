# Segmentación sacroilíaca en RM

Proyecto académico de MINE-4210 · Análisis con Deep Learning. Documenta la anotación asistida con SAM y MedSAM y compara variantes de U-Net 2.5D para segmentar la región anatómica de ambas articulaciones sacroilíacas en RM.

El modelo candidato para la futura aplicación es un **ensamble de nueve U-Net 2.5D con encoder ResNet34 preentrenado en ImageNet**, entrenadas con *data augmentation*. La evaluación interna usa nueve pacientes con validación *leave-one-patient-out*. El Dice 3D medio de los modelos de fold fue **0.747 ± 0.065**. El ensamble sigue pendiente de evaluación externa. [Resultados agregados](resultados/unet_encoder/comparacion_global.csv)

## Contenido

| Archivo o carpeta | Uso |
|---|---|
| [models/](models/README.md) | Pesos del ensamble y especificación de entrada, inferencia y salida |
| [notebooks/](notebooks/) | Anotación con SAM/MedSAM, U-Net desde cero y U-Net con encoder preentrenado |
| [METODOLOGIA.md](METODOLOGIA.md) | Datos, validación, decisiones y resultados |
| [GUIA_CORRECCION.md](GUIA_CORRECCION.md) | Criterio y flujo de corrección manual en 3D Slicer |
| [resultados/unet_encoder/](resultados/unet_encoder/) | Tablas agregadas de desempeño, augmentation y sobreajuste |

## Descargar el proyecto y los pesos

Con [Git LFS](https://git-lfs.com/) instalado, ejecuta:

```bash
git lfs install
git clone https://github.com/Nikolas-1/sacroiliac-mri-segmentation.git
cd sacroiliac-mri-segmentation
git lfs pull
```

Los nueve archivos de pesos tienen unos 841 MiB en conjunto. El repositorio contiene los artefactos para integrar el modelo más adelante. La interfaz de Streamlit queda para una etapa posterior.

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

Para ejecutar los notebooks, instala también `requirements-notebooks.txt`. Ábrelos con el directorio de trabajo en `notebooks/`. El notebook 01 requiere además el repositorio de [MedSAM](https://github.com/bowang-lab/MedSAM) y los pesos originales de SAM y MedSAM.

Las imágenes, máscaras, cajas por corte y predicciones individuales se mantienen fuera de GitHub. La procedencia de los volúmenes está documentada en la metodología y en el [dataset original](https://data.mendeley.com/datasets/425fcppvkn/1).
