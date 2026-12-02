# Metodología y registro de decisiones

Proyecto: Segmentación de la articulación sacroilíaca en RM mediante anotación asistida y redes convolucionales.
MINE-4210 Análisis con Deep Learning, 2026-20.

Este documento registra **qué se hace, cómo y por qué**. Cada decisión lleva fecha, estado y justificación,
para poder trasladarla al informe final.

Estados: ✅ decidida · ⏳ pendiente · 🔄 corrige algo de la propuesta

---

## 1. Objetivo y alcance

- **Qué se segmenta:** la **región anatómica** de la articulación sacroilíaca (izquierda y derecha), no la patología.
  El enunciado del curso lo establece: *"El proyecto se concentra en la segmentación de la estructura anatómica
  y no en la detección directa de sacroileítis; la región segmentada puede servir como insumo para análisis
  diagnósticos posteriores."*
- **Pregunta metodológica central:** ¿qué tanto reduce la anotación asistida el trabajo manual, y el ajuste fino
  médico (MedSAM) mejora sobre el modelo base (SAM)?
- **Segmentación automática.** ¿Qué desempeño logra una U-Net 2.5D sin cajas y qué cambia al pasar de la U-Net
  entrenada desde cero a una variante con encoder ResNet34 preentrenado, con y sin augmentation?
- **Fuera de alcance:** detección o segmentación de lesiones (edema, erosión, metaplasia grasa).

## 2. Datos

| Atributo | Valor | Fuente |
|---|---|---|
| Dataset | "Knee and sacroiliac joints MRI scans", Gut (2022), Mendeley Data, DOI 10.17632/425fcppvkn.1 | Mendeley |
| Pacientes | 9 (`SIJ_1` … `SIJ_9`), todos con sacroileítis en el curso de espondiloartritis axial | Mendeley |
| Cortes | 18–24 por paciente, **181 en total**, 400×400 px | Nombres de archivo y tamaños, verificado en notebook 01 §1 |
| Formato | `.raw`, **big-endian, int16**, sin encabezado | Mendeley + verificación visual (notebook 01 §2) |
| Nombre de archivo | `SIJ_<paciente>_<ancho>_<alto>_<cortes>_<bytes por píxel>_.raw` | Mendeley |
| Plano | **Semicoronal (coronal oblicuo)**, paralelo al eje largo del sacro | Inspección visual de mosaicos |
| Secuencia | Aparenta ser STIR (grasa oscura, líquido brillante) | Inspección visual; no hay metadatos que lo confirmen |
| Orden de cortes | Corte 0 = anterior (asas intestinales) → último = posterior (canal espinal) | Inspección visual |
| Intensidad | SIJ_1: 0–557 (unidades arbitrarias de RM, no comparables entre pacientes) | Notebook 01 §2 |
| Máscaras de referencia | Ninguna | Mendeley |
| Cortes con articulación | 56 de 181 (31 %); 5–7 por paciente y lado. Lado A: 56 cortes, lado B: 55 | Cajas trazadas (notebook 01 §3) |

### Correcciones a la propuesta 🔄

| # | Propuesta dice | Lo correcto | Evidencia |
|---|---|---|---|
| C1 | "cortes axiales" | **Cortes semicoronales** | Mosaicos: sacro de frente con forámenes, ilíacos a los lados |
| C2 | "valores de intensidad observados entre −32768 y 32521" | **0 a ~560** (SIJ_1: 0–557) | El rango de la propuesta proviene de leer los bytes en orden little-endian; el dataset es big-endian |

## 3. Pipeline

```
.raw ──► lectura big-endian ──► NIfTI ──► cajas (por corte y por lado)
                                              │
                         ┌────────────────────┴────────────────────┐
                         ▼                                         ▼
                   SAM ViT-B (baseline)                     MedSAM ViT-B
                         │                                         │
                         └──────────► máscaras crudas ◄────────────┘
                                          │
                               corrección manual (3D Slicer)
                                          │
                       ┌──────────────────┴──────────────────┐
                       ▼                                     ▼
          Cuantificación de la corrección          U-Net 2.5D, leave-one-patient-out
          (Dice SAM/MedSAM vs referencia)          ├─ MONAI desde cero (80 y 150 épocas)
                                                  └─ ResNet34 preentrenado (150 épocas)
                                                     Dice 3D, HD95 en px y falsos positivos
```

| Etapa | Implementación | Estado |
|---|---|---|
| Lectura y verificación | `notebooks/01_medsam_anotacion.ipynb` §1–2 | ✅ hecho |
| Exportación a NIfTI | Notebook 01 §2 | ✅ hecho |
| Cajas | Notebook 01 §3 | ✅ 9 pacientes, una caja por articulación visible en cada corte |
| Inferencia SAM y MedSAM | Notebook 01 §4 | ✅ 9 pacientes |
| Corrección manual | 3D Slicer, Segment Editor (notebook 01 §5) | ✅ 9 pacientes con máscaras corregidas y referencia desde cero para SIJ_5 |
| Cuantificación de la corrección | Notebook 01 §6 | ✅ comparación contra la referencia corregida y la referencia desde cero de SIJ_5 |
| U-Net 2.5D desde cero con LOPO anidado | `notebooks/02_unet_25d.ipynb` y `notebooks/02_unet_25d_largo.ipynb` | ✅ 80 y 150 épocas, 9 folds por variante, con y sin augmentation (D21) |
| U-Net 2.5D con encoder preentrenado | `notebooks/03_unet_encoder_preentrenado.ipynb` | ✅ 150 épocas, 9 folds por variante, con y sin augmentation (D22–D23) |
| Despliegue | Aplicación Streamlit (`app.py`) | ✅ visor, demo precalculada, Community Cloud y Docker (D20) |

## 4. Decisiones

### D1 · Tipo de dato: big-endian int16 ✅
- **Decisión:** leer los `.raw` como `>i2`.
- **Por qué:** la descripción del dataset en Mendeley indica big-endian y 16 bits por píxel; la verificación
  visual del corte central de SIJ_1 con las cuatro interpretaciones (`<i2`, `>i2`, `<u2`, `>u2`) muestra
  anatomía reconocible solo con orden big-endian.

### D2 · Segmentar la región anatómica, no la lesión ✅
- **Decisión:** la máscara representa la articulación sacroilíaca, no la sacroileítis.
- **Por qué:** lo establece el enunciado del curso. Además, segmentar lesiones requeriría criterio radiológico
  experto que el equipo no tiene, y las lesiones pequeñas y variables son el escenario donde SAM y MedSAM se degradan.

### D3 · Extensión de la región articular: espacio articular + corticales ✅ (2026-11-28)
- **Decisión:** la máscara de cada articulación incluye el **espacio articular** (franja gris intermedia, cartílago)
  y las **dos corticales** que lo delimitan (las líneas oscuras del lado sacro y del lado ilíaco).
  El borde de la máscara es el **borde externo de cada cortical**, donde la línea oscura pasa al gris de la médula ósea.
- **Se anota en:** los cortes semicoronales donde son visibles ambas corticales y el espacio entre ellas.
- **Opciones evaluadas:**

| | A. Solo espacio articular | B. Espacio + corticales + franja de médula | **C. Espacio + corticales (elegida)** |
|---|---|---|---|
| Borde de la máscara | Borde interno de las corticales | Distancia arbitraria dentro de la médula, sin borde visible | **Borde externo de las corticales: cambio de intensidad visible** |
| Reproducibilidad entre anotadores | Media | Baja | **Alta** |
| Grosor | Muy delgado | Ancho | Intermedio (≈ el doble de A) |
| Sensibilidad del Dice a errores de 1–2 px | Muy alta | Baja | Media |
| Definición anatómica | Espacio articular | Convención propia | **Superficies articulares corticales y el espacio entre ellas** |

- **Por qué C:** sus límites corresponden a bordes visibles en la imagen, lo que hace la anotación consistente entre
  los miembros del equipo y fácil de justificar anatómicamente. Es más gruesa que A, lo que reduce la inestabilidad del Dice.
- **Qué se excluye:** la médula ósea subcondral detrás de la cortical, donde aparece el edema de la sacroileítis.
  No afecta el objetivo (segmentar la anatomía). Si un análisis posterior necesita una región tipo B, se obtiene
  **dilatando la máscara C** un número fijo de píxeles en código, sin volver a anotar.
- **Riesgo a medir:** sigue siendo una estructura delgada; SAM/MedSAM pueden segmentar hueso completo en lugar de la
  articulación. Se evaluará primero en SIJ_1 y la diferencia se cuantifica como corrección requerida (D10).
- **Regla adicional:** se anota la región **independientemente de su intensidad de señal** (edema, erosión), para no
  depender de identificar patología.
- **Reglas de anotación por corte** (definidas durante el trazado de cajas):
  - Solo se anota la **porción cartilaginosa** de la articulación. La porción ligamentosa posterior (tejido estriado
    entre sacro e ilíaco) no se anota.
  - **Primer corte (límite anterior):** el primero en que el hueso del sacro llega al ilíaco y forma la línea articular
    con hueso a ambos lados. Antes, del lado medial de la línea del ilíaco hay tejido blando (vasos, intestino, raíces).
  - **Último corte (límite posterior):** el último en que las raíces nerviosas salen **hacia los lados** (forámenes sacros).
    Se excluye desde el corte en que las raíces **bajan pegadas al canal central**, que aparece como franja brillante vertical continua.
  - **Ante la duda, se excluye** y se toma el corte más claro.
  - El tamaño no decide: en los cortes de los extremos la articulación es más corta y se anota igual, ajustando la caja a ese tramo.
  - Si las dos corticales no se distinguen y se ven como **una sola línea oscura** entre sacro e ilíaco, se anota esa línea completa.
  - Si el espacio está **irregular o con contenido brillante** entre corticales enfrentadas (probables erosiones o inflamación),
    se anota siguiendo sus curvas. Si el espacio es mucho más ancho y estriado, es ligamento y no se anota.
  - La **médula ósea brillante** alrededor de la línea (probable edema) no entra en la máscara.
  - Cada lado tiene su propio rango de cortes; pueden diferir en uno o dos cortes por rotación de la pelvis.
- **Pendiente para el informe:** revisar qué región segmentaron Zhang et al. [7] y Lin et al. [9] para discutir la
  comparabilidad de sus Dice (0.78–0.82) con los nuestros.

### D4 · Dos regiones por corte (lado A y lado B) ✅
- **Decisión:** una caja y una etiqueta por articulación: `1` = lado A (izquierda de la imagen), `2` = lado B (derecha de la imagen).
  Para la U-Net se binariza (ambos lados = 1).
- **Por qué:** cada articulación es un objeto separado; una caja que abarque ambas incluiría el sacro completo
  y SAM/MedSAM segmentarían el objeto dominante, no las articulaciones. Conservar el lado permite reportar Dice por lado.
- **Nota:** "izquierda/derecha de la imagen" no se mapea a lateralidad anatómica, porque los `.raw` no traen orientación.

### D5 · Una caja por corte y por lado ✅ (revisada 2026-11-28)
- **Decisión inicial:** cajas en cortes clave (primero, intermedio, último) con interpolación lineal entre ellos.
- **Decisión final:** una caja dibujada a mano en **cada corte** con articulación, por lado. La interpolación queda
  disponible en el código pero no se usó.
- **Por qué cambió:** cada articulación aparece en solo 5–7 cortes, así que dibujar todas las cajas cuesta poco
  (unas 111 en total) y cada caja queda ajustada a la forma de la articulación en su corte.
- **Criterio de la caja:** cubre todo el tramo de la articulación en ese corte con un margen de 5–10 px, sin incluir
  el borde externo del ilíaco ni estructuras centrales. Cajas grandes hacen que SAM/MedSAM segmenten el hueso completo.

### D6 · SAM como baseline de MedSAM ✅
- **Decisión:** correr SAM ViT-B (`sam_vit_b_01ec64.pth`) y MedSAM ViT-B (`medsam_vit_b.pth`) sobre los mismos cortes.
- **Por qué:** permite medir el aporte del ajuste fino médico. Ambos comparten arquitectura (encoder ViT-B,
  encoder de prompts, decoder de máscara), por lo que la única diferencia son los pesos.

### D7 · Condiciones de comparación justa entre SAM y MedSAM ✅
- **Misma entrada:** recorte a percentiles 0.5–99.5 **del volumen**, reescalado a [0, 255], 3 canales por replicación, resize a 1024×1024.
- **Mismas cajas:** las de D5.
- **Normalización nativa de cada modelo:** SAM usa media y desviación de ImageNet (`model.preprocess`, como `SamPredictor`);
  MedSAM usa min-max a [0, 1] (como `MedSAM_Inference.py`). Usar el preprocesamiento de MedSAM en SAM lo penalizaría artificialmente.
- **Salida:** `multimask_output=False` en ambos, umbral 0.5 sobre la sigmoide, interpolación bilineal a 400×400.

### D8 · Percentiles por volumen, no por corte ✅
- **Decisión:** los percentiles 0.5 y 99.5 se calculan sobre todo el volumen del paciente.
- **Por qué:** mantiene consistente la intensidad entre cortes del mismo paciente, lo que importa también para la U-Net 2.5D, que mezcla cortes vecinos.

### D9 · Control del sesgo de la referencia ✅
- **Problema:** si la corrección parte de la máscara de un modelo, la referencia final se parece a ese modelo
  y la comparación lo favorece.
- **Decisión:** (1) corregir partiendo de la máscara del modelo que mejor resulte; (2) anotar **1–2 pacientes desde cero**,
  sin cargar ninguna máscara, como referencia ciega; (3) reportar ambos modelos contra ambas referencias.
- **A reportar:** el sesgo, como limitación explícita.
- **Ejecución:** SIJ_5 fue anotada desde cero y luego corregida a partir de MedSAM por el mismo anotador. La corrección se
  hizo poco después de la anotación ciega, con conocimiento previo de ella: esto puede acercar la versión corregida a la
  desde cero y **subestimar** el sesgo de anclaje. Se declara como limitación.

### D10 · Métricas de la anotación asistida ✅ (revisada 2026-11-29)
Por modelo (SAM, MedSAM) y paciente, contra cada referencia (corregida y desde cero):
- **Dice:** similitud entre la máscara del modelo y la referencia (métrica principal).
- **% borrado:** fracción de la máscara del modelo que no pertenece a la referencia (exceso, sobre-segmentación).
- **% dibujado:** fracción de la referencia que el modelo no encontró (faltante, sub-segmentación).

El Dice cuantifica cuánto difieren; las dos fracciones descomponen la corrección en exceso y faltante.
Se reporta media ± desviación estándar entre pacientes. Para los pacientes con ambas referencias se reporta además
el Dice entre la versión corregida y la desde cero (sesgo de anclaje, D9).

- **Descartadas por redundantes o poco informativas:** Dice por lado, diferencia relativa de área y métricas por corte.
  El "% de cortes modificados" se eliminó porque cualquier diferencia de un píxel cuenta y daba 100 % en todos los casos.
- **Tiempo de corrección:** se registra (`data/tiempos_correccion.csv`) solo como dato descriptivo del esfuerzo.
  No se cruza con las métricas ni se usa para concluir sobre ahorro de trabajo, porque depende del anotador, del orden
  de los pacientes (efecto de aprendizaje) y de la calidad de la máscara de partida.

### D11 · Herramienta de corrección: 3D Slicer ✅
- **Por qué:** gratuito, lee y escribe NIfTI, y su Segment Editor tiene pincel, borrador, tijeras y suavizado.
- **Geometría:** los `.raw` no traen espaciado ni orientación; se usa matriz afín identidad, compartida por imagen y máscaras.

### D12 · U-Net 2.5D desde cero ✅ (implementada en `notebooks/02_unet_25d.ipynb`)
- **Entrada:** corte central más un vecino a cada lado (3 canales); en los bordes se repite el corte extremo.
  Normalización por volumen a [0, 1] con percentiles 0.5–99.5 (D8). Imagen completa 400×400.
- **Etiqueta:** máscara corregida binarizada (lado A ∪ lado B). Para SIJ_5 se usa la versión corregida.
- **Modelo:** `monai.networks.nets.UNet` 2D, canales (32, 64, 128, 256, 512), 2 unidades residuales por nivel.
- **Entrenamiento inicial.** Pérdida Dice + entropía cruzada, Adam (lr 1e-3, weight decay 1e-5), lote 8, 80 épocas
  y precisión mixta en GPU. El muestreo balanceado hace que aproximadamente el 50 % de los cortes de cada época
  contenga articulación (D14). Los ajustes de las etapas siguientes están documentados en D21 y D22.
- **Métricas (volumen completo del paciente de prueba):** Dice 3D (principal), Dice por lado (mitades izquierda y
  derecha de la imagen), HD95 2D promedio en píxeles (no hay espaciado físico), diferencia relativa de área
  (100 · (píxeles predichos − píxeles de referencia) / píxeles de referencia; positiva = sobre-segmentación,
  negativa = sub-segmentación) y número de cortes sin articulación con falsos positivos. Se reporta media ± desviación
  estándar entre los 9 folds. El HD95 se calcula solo en cortes con píxeles positivos en ambas máscaras. Los folds
  sin cortes que cumplan esa condición quedan sin HD95, aunque sí cuentan para el Dice.
- **Sobreajuste:** en cada fold se calcula también el Dice medio de los 7 pacientes de entrenamiento con el modelo de la
  mejor época. La brecha entre ambos Dice describe cuánto disminuye el desempeño al pasar de entrenamiento a prueba.
- **Análisis de errores:** se guardan métricas por corte (área de referencia y predicha, Dice) con su posición en el
  rango anotado: *extremo* (primer o último corte con articulación), *central* o *fuera* (sin articulación).
- **Reproducibilidad:** semilla por fold; cada experimento guarda su configuración y las versiones de Python, PyTorch,
  MONAI y la GPU usada. Dependencias base en `requirements.txt` y entorno del encoder en D13.

### D13 · Entorno de cómputo ✅
- Anotación e inferencia SAM/MedSAM: CPU local (Windows, Python 3.14, PyTorch 2.15 CPU).
  Entorno virtual fuera de OneDrive (`sacro-venv`) para evitar conflictos de sincronización.
- La corrida inicial de 80 épocas se realizó en Google Colab con GPU Tesla T4. Los resultados se archivaron en
  `resultados/unet/primera_corrida_80ep/` al pasar a la corrida larga.
- La corrida larga se retomó desde Drive en Windows con el entorno `.venv-unet-25d` y el kernel
  **Python (U-Net 2.5D largo)**. El notebook 03 se ejecutó en ese mismo entorno con una NVIDIA GeForce RTX 3060
  Laptop GPU, Python 3.13.14, PyTorch 2.10.0+cu128, MONAI 1.6.2, NumPy 2.5.5 y
  `segmentation-models-pytorch==0.6.0`. Las versiones y opciones efectivas de cada variante están en su `config.json`.
- En ejecución local, los notebooks buscan los datos y resultados un nivel por encima de `notebooks/`.
  La reanudación se hace por fold terminado. Un fold interrumpido puede rehacerse desde la primera época.

### D14 · Cortes sin articulación como negativos ✅
- **Decisión:** la U-Net se entrena y evalúa con **todos** los cortes de cada volumen; los cortes sin articulación
  llevan máscara vacía.
- **Por qué:** solo ~31 % de los cortes contiene articulación. Si se entrena solo con cortes positivos, el modelo
  segmentaría algo en todos los cortes de un paciente nuevo. La evaluación se hace sobre el volumen completo.
- **Consecuencia:** fuerte desbalance de clases (pocos cortes positivos y, dentro de ellos, pocos píxeles), lo que
  justifica una pérdida Dice + entropía cruzada.

### D15 · Validación: leave-one-patient-out anidado ✅
- **Decisión.** Nueve folds externos, con el paciente *k* para prueba, el *k+1* (cíclico) para validación y los
  siete restantes para entrenamiento. El Dice 3D de validación elige el checkpoint. En el notebook 03 también
  desempata entre intentos si ninguno supera el criterio de entrenamiento (D22). Se evalúa al paciente de
  prueba una vez por fold y variante, con el modelo elegido.
- **Por qué LOGO y no Group K-Fold:** con 9 pacientes, cualquier *k* < 9 reduce los pacientes de entrenamiento por fold;
  LOGO usa el máximo (8, de los cuales 7 entrenan y 1 valida) y evalúa cada paciente exactamente una vez.
- **Por qué no estratificado:** todos los pacientes tienen ambas clases en proporciones similares (~31 % de cortes
  positivos), así que no hay nada que balancear entre folds.
- **División por paciente, nunca por corte:** con entrada 2.5D, cortes vecinos comparten información; mezclarlos
  entre entrenamiento y prueba inflaría el Dice.
- **Por qué anidado:** elegir la época con el paciente de prueba haría optimista la estimación. Un LOGO interno
  completo (72 entrenamientos) no es viable en el plazo; un paciente de validación por fold es el compromiso.
- **Limitación:** con 9 pacientes de un solo centro, el resultado estima el desempeño en pacientes similares,
  no la generalización a otros equipos o protocolos.

### D16 · Experimento: valor de la data augmentation ✅
- **Diseño.** En cada etapa se comparan dos variantes con los mismos folds, semillas base, muestreo,
  arquitectura y épocas, una sin augmentation y otra con augmentation. En la corrida con encoder se aplicó la
  misma regla de reintento a ambas variantes y los 18 folds completaron un solo intento.
- **Augmentation:** rotación ±10° y escala ±10 % (prob. 0.7), espejo horizontal (0.5; intercambia los lados, que se
  segmentan como una sola clase), escala de intensidad ±15 % (0.5), desplazamiento de intensidad ±0.05 (0.5) y
  ruido gaussiano σ = 0.02 (0.3). Transformaciones moderadas para no producir anatomía implausible.
- **Análisis.** Comparación pareada por paciente mediante diferencia media con IC 95 % bootstrap y prueba de
  Wilcoxon de rangos con signo. Con nueve pacientes los intervalos y p-valores son exploratorios. Se complementan
  con los resultados por paciente y con las curvas de pérdida de entrenamiento y Dice de validación. Los resultados
  de la variante con encoder se documentan en D23.

### D18 · Hiperparámetros fijados a priori, sin búsqueda ✅
- **Decisión.** Los hiperparámetros de cada etapa se fijaron antes de iniciar esa corrida. Los cambios de 80 a
  150 épocas y de U-Net MONAI a U-Net con ResNet34 fueron decisiones sucesivas a partir de los fallos de
  entrenamiento observados en la etapa anterior (D21–D22). No se hizo una búsqueda sistemática de hiperparámetros.
- **Por qué:**
  - El enunciado no pide optimizar el modelo; pide evaluar su desempeño y **estabilidad** con una validación por paciente
    apropiada para muestras pequeñas, y analizar el sobreajuste.
  - Con 9 pacientes, una búsqueda solo sería válida anidada (selección con el paciente de validación de cada fold),
    a un costo de 9 entrenamientos por configuración, y elegiría entre configuraciones con un único paciente de
    validación por fold, lo que tiende a sobreajustar la selección a ese paciente.
- **Selección dentro del fold.** Se usa el paciente de validación para elegir la mejor época y, cuando corresponde,
  el intento de respaldo (D15, D22). El notebook permite repetir el experimento con augmentation con dos semillas
  adicionales. Esa repetición quedó desactivada en las corridas reportadas.

### D19 · Modelo final: ensamble con augmentation, decidido a priori ✅
- **Decisión:** el modelo que se usa fuera de la validación (aplicación y eventual cohorte de la FSFB) es el **ensamble de
  los 9 modelos de fold de la configuración con augmentation**: se promedian sus probabilidades y se aplica el umbral 0.5.
- **Decidido antes de ver resultados:** elegir la configuración por su Dice de prueba sería seleccionar con los datos
  de evaluación. La augmentation se elige por el tamaño muestral (regularización esperada), no por el resultado;
  el experimento sin augmentation se reporta como comparación (D16), no como candidato.
- **Por qué ensamble y no reentrenar con los 9 pacientes:** reentrenar exigiría fijar una época sin paciente de
  validación; el ensamble reutiliza modelos ya validados y reduce la varianza entre entrenamientos.
- **Estado tras las corridas.** Se conserva la regla del ensamble. La U-Net con encoder preentrenado y
  augmentation es la candidata para la siguiente etapa. El desempeño reportado en D23 corresponde a los
  modelos individuales de cada fold. El ensamble queda pendiente de evaluación en una cohorte independiente.

### D20 · Despliegue ✅ (2026-12-01)
- **Decisión.** Aplicación Streamlit (`app.py`) que usa el ensamble de D19: promedia las probabilidades de los nueve
  modelos ResNet34 con augmentation y umbraliza en 0.5. La lectura y escritura de volúmenes está en `sij_io.py` y la
  inferencia en `sij_model.py`.
- **Entrada.** Volumen NIfTI 3D o carpeta DICOM. Con DICOM, la app agrupa las series, ordena los cortes por su posición,
  verifica la geometría y propone la serie STIR semicoronal. Solo acepta estudios que el usuario declara desidentificados
  y revisa los encabezados DICOM correspondientes.
- **Inferencia.** Mismo preprocesamiento del entrenamiento (D8 y D22) y entrada 2.5D. Un posprocesamiento elimina un
  artefacto de marco que recorre los cuatro bordes de la imagen. Este paso no se aplicó en la validación de D23.
- **Salida.** RM original y RM con máscara lado a lado, área marcada por corte, descarga de la máscara NIfTI con la
  geometría de la entrada y comparación opcional con una anotación manual (Dice del volumen y del corte).
- **Despliegue.** Streamlit Community Cloud y Docker en CPU con el ejemplo público (SIJ_5), y ejecución local con GPU
  cuando está disponible. El caso de la FSFB solo se abre en local, salvo autorización expresa.

### D21 · De 80 a 150 épocas con la U-Net desde cero ✅ (2026-11-30)

- **Diagnóstico de la primera corrida.** A las 80 épocas, la pérdida media de las últimas diez épocas seguía por
  debajo de la de las diez anteriores en los 18 folds. El mejor checkpoint había quedado entre las épocas 2 y 20
  en 7 de 9 folds sin augmentation y en 8 de 9 con augmentation. La mediana del Dice de entrenamiento del
  checkpoint seleccionado fue 0.017 y 0.018, respectivamente. Esto motivó dar más tiempo al aprendizaje y evitar
  que una subida temprana del Dice de validación decidiera el checkpoint.
- **Ajuste.** La corrida larga mantuvo la U-Net de MONAI, la entrada 2.5D, las máscaras corregidas, la pérdida,
  el muestreo, el lote 8 y la división por paciente. Se fijaron **150 épocas**, validación cada cinco épocas y
  selección del checkpoint **desde la época 40** (`ep_min=40`). Se añadieron diez épocas de incremento gradual
  de la tasa de aprendizaje (*warmup*), descenso cosenoidal desde la tasa objetivo de 1e-3 hasta un mínimo de
  1e-5 y recorte de la norma del gradiente a 1.0.
- **Prueba de cordura.** El fold 4, con SIJ_5 como paciente de prueba, se usó para comprobar si la red podía
  aprender en los pacientes de entrenamiento. El umbral era Dice de entrenamiento > 0.8. Al reanudar localmente
  se reutilizó la prueba ya guardada de **300 épocas**, con Dice de entrenamiento 0.860. Las métricas de los
  experimentos largos de la tabla de D23 corresponden a **150 épocas**.
- **Qué llevó al encoder.** A 150 épocas mejoró el Dice medio de prueba, pero quedaron 3 de 9 predicciones vacías
  sin augmentation y 4 de 9 con augmentation. En esos folds, el Dice de entrenamiento registrado en las curvas
  nunca llegó a 0.025, incluso antes de la época 40. Esto apuntó a que la red apenas aprendía la clase articular
  en parte de las particiones. Cambiar solo la época mínima habría seguido eligiendo entre checkpoints con
  bajo Dice de entrenamiento. Se decidió probar una inicialización preentrenada para mejorar el arranque (D22).

### D22 · U-Net 2.5D con encoder ResNet34 preentrenado ✅ (2026-11-30)

- **Decisión.** Sustituir la arquitectura de MONAI por `segmentation_models_pytorch.Unet` con un encoder ResNet34
  inicializado con pesos de ImageNet. El decodificador se inicializa desde cero y el optimizador ajusta toda la
  red, incluido el encoder. Con siete pacientes de entrenamiento por fold y una estructura que ocupa pocos
  píxeles, la hipótesis fue que partir de una representación visual ya aprendida facilitaría detectar la región
  articular. Como ImageNet contiene imágenes naturales, el beneficio en RM se evaluó empíricamente.
  [Implementación y pesos disponibles](https://smp.readthedocs.io/en/stable/encoders.html) ·
  [Raghu et al., NeurIPS 2019](https://papers.nips.cc/paper/2019/hash/eb1e78328c46506b46a4ac4a1e378b91-Abstract.html)
- **Preprocesamiento.** Se mantienen los tres cortes vecinos como canales y la normalización por volumen de
  D8. Antes de entrar al encoder se aplica la media de ImageNet (0.485, 0.456, 0.406) y su desviación estándar
  (0.229, 0.224, 0.225). Se rellena de 400×400 a 416×416 para llegar a un múltiplo de 32 y se recorta la salida
  al tamaño original antes de calcular la pérdida y las métricas.
  [Normalización de los pesos ResNet34](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34)
- **Entrenamiento.** Se mantienen 150 épocas, `ep_min=40`, validación cada cinco épocas, lote 8, precisión
  mixta, pérdida Dice + entropía cruzada y umbral de segmentación 0.5. Se conserva el *warmup* de diez épocas y
  el recorte de gradiente a 1.0. La tasa objetivo de Adam se reduce a 3e-4 y su mínimo a 1e-6 para ajustar de
  forma gradual los pesos del encoder. Los folds, el muestreo, las máscaras y las dos variantes de augmentation
  se mantienen para poder comparar con la corrida larga.
- **Criterio de aprendizaje por fold.** El mejor checkpoint se elige por Dice de validación desde la época 40.
  El notebook marca como convergido el intento si ese checkpoint alcanza Dice medio de entrenamiento ≥ 0.5.
  Si queda por debajo, permite hasta tres intentos en total, con semilla `42 + k + 1000·j` para el fold `k`
  y el intento `j` contado desde cero. Si ninguno supera el criterio, conserva el intento con mayor Dice de
  validación y registra el fallo. Los datos de prueba se usan una vez seleccionado el intento.
- **Registro.** El notebook 03 guarda resultados, curvas, pesos, predicciones y los intentos en
  `resultados/unet_encoder/`. En la ejecución local de la RTX 3060, los nueve folds sin augmentation sumaron
  58.5 minutos y los nueve con augmentation, 106.5 minutos, según `metricas.csv`.

### D23 · Resultados de la segmentación automática y alcance de la comparación ✅ (2026-11-30)

| U-Net 2.5D | Augmentation | Dice de prueba, media ± DE | Dice de entrenamiento, media ± DE | Folds con Dice de entrenamiento ≥ 0.5 |
|---|---|---:|---:|---:|
| MONAI desde cero, 80 épocas | No | 0.092 ± 0.146 | 0.217 ± 0.370 | 2/9 |
| MONAI desde cero, 80 épocas | Sí | 0.057 ± 0.112 | 0.083 ± 0.168 | 1/9 |
| MONAI desde cero, 150 épocas | No | 0.331 ± 0.317 | 0.475 ± 0.431 | 5/9 |
| MONAI desde cero, 150 épocas | Sí | 0.155 ± 0.305 | 0.194 ± 0.383 | 2/9 |
| ResNet34 preentrenado, 150 épocas | No | 0.705 ± 0.085 | 0.973 ± 0.019 | 9/9 |
| ResNet34 preentrenado, 150 épocas | Sí | 0.747 ± 0.065 | 0.948 ± 0.016 | 9/9 |

- **ResNet34 frente a MONAI a 150 épocas.** El Dice de prueba mejoró en los nueve pacientes de cada variante.
  La diferencia pareada media fue +0.375 sin augmentation (IC 95 % bootstrap [0.195, 0.551]) y +0.592 con
  augmentation ([0.395, 0.750]). Wilcoxon dio p = 0.0039 en ambas comparaciones. Los 18 folds del encoder
  cumplieron el criterio de entrenamiento al primer intento y ninguno produjo una máscara de prueba vacía.
- **Augmentation dentro de ResNet34.** El Dice de prueba aumentó en 7 de 9 pacientes, con una diferencia
  media de +0.042 (IC 95 % bootstrap [−0.006, 0.093], Wilcoxon p = 0.3008). El intervalo incluye cero. La
  brecha media entre Dice de entrenamiento y de prueba pasó de 0.267 a 0.201. El promedio de cortes sin
  articulación con falsos positivos bajó de 3.11 a 1.22 por paciente. El HD95 medio pasó de 18.3 a 12.4 px.
- **Interpretación.** La mejora observada corresponde a la configuración completa con ResNet34. Entre corridas
  también cambiaron la arquitectura, la normalización y la tasa de aprendizaje. Para aislar el aporte de los pesos
  de ImageNet queda pendiente comparar la misma U-Net ResNet34 con inicialización aleatoria, con los mismos
  folds, semillas, preprocesamiento, tasa de aprendizaje y presupuesto por fold. El Dice de todos los pacientes
  es el resultado principal e incluye los folds con predicción vacía.
- **Fuentes.** [Comparación global](resultados/unet_encoder/comparacion_global.csv) ·
  [Comparación pareada de augmentation](resultados/unet_encoder/comparacion_aug.csv) ·
  [Brecha entre entrenamiento y prueba](resultados/unet_encoder/sobreajuste.csv) ·
  [Notebook 03, secciones 6–12](notebooks/03_unet_encoder_preentrenado.ipynb).

## 5. Limitaciones conocidas

- n = 9 pacientes de una sola fuente; todos con patología. El modelo no ha visto articulaciones sanas.
- Anotación sin validación de un radiólogo; criterio definido por el equipo.
- Sesgo de la referencia hacia el modelo del que parte la corrección (mitigado parcialmente, D9).
- Sin metadatos de adquisición (espaciado, orientación, secuencia confirmada).
- Intensidades de RM no comparables entre pacientes.
- Las decisiones de D21 y D22 se tomaron en etapas sucesivas sobre la misma cohorte. Las diferencias, intervalos
  y pruebas pareadas de D23 son exploratorios. Falta una cohorte externa para evaluar generalización y el ensamble.
- La comparación con SAM y MedSAM es descriptiva. Ambos reciben una caja por corte y la U-Net segmenta
  automáticamente el volumen completo. La referencia corregida también puede conservar parte del sesgo de D9.

## 6. Referencias de apoyo para el criterio de anotación

- Gut D. et al. *Use of superpixels for improvement of inter-rater and intra-rater reliability during annotation of medical images.*
  Artículo de origen del dataset; revisar qué anotaron los radiólogos.
- Ejemplo de anotación de sacro e ilíaco en RM de articulación sacroilíaca: *Diagnostics* 2021;11(7):1156, figura 2 (PMC8303557).
- Ejemplo de segmentación de superficie articular: *J Orthop Surg Res* 2024, doi 10.1186/s13018-024-04569-3, figura 2.
- Región de interés a 2 cm de la articulación (TC): *Diagnostics* 2023, PMC10340684, figura 3.
- SPARCC: evaluación por cuadrantes o mitades de la porción cartilaginosa en cortes semicoronales consecutivos.
- Definiciones de lesiones en RM de sacroilíaca: Maksymowych et al., *Ann Rheum Dis* 2019;78(11):1550–1558 (grupo de RM de ASAS).

## 7. Bitácora

| Fecha | Hecho |
|---|---|
| 2026-11-28 | Entorno instalado; datos explorados (9 pacientes, 181 cortes); confirmado big-endian; identificado plano semicoronal; decidido D3: espacio articular + corticales (opción C) |
| 2026-11-28 | Prueba SAM vs MedSAM en SIJ_1: ambos producen máscaras más anchas que el criterio C (incluyen hueso de uno o ambos lados); SAM con bordes suaves y tendencia a extenderse al ilíaco; MedSAM más cercano a las corticales en varios cortes pero con bordes irregulares e islas. La corrección partirá de MedSAM en todos los pacientes (D9). SIJ_5 se anota desde cero sin ver sus máscaras |
| 2026-11-28 | Cajas trazadas en los 9 pacientes (una por corte); reglas de límites anterior y posterior agregadas a D3; agregada D14 |
| 2026-11-29 | Implementación del notebook 02 con LOPO anidado y variantes con y sin augmentation (D15 y D16) |
| 2026-11-29 | Agregada la diferencia relativa de área como métrica de la U-Net |
| 2026-11-29 | Agregadas D18 (sin búsqueda de hiperparámetros; estabilidad entre semillas), D19 (modelo final decidido a priori) y D20 (despliegue posterior); notebook 02 con Dice de entrenamiento, métricas por corte y versiones; `requirements.txt` |
| 2026-11-29 | Resultado preliminar (n = 5, referencia corregida): Dice SAM 0.630 ± 0.091 vs MedSAM 0.498 ± 0.052; contra la referencia ciega de SIJ_5, 0.644 vs 0.506. SAM supera a MedSAM pese a que la corrección partió de MedSAM. D10 simplificada a Dice, % borrado y % dibujado; tiempo solo descriptivo |
| 2026-11-29 | Descomposición del error (n = 5, referencia corregida): MedSAM 51 % de exceso y 47 % de faltante; SAM 36 % y 33 %. Ambos modelos tienen errores de ubicación y forma, no solo de tamaño. SAM supera a MedSAM en los 5 pacientes (en SIJ_2 por 0.02). Sesgo de anclaje en SIJ_5: Dice corregida vs desde cero = 0.931 (posiblemente subestimado, ver D9). Documentación del notebook 01 reescrita |
| 2026-11-29 | Corrección completa (9 pacientes). Resultado final, referencia corregida: Dice SAM 0.578 ± 0.097 vs MedSAM 0.473 ± 0.069; % borrado 41.7 ± 16.3 vs 54.3 ± 11.2; % dibujado 40.3 ± 10.0 vs 49.5 ± 7.0. SAM supera a MedSAM en 8 de 9 pacientes (excepción: SIJ_6); Wilcoxon pareado p = 0.012. Referencia ciega (SIJ_5): SAM 0.644, MedSAM 0.506. Sesgo de anclaje SIJ_5: Dice corregida vs desde cero 0.931 |
| 2026-11-30 | Evaluada la U-Net desde cero a 80 épocas. La pérdida seguía bajando y la selección de varios checkpoints era temprana. Se configuró la corrida de 150 épocas con selección desde la época 40 y se retomó localmente desde los resultados de Drive (D21). |
| 2026-11-30 | La corrida larga mejoró el Dice medio, pero persistieron siete predicciones vacías entre las dos variantes. Se implementó el notebook 03 con ResNet34 preentrenado en ImageNet y se comprobó el funcionamiento con CUDA en la RTX 3060 (D22). |
| 2026-11-30 | Completados los 18 folds del notebook 03, todos al primer intento. Dice de prueba medio de 0.705 sin augmentation y 0.747 con augmentation. Se guardaron la comparación pareada, las curvas y las figuras en `resultados/unet_encoder/` (D23). |
| 2026-12-01 | Implementada la aplicación Streamlit con el ensamble de D19, lectura NIfTI y DICOM, demo precalculada y despliegue en Community Cloud y Docker (D20). |
| 2026-12-02 | Agregadas al repositorio las figuras del flujo de la solución y de la comparación global usadas en el artículo (`resultados/figuras/`). |
