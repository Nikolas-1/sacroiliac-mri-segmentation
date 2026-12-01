# Guía de corrección manual en 3D Slicer

Esta guía es para corregir las máscaras de la articulación sacroilíaca generadas por MedSAM.
El criterio completo de anotación y su justificación están en `METODOLOGIA.md`, decisión **D3**. Léelo antes de empezar.

## 1. Qué necesitas

- **3D Slicer**, versión estable, desde https://download.slicer.org. No hace falta Python ni el notebook.
- Del proyecto, solo estas carpetas y archivos:

| Ruta | Contenido |
|---|---|
| `data/imagenes/SIJ_<n>.nii.gz` | Volumen de RM de cada paciente (entrada) |
| `data/masks_medsam/SIJ_<n>.nii.gz` | Máscara de MedSAM, punto de partida de la corrección (entrada) |
| `data/masks_corregidas/` | Aquí se guardan las máscaras corregidas (salida) |
| `data/masks_desde_cero/` | Aquí se guarda la anotación ciega de SIJ_5 (salida) |
| `METODOLOGIA.md` | Criterio de anotación (D3) |

**No modifiques nunca** los archivos de `masks_medsam/`: son el resultado del modelo y se comparan contra tu corrección.

## 2. Qué se segmenta

En cada corte hay **dos regiones**, una por articulación:

- **Segmento 1 (lado A)** y **segmento 2 (lado B)**. En Slicer la imagen puede aparecer girada o espejada
  respecto al notebook: **identifica cada lado por el número del segmento, no por su posición en pantalla.**
- La máscara cubre el **espacio articular más las dos corticales** (las líneas oscuras del lado sacro y del lado ilíaco).
  El borde de la máscara es el borde externo de cada línea oscura.
- **No entran**: la médula ósea gris o brillante alrededor de la línea (aunque haya edema), el borde externo del ilíaco,
  ni nada del centro (sacro, canal, órganos pélvicos).
- Si las corticales se ven como **una sola línea oscura**, se anota esa línea completa.
- Si el espacio es **irregular o tiene contenido brillante** entre las corticales, se sigue su forma.
- Solo se anota en los cortes que ya tienen máscara de MedSAM. Si en algún corte crees que la articulación
  no está, borra la máscara de ese corte y anótalo en la tabla de tiempos (columna `notas`).

## 3. Reparto de pacientes

| Anotador | Pacientes |
|---|---|
| Sebastian | SIJ_1, SIJ_2, SIJ_3, SIJ_4, SIJ_6 |
| Compañero | SIJ_5 (desde cero y luego corregida), SIJ_7, SIJ_8, SIJ_9 |

**SIJ_5 es la referencia ciega:** la anota desde cero quien **no haya visto sus máscaras** de SAM ni de MedSAM,
y debe hacerlo **antes** de abrir `masks_medsam/SIJ_5.nii.gz`. Después, la misma persona la corrige a partir de MedSAM
como cualquier otro paciente. La diferencia entre las dos versiones mide el sesgo de partir del modelo.

**Calibración (10 minutos, antes de empezar):** los dos corrigen el mismo corte (SIJ_1, corte 8, ambos lados),
comparan el resultado y acuerdan dudas. Ese archivo no se guarda.

## 4. Corregir un paciente a partir de MedSAM

**Cargar**
1. Arrastra `data/imagenes/SIJ_<n>.nii.gz` a Slicer → se carga como volumen.
2. Arrastra `data/masks_medsam/SIJ_<n>.nii.gz`. En el diálogo, en la columna **Description**, cambia `Volume` por
   **`Segmentation`** y presiona OK.
3. Arriba, en el selector de diseño (*Layout*), elige **Red slice only**. Esa vista muestra los cortes originales.

**Navegar**
- **Rueda del mouse:** cambia de corte. Cuidado, es fácil pasar de corte sin querer.
- **Clic derecho y arrastrar:** zoom. **Clic con la rueda y arrastrar:** mover la imagen.
- El número de corte aparece arriba a la izquierda de la vista.

**Editar** (módulo **Segment Editor**)
1. Verifica que *Segmentation* sea la máscara cargada y *Source volume* sea la imagen del mismo paciente.
2. Selecciona el segmento a editar (1 o 2) en la lista.
3. Herramientas:
   - **Erase**: quitar lo que sobra. Es la más usada: MedSAM suele incluir hueso alrededor de la articulación.
   - **Paint**: agregar lo que falta.
   - En ambas, mantén **desmarcada la opción *Sphere brush*** para que solo afecte el corte actual.
     Cambia el tamaño del pincel con **Shift + rueda del mouse**.
   - **Islands → Remove small islands** (tamaño mínimo ~20 vóxeles): elimina las manchas sueltas que deja MedSAM.
     Revisa después que no haya borrado tramos pequeños de articulación en los cortes de los extremos.
   - **No uses Smoothing ni Scissors** con su configuración por defecto: actúan sobre varios cortes a la vez y
     mezclarían cortes anatómicamente distantes.
4. Recorre **todos los cortes** con máscara, primero el segmento 1 y luego el 2.

**Guardar**
1. En el módulo **Data**, clic derecho sobre la segmentación → **Export visible segments to binary labelmap**.
   Se crea un nodo *labelmap* nuevo. Revisa que el segmento 1 quede con valor 1 y el 2 con valor 2
   (es el orden de la lista de segmentos; no los reordenes).
2. **File → Save Data**. Desmarca todo excepto el labelmap nuevo, elige formato **`.nii.gz`**,
   nómbralo exactamente **`SIJ_<n>.nii.gz`** y guárdalo en `data/masks_corregidas/`.
   Slicer propone por defecto un nombre como `SIJ_<n>.nii.gz-label.nii.gz`: **bórrale el sufijo `-label`**
   en la columna *File Name* antes de guardar. El notebook busca el nombre exacto.
3. Cierra la escena (**File → Close Scene**, sin guardar el resto) antes de abrir el siguiente paciente.

## 5. Anotar SIJ_5 desde cero

Igual que la sección 4, con estos cambios:

1. Carga **solo** `data/imagenes/SIJ_5.nii.gz`. No abras la máscara de MedSAM.
2. En **Segment Editor**, presiona *Segmentation → Create new segmentation*, con la imagen como *Source volume*.
3. Presiona **Add** dos veces para crear los dos segmentos, en orden: el primero para el lado A y el segundo para el lado B.
4. Dibuja con **Paint** en cada corte donde se vea la porción cartilaginosa, aplicando las reglas de los límites
   anterior y posterior de `METODOLOGIA.md` (D3). El lado A es el de la izquierda de la imagen **en el notebook**:
   si en Slicer la imagen está espejada, compara con la figura del notebook antes de empezar.
5. Exporta igual que en la sección 4, pero guárdalo en **`data/masks_desde_cero/SIJ_5.nii.gz`**.
6. Solo después de esto, corrige SIJ_5 a partir de MedSAM (sección 4) y guárdalo en `masks_corregidas/`.

## 6. Tiempos

Cronometra cada paciente, desde que cargas los archivos hasta que guardas, y regístralo en
`data/tiempos_correccion.csv`:

```
paciente,minutos,anotador,tipo,notas
SIJ_7,18,compañero,corregida,
SIJ_5,35,compañero,desde_cero,corte 11 dudoso lado B
```

`tipo` es `corregida` o `desde_cero`.

## 7. Entrega

Devuelve solo:
- tus archivos de `data/masks_corregidas/`,
- `data/masks_desde_cero/SIJ_5.nii.gz`, si te tocó,
- tus filas de `tiempos_correccion.csv`.

Se integran en la carpeta del proyecto y se evalúan con la sección 6 del notebook `01_medsam_anotacion.ipynb`.
