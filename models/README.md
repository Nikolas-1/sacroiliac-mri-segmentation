# Pesos e inferencia del ensamble

Los nueve archivos `resnet34-imagenet/fold0.pt` a `fold8.pt` corresponden a la variante con *data augmentation* del [notebook 03](../notebooks/03_unet_encoder_preentrenado.ipynb). Cada archivo contiene el `state_dict` del envoltorio `UNetEncoder`, incluidos los buffers de normalización. La corrida usó 150 épocas y eligió el checkpoint por Dice de validación a partir de la época 40.

## Especificación para integrar el modelo

1. Leer un volumen NIfTI 3D con el orden de ejes de los datos de entrenamiento. El notebook convierte el arreglo `(X, Y, Z)` a `(Z, Y, X)`. Los estudios de entrenamiento tienen cortes semicoronales de 400×400 px.
2. Calcular los percentiles 0.5 y 99.5 sobre todo el volumen y reescalar la intensidad a [0, 1] con recorte. Para el corte `z` formar tres canales en el orden `[z-1, z, z+1]` y repetir el extremo cuando falte un vecino.
3. Replicar `UNetEncoder` del notebook con `smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)`. Cargar cada `state_dict` con `torch.load(..., weights_only=True)` y ejecutar en modo `eval()`. Los checkpoints completos permiten hacer inferencia sin descargar los pesos iniciales de ImageNet.
4. Normalizar por canal con media `[0.485, 0.456, 0.406]` y desviación `[0.229, 0.224, 0.225]`. Rellenar simétricamente con ceros después de normalizar hasta el siguiente múltiplo de 32. Recortar los logits a las dimensiones originales del corte.
5. Aplicar sigmoide a cada modelo, promediar las nueve probabilidades por píxel y aplicar el umbral `> 0.5` al promedio. Reconstruir el volumen, devolver los ejes a `(X, Y, Z)` y conservar la geometría de la imagen de entrada al exportar la máscara NIfTI.

La máscara es binaria e incluye ambas articulaciones como una sola clase. Las cifras de validación corresponden a los modelos individuales de fold. El ensamble es para uso de investigación y su generalización está pendiente de evaluación externa.
