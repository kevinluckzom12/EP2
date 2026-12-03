from keras.src.legacy.preprocessing.image import ImageDataGenerator
from keras.models import Sequential
from keras.layers import Dense, Dropout, GlobalAveragePooling2D
from keras.layers import Convolution2D, MaxPooling2D
from keras.callbacks import EarlyStopping, ReduceLROnPlateau    
from keras.optimizers import Adam                               
from keras.utils import set_random_seed
import cv2
import numpy as np
import os

datos_train = "CNN_Hojas/entrenar"
datos_valid = "CNN_Hojas/validar"

os.makedirs("CNN_Hojas/entrenar", exist_ok=True)
os.makedirs("CNN_Hojas/validar", exist_ok=True)
os.makedirs("Modelo", exist_ok=True)
os.makedirs("Resultados", exist_ok=True)

# ---------------- Hiperparámetros ----------------
epocas = 100            # CAMBIO: antes 30. El modelo seguía mejorando al terminar (subajuste)
batch_size = 16
altura, anchura = 256, 256   # CAMBIO v3: más resolución para distinguir enferma de roya (textura fina)
kernel1 = 32
kernel2 = 64
kernel3 = 128           # NUEVO: tercera capa convolucional
kernel_size = (3, 3)
size_pooling = (2, 2)   # CAMBIO: antes (3,3). Pooling 3x3 destruía los detalles finos (manchas/pústulas)
dropout1 = 0.25         # CAMBIO: antes 0.3 / 0.5. Con tan pocas imágenes, dropout fuerte frena el aprendizaje
dropout2 = 0.4
neuronas_ocultas = 128
lr_inicial = 1e-3

semilla = 2
set_random_seed(semilla)

# ---------------- Datos ----------------
entrenar = ImageDataGenerator(rescale=1 / 255, zoom_range=0.2, horizontal_flip=True,
                              vertical_flip=True, rotation_range=20,
                              fill_mode="reflect")           # CAMBIO: rellena bordes sin cuadros negros/artefactos
validar = ImageDataGenerator(rescale=1 / 255)

imagenes_entrenamiento = entrenar.flow_from_directory(datos_train, target_size=(altura, anchura), batch_size=batch_size,
                                                      class_mode="categorical", shuffle=True, seed=semilla)
nombre_clases = sorted(imagenes_entrenamiento.class_indices, key=imagenes_entrenamiento.class_indices.get)
clases = len(nombre_clases)

imagenes_validacion = validar.flow_from_directory(datos_valid, target_size=(altura, anchura), batch_size=batch_size,
                                                  classes=nombre_clases, class_mode="categorical", shuffle=False)

with open("Modelo/clases_hojas.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(nombre_clases))

# NUEVO: pesos por clase (por si las carpetas de entrenamiento no están balanceadas)
conteo = np.bincount(imagenes_entrenamiento.classes, minlength=clases)
pesos_clase = {i: float(conteo.sum() / (clases * conteo[i])) for i in range(clases)}
print("Imágenes de entrenamiento por clase:", dict(zip(nombre_clases, conteo.tolist())))
print("Imágenes de validación por clase:   ", dict(zip(nombre_clases, np.bincount(imagenes_validacion.classes, minlength=clases).tolist())))
print("Pesos de clase:", pesos_clase)

# ---------------- Arquitectura ----------------
RNC = Sequential()
RNC.add(Convolution2D(kernel1, kernel_size=kernel_size, padding="same", input_shape=(altura, anchura, 3), activation="relu"))
RNC.add(MaxPooling2D(pool_size=size_pooling))

RNC.add(Convolution2D(kernel2, kernel_size=kernel_size, padding="same", activation="relu"))
RNC.add(Convolution2D(kernel2, kernel_size=kernel_size, padding="same", activation="relu"))   # NUEVO v3
RNC.add(MaxPooling2D(pool_size=size_pooling))
RNC.add(Dropout(dropout1))

RNC.add(Convolution2D(kernel3, kernel_size=kernel_size, padding="same", activation="relu"))
RNC.add(Convolution2D(kernel3, kernel_size=kernel_size, padding="same", activation="relu"))   # NUEVO v3
RNC.add(MaxPooling2D(pool_size=size_pooling))
RNC.add(Dropout(dropout1))

RNC.add(GlobalAveragePooling2D())
RNC.add(Dense(neuronas_ocultas, activation="relu"))
RNC.add(Dropout(dropout2))
RNC.add(Dense(clases, activation="softmax"))
RNC.compile(loss="categorical_crossentropy", optimizer=Adam(learning_rate=lr_inicial), metrics=['acc', 'mse'])

# NUEVO: callbacks
callbacks = [
    # baja la tasa de aprendizaje cuando la validación se estanca
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5, verbose=1),
    # (start_from_epoch=20: ignora las primeras épocas, donde val_loss engaña) se detiene solo y se queda con los mejores pesos (no los de la última época, que es ruidosa)
    EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True, start_from_epoch=20, verbose=1),
]

historico = RNC.fit(imagenes_entrenamiento, validation_data=imagenes_validacion, epochs=epocas,
                    verbose=1, callbacks=callbacks, class_weight=pesos_clase)

RNC.save("Modelo/modeloRNC_hojas.h5")
RNC.save_weights("Modelo/pesosRNC_hojas.weights.h5")


# ---------------- Gráfica de entrenamiento ----------------
def dibujar_panel(img, x0, titulo, series):
    todos = np.concatenate([np.array(v, dtype=float) for _, v, _ in series])
    vmin, vmax = float(todos.min()), float(todos.max())
    if vmax - vmin < 1e-9:
        vmax = vmin + 1e-9
    cv2.rectangle(img, (x0 + 60, 60), (x0 + 480, 380), (0, 0, 0), 1)
    for k, (etiqueta, valores, color) in enumerate(series):
        n = len(valores)
        puntos = [(int(x0 + 60 + i * 420 / max(n - 1, 1)),
                   int(380 - (v - vmin) / (vmax - vmin) * 320)) for i, v in enumerate(valores)]
        cv2.polylines(img, [np.array(puntos, np.int32)], False, color, 2)
        cv2.putText(img, etiqueta, (x0 + 70, 85 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, titulo, (x0 + 60, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, f"max {vmax:.3f}", (x0 + 5, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(img, f"min {vmin:.3f}", (x0 + 5, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(img, "epocas", (x0 + 240, 415), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)


curvas = np.full((440, 1040, 3), 255, np.uint8)
dibujar_panel(curvas, 0, "Evolucion del error",
              [("Entrenamiento", historico.history['loss'], (255, 0, 0)),
               ("Validacion", historico.history['val_loss'], (0, 0, 255))])
dibujar_panel(curvas, 520, "Evolucion de la exactitud",
              [("Entrenamiento", historico.history['acc'], (255, 0, 0)),
               ("Validacion", historico.history['val_acc'], (0, 0, 255))])
cv2.imwrite(f"Resultados/hojas_curvas_s{semilla}.png", curvas)

# ---------------- Evaluación ----------------
imagenes_validacion.reset()
predichas = np.argmax(RNC.predict(imagenes_validacion, verbose=0), axis=1)
reales = imagenes_validacion.classes

for indice, nombre in enumerate(nombre_clases):
    mascara = reales == indice
    print(f"{nombre}: {np.sum(predichas[mascara] == indice)} de {mascara.sum()} imágenes correctas")
print(f"Exactitud global de validación: {np.mean(predichas == reales):.2%}")

n = len(nombre_clases)
matriz = np.zeros((n, n), dtype=int)
for real, pred in zip(reales, predichas):
    matriz[real, pred] += 1
print(nombre_clases)
print(matriz)

# NUEVO v3: lista de imágenes mal clasificadas, para revisarlas a ojo
print("Mal clasificadas (archivo -> real / predicha):")
for nombre_archivo, real, pred in zip(imagenes_validacion.filenames, reales, predichas):
    if real != pred:
        print(f"  {nombre_archivo}: {nombre_clases[real]} -> {nombre_clases[pred]}")

ultimas = 5
with open("Resultados/experimentos.txt", "a", encoding="utf-8") as f:
    f.write(f"semilla={semilla} epocas_corridas={len(historico.history['loss'])} batch={batch_size} lado={altura} "
            f"drop={dropout1}/{dropout2} pool={size_pooling} v2 "
            f"| loss={np.mean(historico.history['loss'][-ultimas:]):.4f} "
            f"val_loss={np.mean(historico.history['val_loss'][-ultimas:]):.4f} "
            f"val_acc={np.mean(historico.history['val_acc'][-ultimas:]):.4f} "
            f"| final={np.mean(predichas == reales):.4f}\n")

cv2.imshow("Curvas de entrenamiento", curvas)
cv2.waitKey(0)
cv2.destroyAllWindows()