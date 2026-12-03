from keras.models import load_model
import cv2
import numpy as np
import os

imagen_clasificar = 'pruebas/hojaTest1.jpg'
# Si la probabilidad máxima es menor a este valor, la imagen se marca como "No reconocida"
umbral = 0.70
# Porcentaje mínimo de píxeles con colores de hoja (verde/amarillo/café) para aceptar la imagen
minimo_color_hoja = 0.15

#   Cargamos el modelo de la RNC- La arquitectura
modelo = "Modelo/modeloRNC_hojas.h5"
pesos = "Modelo/pesosRNC_hojas.weights.h5"

RNC = load_model(modelo)
RNC.load_weights(pesos)

#   Nombres de las clases en el mismo orden con el que se entrenó la RNC
with open("Modelo/clases_hojas.txt", encoding="utf-8") as f:
    nombre_clases = f.read().splitlines()

#   Cargar la imagen a evaluar
imagen = cv2.imread(imagen_clasificar)
if imagen is None:
    raise SystemExit(f"No se pudo abrir la imagen {imagen_clasificar}")


def porcentaje_color_hoja(img_bgr):
    """Filtro sencillo con OpenCV: fracción de píxeles verdes, amarillos o cafés (tono 10-90 en HSV)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mascara = cv2.inRange(hsv, (10, 40, 40), (90, 255, 255))
    return float(np.count_nonzero(mascara)) / mascara.size


resultado = imagen.copy()
proporcion = porcentaje_color_hoja(imagen)

if proporcion < minimo_color_hoja:
    etiqueta = "No parece una hoja"
    color = (0, 0, 255)
    print(f"Colores de hoja: {proporcion:.0%} (mínimo {minimo_color_hoja:.0%}) -> imagen rechazada")
else:
    entrada = cv2.resize(imagen, (200, 200))
    entrada = cv2.cvtColor(entrada, cv2.COLOR_BGR2RGB)
    entrada = entrada.astype("float32") / 255.0
    lote = np.expand_dims(entrada, axis=0)

    #   Clasificación de la RNC
    clase = RNC.predict(lote)
    #   Clase recupera el vector de las predicciones
    clase_max = np.argmax(clase[0])
    confianza = clase[0][clase_max]

    print("Probabilidades:", dict(zip(nombre_clases, np.round(clase[0], 3))))
    if confianza >= umbral:
        etiqueta = f"{nombre_clases[clase_max]} ({confianza:.0%})"
        color = (0, 255, 0)
    else:
        etiqueta = f"No reconocida ({confianza:.0%})"
        color = (0, 0, 255)

print("Resultado:", etiqueta)
cv2.rectangle(resultado, (0, 0), (resultado.shape[1], 40), (0, 0, 0), -1)
cv2.putText(resultado, etiqueta, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
os.makedirs("Resultados", exist_ok=True)
cv2.imwrite("Resultados/prediccion_hoja.jpg", resultado)
cv2.imshow("Resultado", resultado)
cv2.waitKey(0)
cv2.destroyAllWindows()
