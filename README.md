# Predicción de Precios de Vuelos con Keras

Modelo de regresión con redes neuronales que predice el precio de vuelos de la aerolínea Vistara (clase económica), utilizando el dataset público *Flight Price Prediction* de Kaggle.

## Descripción del proyecto

Se filtró el dataset para trabajar con una única aerolínea y clase de vuelo, eliminando columnas irrelevantes (código de vuelo, aerolínea y clase) para reducir ruido y evitar sobreajuste. Las variables categóricas se transformaron con One-Hot Encoding y las numéricas se normalizaron con StandardScaler.

## Arquitectura del modelo

- Red neuronal secuencial (Keras) con 3 capas ocultas (64, 32 y 16 neuronas, activación ReLU)
- Capa de salida de una neurona para predecir el precio
- Optimizador Adam (learning rate 0.001)
- Función de pérdida: Mean Squared Error (MSE)
- Métrica: Mean Absolute Error (MAE)
- Early Stopping monitoreando `val_loss` (paciencia de 5 épocas)

## Resultados

El modelo fue evaluado sobre un conjunto de test independiente, midiendo el error absoluto medio (MAE) en rupias y comparando predicciones vs. valores reales mediante gráficas.

## Tecnologías

Python, Pandas, NumPy, TensorFlow/Keras, Scikit-learn, Matplotlib, KaggleHub

## Dataset

[Flight Price Prediction – Kaggle](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction)
