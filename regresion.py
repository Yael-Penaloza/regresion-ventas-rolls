import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Leer el dataset
data = pd.read_csv("ventas.csv")

# 2. Asegurar que 'ventas' sea numérica
data["ventas"] = data["ventas"].astype(int)

# 3. Mostrar datos
print("Primeras filas:")
print(data.head())

# 4. Información general
print("\nInfo:")
print(data.info())

# 5. Estadísticas
print("\nEstadísticas:")
print(data.describe())

# 6. Gráfico (precio vs ventas)
plt.scatter(data["precio"], data["ventas"])
plt.xlabel("Precio")
plt.ylabel("Ventas")
plt.title("Relación entre precio y ventas")
plt.show()

# 7. Definir variables
X = data[["precio", "promo", "dia_semana"]]
y = data["ventas"]

# 8. Crear y entrenar modelo
modelo = LinearRegression()
modelo.fit(X, y)

# 9. Predicciones
predicciones = modelo.predict(X)

# 10. Comparar resultados
data["predicciones"] = predicciones

print("\nComparación real vs predicho:")
print(data[["ventas", "predicciones"]])

# 11. Mostrar coeficientes
print("\nCoeficientes del modelo:")
print(modelo.coef_)

print("\nIntercepto:")
print(modelo.intercept_)