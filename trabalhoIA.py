import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


np.random.seed(42)
X = np.random.rand(50, 1) * 10  
y = 2 * X + 20 + np.random.randn(50, 1) * 3 


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


modelo = LinearRegression()
modelo.fit(X_train, y_train) 


y_pred = modelo.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Coeficiente Angular (Inclinação da reta): {modelo.coef_[0][0]:.2f}")
print(f"Coeficiente Linear (Ponto de interceptação): {modelo.intercept_[0]:.2f}")
print(f"Erro Quadrático Médio (MSE): {mse:.2f}")
print(f"Coeficiente de Determinação (R²): {r2:.2f} (Explica {r2*100:.1f}% da variância dos dados)")


plt.scatter(X_test, y_test, color='blue', label='Dados Reais (Teste)')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Reta de Regressão (Modelo)')
plt.title('Regressão Linear: Horas de Estudo vs Nota')
plt.xlabel('Horas de Estudo')
plt.ylabel('Nota na Prova')
plt.legend()
plt.grid(True)
plt.show()