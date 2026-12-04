# %% 1. Importaciones y configuracion
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)

SEED = 42
N_REGISTROS = 1000
SALIDA = Path('resultados')
SALIDA.mkdir(exist_ok=True)

# %% 2. Generacion del dataset simulado
# Peso en kg y distancia en km: distribuciones asimetricas y rangos de ejemplo.
# La politica ficticia favorece Express para distancias grandes y paquetes ligeros.
# No representa una politica real ni permite conocer la urgencia de un cliente real.
rng = np.random.default_rng(SEED)
peso = np.round(np.clip(rng.lognormal(1.65, 0.80, N_REGISTROS), 0.2, 30), 2)
distancia = np.round(np.clip(rng.gamma(2.2, 150, N_REGISTROS), 5, 1000), 1)
# Frontera no lineal suave y ruido para simular excepciones comerciales.
logit = (distancia - 280 - 9*peso - 0.45*peso**2) / 65
prob_express = 1 / (1 + np.exp(-logit))
prioridad = np.where(rng.random(N_REGISTROS) < prob_express, 'E', 'N')
df = pd.DataFrame({'peso_kg': peso, 'distancia_km': distancia, 'prioridad': prioridad})
df.to_csv(SALIDA / 'dataset_envios.csv', index=False)
print(df.head(10).to_string(index=False))
print('\nDistribucion:', df['prioridad'].value_counts().to_dict())
print('Nulos:', df.isna().sum().sum(), '| Duplicados exactos:', df.duplicated().sum())

# %% 3. Separacion y preprocesamiento
X = df[['peso_kg', 'distancia_km']]
y = df['prioridad'].map({'N': 0, 'E': 1})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
print(f'Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}')
# El escalado se ajusta en cada fold, nunca sobre toda la muestra.

# %% 4. MODELO UNICO: MAQUINA DE SOPORTE VECTORIAL (SVM)
pipeline = Pipeline([
    ('escalado', StandardScaler()),
    ('svm', SVC(random_state=SEED))
])
# Rejillas condicionales: no se combina degree con kernels que no lo usan.
parametros = [
    {'svm__kernel': ['linear'], 'svm__C': [0.1, 1, 10],
     'svm__class_weight': [None, 'balanced']},
    {'svm__kernel': ['poly'], 'svm__C': [0.1, 1, 10],
     'svm__degree': [2, 3], 'svm__gamma': ['scale', 0.1],
     'svm__coef0': [0, 1], 'svm__class_weight': [None, 'balanced']},
    {'svm__kernel': ['rbf'], 'svm__C': [0.1, 1, 10],
     'svm__gamma': ['scale', 0.1, 1], 'svm__class_weight': [None, 'balanced']}
]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
# F1 macro pondera E y N por igual. No se hereda el objetivo Recall del proyecto bancario.
METRICA = 'f1_macro'
busqueda = GridSearchCV(pipeline, parametros, cv=cv,
                        scoring={'accuracy': 'accuracy', 'f1_macro': 'f1_macro',
                                 'recall_express': 'recall', 'precision_express': 'precision'},
                        refit=METRICA, n_jobs=2, verbose=1, error_score='raise')
busqueda.fit(X_train, y_train)
modelo = busqueda.best_estimator_
print('Mejores parametros:', busqueda.best_params_)
print(f'F1 macro CV: {busqueda.best_score_:.4f}')
resultados_cv = pd.DataFrame(busqueda.cv_results_)
resultados_cv.to_csv(SALIDA / 'gridsearch_resultados.csv', index=False)
indices = resultados_cv.groupby('param_svm__kernel')['mean_test_f1_macro'].idxmax()
mejores_kernels = resultados_cv.loc[indices, ['param_svm__kernel', 'params',
    'mean_test_accuracy', 'mean_test_f1_macro', 'mean_test_recall_express',
    'mean_test_precision_express']].sort_values('mean_test_f1_macro', ascending=False)
print('\nMejor configuracion por kernel:\n', mejores_kernels.to_string(index=False))
mejores_kernels.to_csv(SALIDA / 'comparacion_kernels.csv', index=False)

# %% 5. Evaluacion final (datos de prueba no usados en GridSearch)
pred = modelo.predict(X_test)
metricas = {'accuracy': accuracy_score(y_test, pred),
            'precision_express': precision_score(y_test, pred, zero_division=0),
            'recall_express': recall_score(y_test, pred, zero_division=0),
            'f1_express': f1_score(y_test, pred, zero_division=0),
            'f1_macro': f1_score(y_test, pred, average='macro', zero_division=0)}
print('\nMetricas de prueba:')
for nombre, valor in metricas.items():
    print(f'{nombre}: {valor:.4f} ({valor:.2%})')
reporte = classification_report(y_test, pred, labels=[0, 1], target_names=['Normal (N)', 'Express (E)'], zero_division=0)
print(reporte)
matriz = confusion_matrix(y_test, pred, labels=[0, 1])
print(matriz)
pd.DataFrame([metricas]).to_csv(SALIDA / 'metricas.csv', index=False)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(matriz, display_labels=['Normal (N)', 'Express (E)']).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set(xlabel='Prediccion', ylabel='Clase real', title='SVM: matriz de confusion')
fig.tight_layout(); fig.savefig(SALIDA / 'matriz_confusion.png', dpi=160); plt.show()

# %% 6. Frontera de decision en el plano original
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
xx, yy = np.meshgrid(np.linspace(0.2, 30, 240), np.linspace(5, 1000, 240))
malla = pd.DataFrame({'peso_kg': xx.ravel(), 'distancia_km': yy.ravel()})
Z = modelo.decision_function(malla).reshape(xx.shape)
fig, ax = plt.subplots(figsize=(9, 6))
ax.contourf(xx, yy, (Z > 0).astype(int), levels=[-0.5, 0.5, 1.5], cmap=ListedColormap(['#c9def1', '#ffdda8']), alpha=0.8)
ax.contour(xx, yy, Z, levels=[0], colors='black', linewidths=2)
for clase, color, marca, nombre in [(0, '#2367a0', 'o', 'Normal (N)'), (1, '#ad5600', '^', 'Express (E)')]:
    puntos = X_test.loc[y_test == clase]
    ax.scatter(puntos['peso_kg'], puntos['distancia_km'], c=color, marker=marca, s=25, alpha=0.75, label=nombre)
handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([0], [0], color='black', lw=2)); labels.append('Frontera SVM')
ax.legend(handles, labels, loc='upper right')
ax.set(xlabel='Peso (kg)', ylabel='Distancia (km)', title=f"Frontera de decision SVM | kernel {busqueda.best_params_['svm__kernel']}")
fig.tight_layout(); fig.savefig(SALIDA / 'frontera_decision.png', dpi=170); plt.show()

# %% 7. Simulacion comercial
# Tarifas ficticias en USD: no se proporcionaron tarifas reales.
def simular_envio(peso_kg, distancia_km):
    if not (np.isfinite(peso_kg) and np.isfinite(distancia_km) and 0.2 <= peso_kg <= 30 and 5 <= distancia_km <= 1000):
        raise ValueError('Valores fuera del dominio simulado: 0.2-30 kg y 5-1000 km.')
    paquete = pd.DataFrame({'peso_kg': [peso_kg], 'distancia_km': [distancia_km]})
    clase = int(modelo.predict(paquete)[0])
    tipo = 'Express (E)' if clase else 'Normal (N)'
    tarifa_normal = 2 + 0.65*peso_kg + 0.025*distancia_km
    tarifa = tarifa_normal * (1.5 if clase else 1.0)
    return {'peso_kg': peso_kg, 'distancia_km': distancia_km, 'prioridad': tipo,
            'tarifa_simulada_usd': round(tarifa, 2),
            'accion': 'Priorizar despacho' if clase else 'Programar despacho normal'}
for p, d in [(2, 650), (15, 80), (8, 420)]:
    print(simular_envio(p, d))

def simulacion_interactiva():
    while True:
        entrada = input('Peso en kg (o salir): ').strip()
        if entrada.lower() == 'salir':
            break
        try:
            p = float(entrada.replace(',', '.'))
            d = float(input('Distancia en km: ').replace(',', '.'))
            print(simular_envio(p, d))
        except ValueError as e:
            print('Dato invalido:', e)

# %% 8. Guardado del modelo y del informe
joblib.dump(modelo, SALIDA / 'svm_envios.joblib')
resumen = [ '# Proyecto 6 - Empresa de envios y prioridades', '',
    '## Metodologia',
    'Dataset sintetico de 1.000 envios; peso y distancia son los unicos atributos. La etiqueta se genera mediante una politica ficticia probabilistica. Division estratificada 80/20, escalado dentro del pipeline y GridSearchCV de 5 folds. Se selecciona por F1 macro, considerando ambas clases por igual.', '',
    f'Clases: {df.prioridad.value_counts().to_dict()}. Entrenamiento: {len(X_train)}. Prueba: {len(X_test)}.', '',
    '## Resultados', f'Configuraciones: {len(resultados_cv)}. Mejor configuracion: {busqueda.best_params_}. F1 macro CV: {busqueda.best_score_:.4f}.', '',
    *[f'- {k}: {v:.2%}' for k, v in metricas.items()], '',
    f'Matriz de confusion (filas reales, columnas predichas; orden N, E): {matriz.tolist()}.', '',
    '![Matriz de confusion](matriz_confusion.png)', '',
    '![Frontera de decision](frontera_decision.png)', '',
    '## Conclusiones',
    f"El kernel {busqueda.best_params_['svm__kernel']} obtuvo el mejor F1 macro medio dentro de la rejilla estudiada. El rendimiento en prueba mide la capacidad de aproximar la politica sintetica, no la capacidad de predecir urgencia real. La simulacion clasifica y recomienda una accion operativa; sus tarifas son ilustrativas. Para uso real se requieren datos historicos etiquetados y validacion externa.", '',
    'Fuente del enunciado: Proyecto Aprendizaje Supervisado, PUCE Ibarra, proyecto 6 (pagina 2) y entregables (pagina 3).']
(SALIDA / 'informe.md').write_text('\n'.join(resumen), encoding='utf-8')
print('Archivos generados en:', SALIDA.resolve())
