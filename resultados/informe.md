# Proyecto 6 - Empresa de envios y prioridades

## Metodologia
Dataset sintetico de 1.000 envios; peso y distancia son los unicos atributos. La etiqueta se genera mediante una politica ficticia probabilistica. Division estratificada 80/20, escalado dentro del pipeline y GridSearchCV de 5 folds. Se selecciona por F1 macro, considerando ambas clases por igual.

Clases: {'N': 611, 'E': 389}. Entrenamiento: 800. Prueba: 200.

## Resultados
Configuraciones: 72. Mejor configuracion: {'svm__C': 10, 'svm__class_weight': None, 'svm__coef0': 1, 'svm__degree': 2, 'svm__gamma': 0.1, 'svm__kernel': 'poly'}. F1 macro CV: 0.8594.

- accuracy: 84.00%
- precision_express: 83.82%
- recall_express: 73.08%
- f1_express: 78.08%
- f1_macro: 82.74%

Matriz de confusion (filas reales, columnas predichas; orden N, E): [[111, 11], [21, 57]].

![Matriz de confusion](matriz_confusion.png)

![Frontera de decision](frontera_decision.png)

## Conclusiones
El kernel poly obtuvo el mejor F1 macro medio dentro de la rejilla estudiada. El rendimiento en prueba mide la capacidad de aproximar la politica sintetica, no la capacidad de predecir urgencia real. La simulacion clasifica y recomienda una accion operativa; sus tarifas son ilustrativas. Para uso real se requieren datos historicos etiquetados y validacion externa.

Fuente del enunciado: Proyecto Aprendizaje Supervisado, PUCE Ibarra, proyecto 6 (pagina 2) y entregables (pagina 3).