"""Metricas, comparacion con linea base y pruebas de perfiles ficticios."""

from typing import Any, Dict

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from modelo import (
    RUTA_MODELO,
    cargar_datos,
    entrenar_y_guardar,
    preparar_particiones,
    predecir_estudiante,
)


def calcular_metricas(modelo: Any, X_prueba: Any, y_prueba: Any) -> Dict[str, Any]:
    """Calcula metricas para la clase positiva Aprobado (1)."""
    predicciones = modelo.predict(X_prueba)
    return {
        "accuracy": float(accuracy_score(y_prueba, predicciones)),
        "precision": float(
            precision_score(y_prueba, predicciones, zero_division=0)
        ),
        "recall": float(recall_score(y_prueba, predicciones, zero_division=0)),
        "f1": float(f1_score(y_prueba, predicciones, zero_division=0)),
        "matriz_confusion": confusion_matrix(
            y_prueba, predicciones, labels=[0, 1]
        ).tolist(),
    }


def evaluar_modelo() -> Dict[str, Any]:
    """Entrena, guarda y compara el arbol y el clasificador base."""
    datos = cargar_datos()
    X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = preparar_particiones(
        datos
    )

    arbol = entrenar_y_guardar(X_entrenamiento, y_entrenamiento, RUTA_MODELO)
    base = DummyClassifier(strategy="most_frequent")
    base.fit(X_entrenamiento, y_entrenamiento)

    return {
        "arbol": calcular_metricas(arbol, X_prueba, y_prueba),
        "base": calcular_metricas(base, X_prueba, y_prueba),
        "cantidad_entrenamiento": len(X_entrenamiento),
        "cantidad_prueba": len(X_prueba),
        "modelo": arbol,
    }


def evaluar_perfiles(modelo: Any) -> list:
    """Predice tres casos de prueba; no cambia ni reentrena el modelo."""
    perfiles = [
        {
            "nombre": "Buen rendimiento",
            "G1": 17,
            "G2": 18,
            "studytime": 3,
            "failures": 0,
            "absences": 2,
        },
        {
            "nombre": "Bajo rendimiento",
            "G1": 6,
            "G2": 5,
            "studytime": 1,
            "failures": 2,
            "absences": 15,
        },
        {
            "nombre": "Rendimiento intermedio",
            "G1": 10,
            "G2": 11,
            "studytime": 2,
            "failures": 1,
            "absences": 6,
        },
    ]
    resultados = []
    for perfil in perfiles:
        clasificacion, probabilidad = predecir_estudiante(modelo, perfil)
        resultados.append(
            {
                "nombre": perfil["nombre"],
                "clasificacion": clasificacion,
                "probabilidad": probabilidad,
            }
        )
    return resultados


def mostrar_metricas(metricas: Dict[str, Any]) -> None:
    """Imprime las metricas calculadas sobre el conjunto de prueba."""
    print("  Accuracy:  {:.3f}".format(metricas["accuracy"]))
    print("  Precision: {:.3f}".format(metricas["precision"]))
    print("  Recall:    {:.3f}".format(metricas["recall"]))
    print("  F1-score:  {:.3f}".format(metricas["f1"]))
    print("  Matriz de confusion [filas real 0/1, columnas prediccion 0/1]:")
    for fila in metricas["matriz_confusion"]:
        print("    {}".format(fila))
