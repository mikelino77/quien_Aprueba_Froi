"""Carga, valida y entrena el modelo de aprobacion."""

from pathlib import Path
from typing import Any, Mapping, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DIRECTORIO_PROYECTO = Path(__file__).resolve().parent
RUTA_DATOS = DIRECTORIO_PROYECTO / "data" / "student-mat.csv"
RUTA_MODELO = DIRECTORIO_PROYECTO / "models" / "modelo_ia.pkl"
VARIABLES_ENTRADA = ["G1", "G2", "studytime", "failures", "absences"]
VARIABLE_OBJETIVO = "G3"
NOMBRES_CLASES = {0: "Reprobado", 1: "Aprobado"}
RANDOM_STATE = 42


def validar_estudiante(estudiante: Mapping[str, Any]) -> None:
    """Valida las cinco variables que recibe el clasificador."""
    faltantes = [nombre for nombre in VARIABLES_ENTRADA if nombre not in estudiante]
    if faltantes:
        raise ValueError("Faltan variables requeridas: " + ", ".join(faltantes))

    valores = {}
    for nombre in VARIABLES_ENTRADA:
        try:
            valor = float(estudiante[nombre])
        except (TypeError, ValueError):
            raise ValueError("{} debe ser un numero.".format(nombre))
        if not np.isfinite(valor):
            raise ValueError("{} debe ser un numero finito.".format(nombre))
        valores[nombre] = valor

    for nombre in ("G1", "G2"):
        if not 0 <= valores[nombre] <= 20:
            raise ValueError("{} debe estar entre 0 y 20.".format(nombre))
    if valores["studytime"] not in (1, 2, 3, 4):
        raise ValueError("studytime debe ser un valor entero entre 1 y 4.")
    if valores["failures"] < 0 or not valores["failures"].is_integer():
        raise ValueError("failures debe ser un entero no negativo.")
    if valores["absences"] < 0 or not valores["absences"].is_integer():
        raise ValueError("absences debe ser un entero no negativo.")


def cargar_datos(ruta: Path = RUTA_DATOS) -> pd.DataFrame:
    """Lee y valida el CSV original de UCI, separado por punto y coma."""
    if not ruta.is_file():
        raise FileNotFoundError("No se encontro el conjunto de datos: {}".format(ruta))

    datos = pd.read_csv(ruta, sep=";")
    requeridas = VARIABLES_ENTRADA + [VARIABLE_OBJETIVO]
    faltantes = [nombre for nombre in requeridas if nombre not in datos.columns]
    if faltantes:
        raise ValueError("Faltan columnas requeridas en el CSV: " + ", ".join(faltantes))
    if datos.empty:
        raise ValueError("El conjunto de datos no contiene registros.")

    datos = datos[requeridas].copy()
    for nombre in requeridas:
        datos[nombre] = pd.to_numeric(datos[nombre], errors="coerce")
    if datos[requeridas].isnull().any().any():
        raise ValueError("El conjunto de datos contiene valores faltantes o no numericos.")
    if not np.isfinite(datos[requeridas].to_numpy(dtype=float)).all():
        raise ValueError("El conjunto de datos contiene valores no finitos.")

    for nombre in ("G1", "G2", VARIABLE_OBJETIVO):
        if not datos[nombre].between(0, 20).all():
            raise ValueError("{} debe estar entre 0 y 20 en el CSV.".format(nombre))
    if not datos["studytime"].isin((1, 2, 3, 4)).all():
        raise ValueError("studytime debe contener valores entre 1 y 4.")
    for nombre in ("failures", "absences"):
        if (datos[nombre] < 0).any():
            raise ValueError("{} no puede ser negativo.".format(nombre))
        if not datos[nombre].mod(1).eq(0).all():
            raise ValueError("{} debe contener valores enteros.".format(nombre))
    if datos[VARIABLE_OBJETIVO].ge(10).nunique() != 2:
        raise ValueError("Se requieren ejemplos de ambas clases de aprobacion.")
    return datos


def preparar_particiones(
    datos: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Convierte G3 en una etiqueta y separa datos con estratificacion."""
    X = datos[VARIABLES_ENTRADA]
    y = datos[VARIABLE_OBJETIVO].ge(10).astype(int)
    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("Se requieren al menos dos registros de cada clase.")
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def entrenar_y_guardar(
    X_entrenamiento: pd.DataFrame,
    y_entrenamiento: pd.Series,
    ruta_modelo: Path = RUTA_MODELO,
) -> DecisionTreeClassifier:
    """Entrena el arbol y guarda el clasificador entrenado con joblib."""
    modelo = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
    modelo.fit(X_entrenamiento, y_entrenamiento)
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, ruta_modelo)
    return modelo


def cargar_modelo(ruta_modelo: Path = RUTA_MODELO) -> DecisionTreeClassifier:
    """Carga el modelo previamente entrenado."""
    if not ruta_modelo.is_file():
        raise FileNotFoundError(
            "No existe el modelo entrenado. Ejecute main.py para generarlo."
        )
    return joblib.load(ruta_modelo)


def predecir_estudiante(
    modelo: DecisionTreeClassifier, estudiante: Mapping[str, Any]
) -> Tuple[str, float]:
    """Retorna la clase predicha y su probabilidad estimada."""
    validar_estudiante(estudiante)
    entrada = pd.DataFrame(
        [[float(estudiante[nombre]) for nombre in VARIABLES_ENTRADA]],
        columns=VARIABLES_ENTRADA,
    )
    clase = int(modelo.predict(entrada)[0])
    probabilidades = modelo.predict_proba(entrada)[0]
    indice_clase = list(modelo.classes_).index(clase)
    return NOMBRES_CLASES[clase], float(probabilidades[indice_clase])
