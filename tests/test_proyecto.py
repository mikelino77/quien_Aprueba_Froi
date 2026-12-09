import contextlib
import io
import unittest
from unittest.mock import patch

from evaluacion import evaluar_modelo, evaluar_perfiles
from main import main
from modelo import (
    RUTA_MODELO,
    VARIABLES_ENTRADA,
    cargar_modelo,
    predecir_estudiante,
    validar_estudiante,
)


class PruebasProyecto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resultados = evaluar_modelo()
        cls.modelo = cls.resultados["modelo"]

    def test_metricas_reales_y_modelo_guardado(self):
        self.assertTrue(RUTA_MODELO.is_file())
        modelo_guardado = cargar_modelo()
        self.assertEqual(list(modelo_guardado.feature_names_in_), VARIABLES_ENTRADA)
        self.assertGreater(self.resultados["cantidad_entrenamiento"], 0)
        self.assertGreater(self.resultados["cantidad_prueba"], 0)
        for nombre in ("arbol", "base"):
            metricas = self.resultados[nombre]
            for clave in ("accuracy", "precision", "recall", "f1"):
                self.assertGreaterEqual(metricas[clave], 0.0)
                self.assertLessEqual(metricas[clave], 1.0)
            self.assertEqual(
                sum(sum(fila) for fila in metricas["matriz_confusion"]),
                self.resultados["cantidad_prueba"],
            )

    def test_tres_perfiles_generan_predicciones_del_modelo(self):
        predicciones = evaluar_perfiles(self.modelo)
        self.assertEqual(len(predicciones), 3)
        for perfil in predicciones:
            self.assertIn(perfil["clasificacion"], ("Aprobado", "Reprobado"))
            self.assertGreaterEqual(perfil["probabilidad"], 0.0)
            self.assertLessEqual(perfil["probabilidad"], 1.0)

    def test_limites_validos_y_prediccion(self):
        estudiante = {
            "G1": 0,
            "G2": 20,
            "studytime": 1,
            "failures": 0,
            "absences": 0,
        }
        validar_estudiante(estudiante)
        clasificacion, probabilidad = predecir_estudiante(self.modelo, estudiante)
        self.assertIn(clasificacion, ("Aprobado", "Reprobado"))
        self.assertGreaterEqual(probabilidad, 0.0)
        self.assertLessEqual(probabilidad, 1.0)

    def test_rechaza_datos_invalidos(self):
        base = {
            "G1": 12,
            "G2": 13,
            "studytime": 2,
            "failures": 0,
            "absences": 1,
        }
        casos = [
            {},
            dict(base, G1=21),
            dict(base, studytime=0),
            dict(base, failures=-1),
            dict(base, failures=0.5),
            dict(base, absences=-1),
            dict(base, absences=1.5),
            dict(base, G2=float("nan")),
        ]
        for estudiante in casos:
            with self.subTest(estudiante=estudiante):
                with self.assertRaises(ValueError):
                    validar_estudiante(estudiante)

    def test_menu_permite_usar_todas_las_opciones_y_salir(self):
        respuestas = ["x", "7", "1", "2", "2", "3", "4"]
        respuestas.extend(["a"] * 10)
        respuestas.extend(["5", "6"])
        salida = io.StringIO()
        with patch("builtins.input", side_effect=respuestas):
            with contextlib.redirect_stdout(salida):
                main()
        texto = salida.getvalue()
        for esperado in (
            "Escribe un numero entero.",
            "Elige un numero entre 1 y 6.",
            "Estudiantes ficticios",
            "Mateo Ruiz: ",
            "Analisis de los siete perfiles",
            "Puntaje:",
            "DummyClassifier",
            "Gracias por jugar",
        ):
            self.assertIn(esperado, texto)
        self.assertEqual(list(self.modelo.feature_names_in_), VARIABLES_ENTRADA)


if __name__ == "__main__":
    unittest.main()
