"""Juego educativo de prediccion academica para la terminal."""

from typing import Any, Dict

from evaluacion import evaluar_modelo, evaluar_perfiles, mostrar_metricas
from modelo import predecir_estudiante


ESTUDIANTES = [
    {
        "nombre": "Naomi",
        "G1": 17,
        "G2": 18,
        "studytime": 3,
        "failures": 0,
        "absences": 2,
    },
    {
        "nombre": "Hector",
        "G1": 15,
        "G2": 16,
        "studytime": 2,
        "failures": 0,
        "absences": 3,
    },
    {
        "nombre": "Vannia",
        "G1": 18,
        "G2": 17,
        "studytime": 4,
        "failures": 0,
        "absences": 0,
    },
    {
        "nombre": "Alejandro",
        "G1": 14,
        "G2": 15,
        "studytime": 3,
        "failures": 0,
        "absences": 4,
    },
    {
        "nombre": "Julio",
        "G1": 16,
        "G2": 14,
        "studytime": 2,
        "failures": 0,
        "absences": 5,
    },
    {
        "nombre": "Aaron",
        "G1": 6,
        "G2": 5,
        "studytime": 1,
        "failures": 2,
        "absences": 15,
    },
    {
        "nombre": "Vicente",
        "G1": 8,
        "G2": 7,
        "studytime": 1,
        "failures": 3,
        "absences": 12,
    },
]


PREGUNTAS = [
    (
        "Que describe mejor la inteligencia artificial?",
        [
            "Sistemas capaces de realizar tareas que suelen requerir inteligencia humana",
            "Unicamente robots con forma humana",
            "Cualquier programa que almacena archivos",
        ],
        "a",
        "La IA permite que sistemas realicen tareas como aprender, razonar o reconocer patrones.",
    ),
    (
        "Que es Machine Learning?",
        [
            "Una forma de comprimir archivos",
            "Un metodo para que los sistemas aprendan patrones a partir de datos",
            "Un lenguaje de programacion",
        ],
        "b",
        "Machine Learning aprende patrones desde datos para realizar tareas o predicciones.",
    ),
    (
        "Que caracteriza al aprendizaje supervisado?",
        [
            "Entrena con ejemplos que incluyen la respuesta correcta",
            "No utiliza datos",
            "Agrupa datos sin etiquetas conocidas",
        ],
        "a",
        "En aprendizaje supervisado, cada ejemplo de entrenamiento tiene una etiqueta objetivo.",
    ),
    (
        "Que busca el aprendizaje no supervisado?",
        [
            "Predecir siempre una nota final conocida",
            "Encontrar estructura o grupos sin etiquetas objetivo",
            "Memorizar las respuestas del usuario",
        ],
        "b",
        "El aprendizaje no supervisado busca patrones o grupos sin respuestas etiquetadas.",
    ),
    (
        "Como toma decisiones un arbol de decision?",
        [
            "Siguiendo divisiones y reglas basadas en las variables",
            "Eligiendo resultados al azar en todos los casos",
            "Convirtiendo cada dato en una imagen",
        ],
        "a",
        "El arbol separa los ejemplos mediante condiciones sobre las variables de entrada.",
    ),
    (
        "Que es una red neuronal artificial?",
        [
            "Un conjunto de carpetas conectadas",
            "Un modelo con unidades conectadas que transforma informacion",
            "Una lista de calificaciones ordenada",
        ],
        "b",
        "Las redes neuronales combinan unidades conectadas para aprender representaciones.",
    ),
    (
        "Para que sirven los datos de entrenamiento?",
        [
            "Para ajustar el modelo y aprender relaciones",
            "Para reemplazar las pruebas del modelo",
            "Para garantizar que nunca se equivoque",
        ],
        "a",
        "El modelo utiliza los datos de entrenamiento para ajustar sus reglas o parametros.",
    ),
    (
        "Que hace una tarea de clasificacion?",
        [
            "Asigna una categoria a un ejemplo",
            "Ordena archivos por tamano",
            "Calcula siempre una cantidad continua",
        ],
        "a",
        "La clasificacion predice una etiqueta o categoria, como aprobado o reprobado.",
    ),
    (
        "Que es una prediccion de un modelo?",
        [
            "Una garantia de lo que ocurrira",
            "Una estimacion basada en patrones aprendidos",
            "Un dato historico que nunca cambia",
        ],
        "b",
        "La prediccion es una estimacion del modelo y puede ser incorrecta.",
    ),
    (
        "Cual es una practica etica al usar IA con estudiantes?",
        [
            "Usar predicciones automaticamente para decidir su futuro",
            "Ocultar que se estan analizando datos",
            "Proteger la privacidad y no usar el modelo como unica base para decisiones reales",
        ],
        "c",
        "La IA puede tener errores y sesgos; se deben proteger los datos y mantener supervision humana.",
    ),
]


def mostrar_estudiantes() -> None:
    print("\nEstudiantes ficticios:")
    for indice, estudiante in enumerate(ESTUDIANTES, start=1):
        print(
            "{:d}. {} | G1={} G2={} studytime={} failures={} absences={}".format(
                indice,
                estudiante["nombre"],
                estudiante["G1"],
                estudiante["G2"],
                estudiante["studytime"],
                estudiante["failures"],
                estudiante["absences"],
            )
        )
    print("studytime: 1 (<2 h), 2 (2-5 h), 3 (5-10 h), 4 (>10 h) por semana.")


def mostrar_prediccion(modelo: Any, estudiante: Dict[str, Any]) -> None:
    clasificacion, probabilidad = predecir_estudiante(modelo, estudiante)
    print(
        "{}: {} (probabilidad estimada para esa clase: {:.1%}; no es certeza)".format(
            estudiante["nombre"], clasificacion, probabilidad
        )
    )


def pedir_numero(mensaje: str, minimo: int, maximo: int) -> int:
    while True:
        respuesta = input(mensaje).strip()
        try:
            numero = int(respuesta)
        except ValueError:
            print("Escribe un numero entero.")
            continue
        if minimo <= numero <= maximo:
            return numero
        print("Elige un numero entre {} y {}.".format(minimo, maximo))


def jugar_cuestionario() -> None:
    puntos = 0
    print("\nCuestionario: responde a, b o c.")
    for numero, (pregunta, opciones, correcta, explicacion) in enumerate(
        PREGUNTAS, start=1
    ):
        print("\n{}. {}".format(numero, pregunta))
        for letra, opcion in zip(("a", "b", "c"), opciones):
            print("  {}) {}".format(letra, opcion))
        respuesta = input("Tu respuesta: ").strip().lower()
        if respuesta == correcta:
            puntos += 1
            print("Correcto. " + explicacion)
        else:
            print("Incorrecto. " + explicacion)
    print("\nPuntaje: {}/{}.".format(puntos, len(PREGUNTAS)))
    print("El puntaje no modifica las calificaciones ni las predicciones.")


def mostrar_evaluacion(resultados: Dict[str, Any]) -> None:
    print(
        "\nDatos de prueba: {} registros de entrenamiento y {} registros de prueba.".format(
            resultados["cantidad_entrenamiento"], resultados["cantidad_prueba"]
        )
    )
    print("\nArbol de decision:")
    mostrar_metricas(resultados["arbol"])
    print("\nDummyClassifier (linea base, clase mayoritaria):")
    mostrar_metricas(resultados["base"])
    print("\nPruebas representativas con el modelo entrenado:")
    for perfil in evaluar_perfiles(resultados["modelo"]):
        print(
            "  {}: {} (probabilidad estimada: {:.1%}; no es certeza)".format(
                perfil["nombre"],
                perfil["clasificacion"],
                perfil["probabilidad"],
            )
        )


def main() -> None:
    print("QUIEN LOGRA APROBAR?")
    print("Entrenando y evaluando el modelo con los datos publicos de UCI...")
    resultados = evaluar_modelo()
    modelo = resultados["modelo"]

    while True:
        print(
            "\n1. Ver los siete estudiantes"
            "\n2. Analizar un estudiante con IA"
            "\n3. Analizar a todos los estudiantes"
            "\n4. Jugar cuestionario de inteligencia artificial"
            "\n5. Ver resultados y evaluacion del modelo"
            "\n6. Salir"
        )
        opcion = pedir_numero("Selecciona una opcion: ", 1, 6)

        if opcion == 1:
            mostrar_estudiantes()
        elif opcion == 2:
            mostrar_estudiantes()
            indice = pedir_numero("Numero del estudiante a analizar: ", 1, 7)
            mostrar_prediccion(modelo, ESTUDIANTES[indice - 1])
        elif opcion == 3:
            print("\nAnalisis de los siete perfiles:")
            for estudiante in ESTUDIANTES:
                mostrar_prediccion(modelo, estudiante)
        elif opcion == 4:
            jugar_cuestionario()
        elif opcion == 5:
            mostrar_evaluacion(resultados)
        else:
            print("Gracias por jugar. Hasta luego.")
            return


if __name__ == "__main__":
    main()
