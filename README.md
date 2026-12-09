# ¿Quien aprueba?

Proyecto educativo de terminal para Fundamentos de Inteligencia Artificial. El
programa entrena un arbol de decision con el conjunto **Student Performance**
 predice la clase de siete personajes ficticios y ofrece un cuestionario
de diez preguntas. No utiliza interfaces graficas ni servicios web al ejecutarse.

## Problema y objetivos

El proyecto muestra, con un ejemplo reproducible, como un modelo de aprendizaje
automatico supervisado usa datos academicos para estimar una categoria:
**Aprobado** (`G3 >= 10`) o **Reprobado** (`G3 < 10`).

Objetivo general: construir y explicar un clasificador educativo que se ejecuta
en la terminal.

Objetivos especificos:

- Preparar datos tabulares publicos y evitar usar la calificacion final como entrada.
- Entrenar y guardar un `DecisionTreeClassifier`.
- Medir y comparar el modelo con un `DummyClassifier`.
- Mostrar predicciones con probabilidades estimadas y reforzar conceptos de IA
  mediante un cuestionario.

## Paradigma y algoritmo

Se utiliza aprendizaje automatico supervisado: cada ejemplo de entrenamiento
tiene una etiqueta derivada de la calificacion final. El algoritmo principal es
`DecisionTreeClassifier` de Scikit-learn, limitado a profundidad 4 para mantener
el arbol explicable y controlar su complejidad, con `random_state=42`.

Las variables de entrada son `G1`, `G2`, `studytime`, `failures` y `absences`.
`G3` se convierte en la etiqueta de clase y **no se incluye entre las entradas**,
para evitar fuga de informacion. La probabilidad que se muestra es la estimacion
del arbol para su clase predicha; no es una garantia ni una medida de certeza
calibrada.

## Datos

`data/student-mat.csv` es el archivo `student-mat.csv` del conjunto Student
Performance, obtenido de
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance).
El archivo contiene datos de estudiantes en materias de Matemáticas y Portugués;
este proyecto utiliza el archivo de Matemáticas. Las variables y la definicion
de aprobado son una simplificacion didactica, no un criterio oficial para otras
asignaturas.

Los registros se dividen en entrenamiento y prueba (80/20), con
`random_state=42` y estratificacion por clase. Se calculan Accuracy, Precision,
Recall, F1-score y matriz de confusion para el arbol y para una linea base
`DummyClassifier(strategy="most_frequent")`. Las metricas se calculan al ejecutar
el programa o las pruebas; no se fijan ni inventan resultados en este documento.

Los siete personajes son ficticios e independientes del CSV usado para entrenar.
Sus datos no se agregan al conjunto de entrenamiento. Las tres pruebas de perfil
(buen rendimiento, bajo rendimiento e intermedio) tambien son entradas separadas
y sus resultados se obtienen del modelo entrenado.

## Requisitos

- Python 3.11 o posterior.
- Conexion a Internet solo para la instalacion inicial de dependencias si no estan
  disponibles en el equipo. El programa utiliza el CSV local y no necesita red
  para ejecutarse.

## Instalacion y ejecucion en la terminal de VS Code

1. Abre en Visual Studio Code la carpeta `QUIEN_LOGRA_APROBAR`.
2. Abre **Terminal > Nueva terminal**.
3. Crea y activa un entorno virtual (Windows PowerShell):

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   Si `py` no esta disponible, utiliza `python` en su lugar. Si PowerShell
   bloquea la activacion, selecciona el interprete `.venv` desde VS Code o usa
   `.\.venv\Scripts\python.exe` en los siguientes comandos.

4. Instala las dependencias:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Inicia el juego:

   ```powershell
   python main.py
   ```

   Al iniciar, el programa valida el CSV, divide los datos, entrena el modelo y
   guarda el clasificador en `models/modelo_ia.pkl`. Despues muestra el menu
   interactivo. Sigue las instrucciones numeradas para analizar perfiles,
   responder el cuestionario, revisar la evaluacion o salir.

6. Ejecuta las pruebas desde la misma carpeta:

   ```powershell
   python -m unittest discover -s tests -v
   ```

## Evaluacion y estructura

`modelo.py` valida datos, prepara las particiones, entrena y guarda el modelo.
`evaluacion.py` calcula las metricas, compara con el clasificador base y genera
las predicciones de los tres perfiles de prueba. `main.py` implementa el menu y
el cuestionario. La carpeta `tests/` contiene pruebas de metricas, perfiles,
validacion y opciones del menu.

```text
QUIEN_LOGRA_APROBAR/
|-- main.py
|-- modelo.py
|-- evaluacion.py
|-- requirements.txt
|-- README.md
|-- data/
|   `-- student-mat.csv
|-- models/
|   `-- modelo_ia.pkl      
`-- tests/
    `-- test_proyecto.py
```

## Limitaciones y consideraciones eticas

- Los siete estudiantes del juego son personajes ficticios; no representan a
  personas reales.
- Los datos publicos se utilizan exclusivamente con fines academicos y el modelo
  es una demostracion. UCI documenta datos de estudiantes de Matemáticas y
  Portugués: **no es un predictor validado especificamente para nuestra
  asignatura** ni para una poblacion local.
- Las predicciones no deben utilizarse para calificar, sancionar ni tomar
  decisiones reales sobre estudiantes. El modelo puede equivocarse y reflejar
  sesgos o limitaciones de los datos.

