# Procesamiento Avanzado de Señales aplicado a People Analytics

Proyecto universitario orientado a la modelización y análisis de **productividad, síndrome de desgaste profesional (*burnout*) y desvinculaciones tempranas (renuncias)** mediante técnicas de procesamiento digital de señales (DSP) sobre series temporales de actividad laboral.

---

## Objetivo del Proyecto

El propósito principal de este trabajo es tratar los registros discretos y asincrónicos del comportamiento organizacional como **señales temporales complejas**. A partir de dos fuentes complementarias de actividad laboral:

1. **Dinámica de comunicación corporativa**: Series de tráfico e interacción extraídas del **Enron Email Corpus**.
2. **Producción técnica de software**: Flujo de contribuciones y actividad en repositorios mediante historiales de **commits de GitHub**.

Se busca extraer patrones subyacentes, ciclos circadianos/semanales, degradación de regularidad y eventos anómalos asociados al agotamiento laboral o la salida inminente de colaboradores.

---

## Metodología y Pipeline de Procesamiento

El flujo de análisis transforma eventos puntuales e irregulares en representaciones temporales y frecuenciales continuas a través de las siguientes etapas:

1. **Acondicionamiento, Remuestreo Uniforme e Interpolación**:
   - Conversión de marcas de tiempo discretas (eventos de correo y commits) a grillas equiespaciadas.
   - Tratamiento de datos faltantes e intervalos de inactividad mediante técnicas de interpolación temporal para garantizar una frecuencia de muestreo ($f_s$) constante.

2. **Filtrado Digital (FIR / IIR)**:
   - Diseño e implementación de filtros de Respuesta al Impulso Finita (**FIR**) y Respuesta al Impulso Infinita (**IIR**).
   - Separación de componentes de tendencia de largo plazo, ciclos estacionales y atenuación de ruido de alta frecuencia propio de la variabilidad diaria.

3. **Análisis Espectral (FFT)**:
   - Aplicación de la Transformada Rápida de Fourier (**FFT**) y estimación de la Densidad Espectral de Potencia (PSD).
   - Identificación de periodicidades dominantes (ritmos diarios, semanales y mensuales) en los hábitos de trabajo y comunicación.

4. **Descomposición Tiempo-Frecuencia (Wavelets + Entropía Espectral)**:
   - Análisis multirresolución mediante Transformada Wavelet Continua y Discreta (**CWT / DWT**) para capturar fenómenos no estacionarios y transitorios locales.
   - Cálculo de la **Entropía Espectral** a lo largo del tiempo como indicador del grado de desorden, fragmentación de la jornada o pérdida de ritmicidad (*burnout*).

5. **Correlación Cruzada**:
   - Evaluación del acoplamiento y desfasaje temporal (*lag*) entre las señales de comunicación y las señales de producción técnica.

6. **Detección de Anomalías por Residuos**:
   - Descomposición de la señal observada frente a su modelo filtrado/reconstruido.
   - Análisis estadístico de los residuos para detectar quiebres estructurales, picos de sobrecarga o caídas abruptas previas a una renuncia.

---

## Estructura del Repositorio

```text
signal-people-analytics/
├── data/
│   ├── raw/            # Datos crudos originales (Enron Corpus, logs de GitHub) [Ignorado en Git]
│   └── processed/      # Series temporales remuestreadas, filtradas y features [Ignorado en Git]
├── notebooks/          # Notebooks interactivos de exploración, diseño de filtros y visualización
├── src/                # Módulos y funciones reutilizables de procesamiento de señales
│   └── __init__.py
├── .gitignore          # Reglas de exclusión para datos, entornos y archivos temporales
├── requirements.txt    # Dependencias del entorno científico de Python
└── README.md           # Documentación general del proyecto
```

---

## Instalación y Configuración

1. **Crear y activar un entorno virtual**:
   ```bash
   python -m venv .venv
   # En Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # En Linux / macOS:
   source .venv/bin/activate
   ```

2. **Instalar las dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Iniciar Jupyter Notebook / Lab**:
   ```bash
   jupyter notebook
   ```
