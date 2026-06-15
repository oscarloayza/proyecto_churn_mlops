"""
API predictiva de churn con monitoreo básico y mejora operativa.

Base del proyecto:
1. Logging a archivo y consola.
2. Medición de latencia mediante middleware.
3. Conteo acumulado de solicitudes, errores y predicciones.
4. Detección de valores fuera del rango histórico.
5. Endpoint GET /metrics para consultar métricas acumuladas.

Mejora propia del proyecto final:
- Motor de decisión operativa para riesgo de churn.
- Endpoint GET /decision-policy.
- Respuesta enriquecida en POST /predict con:
  nivel_riesgo, recomendacion, accion_operativa,
  requiere_revision_manual y motivo_decision.
"""

from collections import Counter
from pathlib import Path
from threading import Lock
from time import perf_counter
import logging

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field


# ============================================================
# CONFIGURACIÓN GENERAL DEL PROYECTO
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "modelo_churn_v1.joblib"

LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOGS_DIR / "monitor_api.log"

VERSION_MODELO = "modelo_churn_v1"
AUTOR = "Oscar Armando Loayza San Miguel"


# ============================================================
# RANGOS HISTÓRICOS DE REFERENCIA
# ============================================================

RANGOS_HISTORICOS = {
    "antiguedad": (1, 72),
    "cargo_mensual": (20.0, 150.0),
    "reclamos": (0, 7),
}


# ============================================================
# LOGGING A ARCHIVO Y CONSOLA
# ============================================================

LOGS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger("api_churn")


# ============================================================
# VERIFICACIÓN Y CARGA DEL MODELO
# ============================================================

if not MODEL_PATH.exists():
    raise RuntimeError(
        "No se encontró el modelo serializado. "
        "Ejecute primero: python src\\entrenar_modelo.py"
    )

modelo = joblib.load(MODEL_PATH)
logger.info("Modelo cargado correctamente: %s", VERSION_MODELO)


# ============================================================
# CONTADORES DE MÉTRICAS EN MEMORIA
# ============================================================

metricas = {
    "solicitudes_totales": 0,
    "errores_validacion": 0,
    "errores_internos": 0,
    "predicciones_validas": 0,
    "predicciones_alto_riesgo": 0,
    "predicciones_bajo_riesgo": 0,
    "solicitudes_con_anomalias": 0,
    "latencia_acumulada_ms": 0.0,
    "latencia_maxima_ms": 0.0,
    "codigos_http": Counter(),
}

metricas_lock = Lock()


# ============================================================
# MODELOS DE DATOS Y VALIDACIÓN DE ENTRADAS
# ============================================================

class ClienteEntrada(BaseModel):
    """
    Datos requeridos por POST /predict.

    Los límites técnicos son más amplios que los rangos históricos.
    Por ejemplo, antiguedad=180 es válido técnicamente, pero genera
    alerta por estar fuera del rango histórico de entrenamiento.
    """

    antiguedad: int = Field(
        ...,
        ge=0,
        le=240,
        description="Antigüedad del cliente expresada en meses",
        examples=[12],
    )
    cargo_mensual: float = Field(
        ...,
        ge=0,
        le=5000,
        description="Cargo mensual del cliente",
        examples=[95.5],
    )
    reclamos: int = Field(
        ...,
        ge=0,
        le=100,
        description="Cantidad de reclamos recientes",
        examples=[3],
    )


class PrediccionSalida(BaseModel):
    """
    Respuesta enriquecida de POST /predict.

    Mejora propia:
    además de la predicción del modelo, incorpora una decisión operativa.
    """

    prediccion: str
    probabilidad: float
    nivel_riesgo: str
    recomendacion: str
    accion_operativa: str
    requiere_revision_manual: bool
    motivo_decision: str
    version_modelo: str
    autor: str
    alertas_datos: list[str]


# ============================================================
# DETECCIÓN DE ANOMALÍAS / SEÑALES INICIALES DE DRIFT
# ============================================================

def detectar_anomalias(datos: ClienteEntrada) -> list[str]:
    """
    Identifica valores permitidos por la API, pero atípicos frente
    al rango histórico usado como referencia del entrenamiento.
    """

    alertas: list[str] = []
    valores = datos.model_dump()

    for variable, valor in valores.items():
        minimo, maximo = RANGOS_HISTORICOS[variable]

        if valor < minimo or valor > maximo:
            alertas.append(
                f"{variable}={valor} fuera del rango histórico "
                f"[{minimo}, {maximo}]"
            )

    return alertas


# ============================================================
# MEJORA PROPIA: MOTOR DE DECISIÓN OPERATIVA
# ============================================================

def clasificar_nivel_riesgo(
    probabilidad: float,
    alertas: list[str],
) -> str:
    """
    Clasifica el nivel de riesgo usando la probabilidad del modelo
    y la presencia de alertas por valores fuera del rango histórico.
    """

    if alertas and probabilidad >= 0.70:
        return "critico"

    if probabilidad >= 0.70:
        return "alto"

    if probabilidad >= 0.40:
        return "medio"

    return "bajo"


def generar_decision_operativa(
    probabilidad: float,
    prediccion: str,
    alertas: list[str],
) -> dict:
    """
    Convierte la salida técnica del modelo en una recomendación operativa.

    Esta es la mejora diferenciadora del proyecto final:
    la API ya no solo predice churn, sino que propone una acción de gestión.
    """

    nivel_riesgo = clasificar_nivel_riesgo(
        probabilidad=probabilidad,
        alertas=alertas,
    )

    if nivel_riesgo == "critico":
        return {
            "nivel_riesgo": nivel_riesgo,
            "recomendacion": (
                "Revisar manualmente el caso antes de tomar una decisión automática."
            ),
            "accion_operativa": (
                "Escalar a un analista de retención y validar los datos de entrada."
            ),
            "requiere_revision_manual": True,
            "motivo_decision": (
                "El cliente presenta alta probabilidad de churn y valores fuera "
                "del rango histórico. Esto puede representar un caso crítico "
                "o una señal inicial de drift."
            ),
        }

    if nivel_riesgo == "alto":
        return {
            "nivel_riesgo": nivel_riesgo,
            "recomendacion": "Aplicar estrategia de retención prioritaria.",
            "accion_operativa": (
                "Contactar al cliente, revisar reclamos recientes y ofrecer plan de retención."
            ),
            "requiere_revision_manual": False,
            "motivo_decision": (
                "La probabilidad estimada supera el umbral de alto riesgo."
            ),
        }

    if nivel_riesgo == "medio":
        return {
            "nivel_riesgo": nivel_riesgo,
            "recomendacion": "Realizar seguimiento preventivo.",
            "accion_operativa": (
                "Monitorear comportamiento del cliente y revisar próximas interacciones."
            ),
            "requiere_revision_manual": False,
            "motivo_decision": (
                "La probabilidad estimada se encuentra en un rango intermedio."
            ),
        }

    return {
        "nivel_riesgo": nivel_riesgo,
        "recomendacion": "Mantener seguimiento regular.",
        "accion_operativa": (
            "No aplicar acción correctiva inmediata; continuar monitoreo normal."
        ),
        "requiere_revision_manual": False,
        "motivo_decision": (
            "La probabilidad estimada se encuentra por debajo del umbral de riesgo relevante."
        ),
    }


# ============================================================
# RESUMEN DE MÉTRICAS
# ============================================================

def resumen_metricas() -> dict:
    """
    Devuelve una copia segura y legible de las métricas acumuladas.
    """

    with metricas_lock:
        total = metricas["solicitudes_totales"]

        latencia_promedio = (
            metricas["latencia_acumulada_ms"] / total
            if total
            else 0.0
        )

        return {
            "version_modelo": VERSION_MODELO,
            "autor": AUTOR,
            "solicitudes_totales": total,
            "errores_validacion": metricas["errores_validacion"],
            "errores_internos": metricas["errores_internos"],
            "predicciones_validas": metricas["predicciones_validas"],
            "predicciones_alto_riesgo": metricas["predicciones_alto_riesgo"],
            "predicciones_bajo_riesgo": metricas["predicciones_bajo_riesgo"],
            "solicitudes_con_anomalias": metricas["solicitudes_con_anomalias"],
            "latencia_promedio_ms": round(latencia_promedio, 3),
            "latencia_maxima_ms": round(metricas["latencia_maxima_ms"], 3),
            "codigos_http": dict(metricas["codigos_http"]),
        }


# ============================================================
# CREACIÓN DE LA APLICACIÓN FASTAPI
# ============================================================

app = FastAPI(
    title="API de predicción de churn con decisión operativa",
    description=(
        "Servicio académico ML-Ops con predicción, monitoreo, "
        "métricas y recomendación operativa."
    ),
    version="3.0.0",
)


# ============================================================
# MIDDLEWARE PARA MEDIR LATENCIA Y CONTAR SOLICITUDES
# ============================================================

@app.middleware("http")
async def registrar_solicitud(request: Request, call_next):
    """
    Observa todas las solicitudes HTTP procesadas por la API.
    Mide latencia, cuenta códigos HTTP y registra eventos.
    """

    inicio = perf_counter()

    try:
        response = await call_next(request)

    except Exception:
        with metricas_lock:
            metricas["errores_internos"] += 1

        logger.exception(
            "Error interno no controlado en %s",
            request.url.path,
        )
        raise

    latencia_ms = (perf_counter() - inicio) * 1000

    with metricas_lock:
        metricas["solicitudes_totales"] += 1
        metricas["latencia_acumulada_ms"] += latencia_ms
        metricas["latencia_maxima_ms"] = max(
            metricas["latencia_maxima_ms"],
            latencia_ms,
        )
        metricas["codigos_http"][str(response.status_code)] += 1

    logger.info(
        "Solicitud | metodo=%s | ruta=%s | estado=%s | latencia_ms=%.3f",
        request.method,
        request.url.path,
        response.status_code,
        latencia_ms,
    )

    response.headers["X-Process-Time-ms"] = f"{latencia_ms:.3f}"

    return response


# ============================================================
# MANEJO DE ERRORES DE VALIDACIÓN
# ============================================================

@app.exception_handler(RequestValidationError)
async def registrar_error_validacion(
    request: Request,
    exc: RequestValidationError,
):
    """
    Incrementa el contador cuando FastAPI rechaza datos de entrada.
    """

    with metricas_lock:
        metricas["errores_validacion"] += 1

    logger.warning(
        "Error de validación | ruta=%s | detalle=%s",
        request.url.path,
        exc.errors(),
    )

    return await request_validation_exception_handler(request, exc)


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
def inicio() -> dict[str, str]:
    """
    Confirma que el servicio está activo.
    """

    return {
        "mensaje": "Servicio ML-Ops activo",
        "estado": "ok",
        "autor": AUTOR,
    }


@app.get("/health")
def health() -> dict[str, str]:
    """
    Confirma que la API funciona y que el modelo está cargado.
    """

    return {
        "estado": "ok",
        "modelo": VERSION_MODELO,
        "monitoreo": "activo",
        "mejora_operativa": "activa",
    }


@app.get("/info")
def info() -> dict[str, object]:
    """
    Devuelve información general del servicio.
    """

    return {
        "servicio": "API predictiva de churn",
        "autor": AUTOR,
        "version_modelo": VERSION_MODELO,
        "version_api": "3.0.0",
        "variables_entrada": [
            "antiguedad",
            "cargo_mensual",
            "reclamos",
        ],
        "descripcion": (
            "API para predecir probabilidad de abandono de clientes."
        ),
        "mejora_propia": (
            "Motor de decisión operativa para riesgo de churn."
        ),
    }


@app.get("/metrics")
def metrics() -> dict:
    """
    Devuelve las métricas acumuladas desde que se inició la API.
    """

    return resumen_metricas()


@app.get("/decision-policy")
def politica_decision() -> dict:
    """
    Endpoint adicional de la mejora propia.

    Expone los criterios usados para transformar la predicción del modelo
    en una recomendación operativa.
    """

    return {
        "mejora": "Motor de decisión operativa para riesgo de churn",
        "descripcion": (
            "Convierte la predicción del modelo en una recomendación accionable "
            "para apoyar decisiones de retención."
        ),
        "umbrales": {
            "bajo": "probabilidad < 0.40",
            "medio": "0.40 <= probabilidad < 0.70",
            "alto": "probabilidad >= 0.70",
            "critico": "probabilidad >= 0.70 y existen alertas de datos",
        },
        "acciones": {
            "bajo": "Seguimiento regular",
            "medio": "Seguimiento preventivo",
            "alto": "Estrategia de retención prioritaria",
            "critico": "Revisión manual y análisis de posible drift",
        },
        "autor": AUTOR,
        "version_modelo": VERSION_MODELO,
    }


@app.post("/predict", response_model=PrediccionSalida)
def predict(datos: ClienteEntrada) -> PrediccionSalida:
    """
    Recibe datos del cliente y genera una predicción enriquecida.

    Flujo:
    1. Detectar valores fuera del rango histórico.
    2. Preparar datos para el modelo.
    3. Calcular probabilidad de churn.
    4. Clasificar alto_riesgo o bajo_riesgo.
    5. Generar decisión operativa.
    6. Actualizar métricas.
    7. Devolver respuesta enriquecida.
    """

    try:
        alertas = detectar_anomalias(datos)

        X = [[
            datos.antiguedad,
            datos.cargo_mensual,
            datos.reclamos,
        ]]

        probabilidad = float(modelo.predict_proba(X)[0][1])

        etiqueta = (
            "alto_riesgo"
            if probabilidad >= 0.50
            else "bajo_riesgo"
        )

        decision = generar_decision_operativa(
            probabilidad=probabilidad,
            prediccion=etiqueta,
            alertas=alertas,
        )

        with metricas_lock:
            metricas["predicciones_validas"] += 1
            metricas[f"predicciones_{etiqueta}"] += 1

            if alertas:
                metricas["solicitudes_con_anomalias"] += 1

        if alertas:
            logger.warning(
                "Valores fuera de rango histórico: %s",
                alertas,
            )

        logger.info(
            "Predicción | resultado=%s | probabilidad=%.4f | nivel_riesgo=%s | alertas=%s",
            etiqueta,
            probabilidad,
            decision["nivel_riesgo"],
            len(alertas),
        )

        return PrediccionSalida(
            prediccion=etiqueta,
            probabilidad=round(probabilidad, 4),
            nivel_riesgo=decision["nivel_riesgo"],
            recomendacion=decision["recomendacion"],
            accion_operativa=decision["accion_operativa"],
            requiere_revision_manual=decision["requiere_revision_manual"],
            motivo_decision=decision["motivo_decision"],
            version_modelo=VERSION_MODELO,
            autor=AUTOR,
            alertas_datos=alertas,
        )

    except Exception as exc:
        with metricas_lock:
            metricas["errores_internos"] += 1

        logger.exception("No fue posible generar la predicción")

        raise HTTPException(
            status_code=500,
            detail="No fue posible generar la predicción.",
        ) from exc