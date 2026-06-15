Ficha Técnica Breve

Proyecto Final Integrador MLOps



Nombre del proyecto: API Predictiva de Churn con Motor de Decisión Operativa

Autor: Oscar Armando Loayza San Miguel

Módulo: ML-Ops y Puesta en Producción

Repositorio: https://github.com/oscarloayza/proyecto_churn_mlops/tree/proyecto-final-integrador

Rama de trabajo: proyecto-final-integrador

Modelo utilizado: modelo\_churn\_v1.joblib

Framework principal: FastAPI

Contenerización: Docker

 

1\.	Descripción General del Proyecto:



El proyecto consiste en una API predictiva de churn desarrollada con FastAPI, capaz de recibir datos básicos de un cliente y estimar el riesgo de abandono. La solución carga un modelo de Machine Learning serializado, valida las entradas, devuelve una predicción en formato JSON y expone endpoints para verificar el estado del servicio, consultar métricas y documentar la política de decisión operativa.



La API fue ejecutada tanto en entorno local como dentro de un contenedor Docker, verificando que el servicio sea reproducible y portable.



2\.	Mejora Técnica Incorporada:



La mejora técnica diferenciadora incorporada fue un Motor de Decisión Operativa para Riesgo de Churn.

Esta mejora permite que la API no solo devuelva una predicción técnica como alto\_riesgo o bajo\_riesgo, sino que además transforme esa salida en una recomendación accionable para la gestión operativa.

La respuesta enriquecida de /predict incluye:

•	nivel\_riesgo: bajo, medio, alto o crítico.

•	recomendacion: orientación general para la gestión del cliente.

•	accion\_operativa: acción concreta sugerida.

•	requiere\_revision\_manual: indicador booleano para casos críticos.

•	motivo\_decision: explicación breve del criterio aplicado.

•	alertas\_datos: valores fuera del rango histórico.

También se incorporó el endpoint:

GET /decision-policy

Este endpoint expone los umbrales usados para clasificar el riesgo y las acciones sugeridas para cada nivel.



3\.	Endpoints principales:



Endpoint	Método	Función

/	GET	Verifica que la API responde.

/health	GET	Verifica el estado del modelo, monitoreo y mejora operativa.

/info	GET	Muestra información general del servicio.

/metrics	GET	Muestra métricas acumuladas de uso y monitoreo.

/decision-policy	GET	Expone la política de decisión operativa.

/predict	POST	Recibe datos del cliente y devuelve predicción enriquecida.

/docs	GET	Permite probar la API desde Swagger.



4\.	Ejemplo de predicción crítica



Entrada enviada a /predict:



{

&#x20; "antiguedad": 180,

&#x20; "cargo\_mensual": 600,

&#x20; "reclamos": 20

}



Respuesta esperada:



{

&#x20; "prediccion": "alto\_riesgo",

&#x20; "probabilidad": 1,

&#x20; "nivel\_riesgo": "critico",

&#x20; "recomendacion": "Revisar manualmente el caso antes de tomar una decisión automática.",

&#x20; "accion\_operativa": "Escalar a un analista de retención y validar los datos de entrada.",

&#x20; "requiere\_revision\_manual": true,

&#x20; "motivo\_decision": "El cliente presenta alta probabilidad de churn y valores fuera del rango histórico. Esto puede representar un caso crítico o una señal inicial de drift.",

&#x20; "version\_modelo": "modelo\_churn\_v1",

&#x20; "autor": "Oscar Armando Loayza San Miguel",

&#x20; "alertas\_datos": \[

&#x20;   "antiguedad=180 fuera del rango histórico \[1, 72]",

&#x20;   "cargo\_mensual=600.0 fuera del rango histórico \[20.0, 150.0]",

&#x20;   "reclamos=20 fuera del rango histórico \[0, 7]"

&#x20; ]

}



5\.	Monitoreo aplicado



La API incorpora monitoreo básico mediante:

Métrica	Tipo	Señal de alerta	Acción propuesta

Latencia de solicitudes	Técnica	Incremento sostenido del tiempo de respuesta	Revisar recursos del contenedor o carga del servicio.

Errores de validación 422	Técnica	Aumento de solicitudes inválidas	Revisar integración cliente-API y formato de datos enviados.

Predicciones de alto riesgo	Modelo	Aumento inusual de casos alto\_riesgo	Analizar cambios en los datos de entrada.

Solicitudes con anomalías	Modelo / datos	Valores fuera del rango histórico	Evaluar posible drift y revisar calidad de datos.



6\.	Escenario de error o incidente

Escenario seleccionado: solicitud inválida en /predict.



Elemento	Respuesta

Síntoma	La API devuelve error 422 al enviar un valor no permitido.

Posible causa	El cliente envía datos fuera de las reglas de validación técnica, por ejemplo cargo\_mensual = -50.

Forma de detección	Respuesta HTTP 422 en Swagger y aumento del contador errores\_validacion en /metrics.

Evidencia revisada	Respuesta de Swagger, logs de la API y endpoint /metrics.

Acción correctiva	Corregir el formato o rango de los datos enviados.

Acción preventiva	Documentar el esquema esperado y validar datos antes de consumir la API.

7\.	Riesgo de drift identificado

Elemento	Respuesta

Riesgo identificado	Incremento sostenido de clientes con cargos mensuales, antigüedad o reclamos fuera del rango histórico.

Tipo de drift	Data drift.

Impacto	El modelo podría recibir datos diferentes a los usados durante el entrenamiento, reduciendo la confiabilidad de las predicciones.

Señal de alerta 	Aumento sostenido de solicitudes\_con\_anomalias en /metrics.

Respuesta operativa	Revisar datos recientes, analizar distribución de variables y evaluar reentrenamiento del modelo.



8\.	Ejecución con Docker



La API fue reconstruida y ejecutada dentro de Docker mediante una imagen personalizada. Se verificó:



Imagen Docker construida correctamente.

Contenedor activo.

Puerto 8000 publicado.

Endpoint /health operativo.

Endpoint /predict operativo.

Endpoint /decision-policy disponible dentro del contenedor.

Endpoint /metrics mostrando métricas acumuladas.



9\.	Conclusión



El proyecto demuestra una solución MLOps básica pero funcional, integrando entrenamiento de modelo, API predictiva, validación de datos, monitoreo, ejecución en Docker y una mejora técnica propia orientada a la operación. La mejora incorporada permite convertir una predicción técnica en una decisión operativa accionable, facilitando la gestión de clientes con riesgo de abandono y permitiendo detectar casos críticos asociados a datos atípicos o posibles señales iniciales de drift.





