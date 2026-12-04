**UNIVERSIDAD AUTÓNOMA DE TAMAULIPAS | FACULTAD DE INGENIERÍA Y CIENCIAS**  
*Maestría en Ciencias e Ingeniería de Datos (MCID 2026-3)*

# PROYECTO FINAL DE MINERÍA DE DATOS
## Modelado Predictivo y Optimización Prescriptiva de Sobreventa (Overbooking) en la Aerolínea STAN-MX

---

## 1. OBJETIVO GENERAL

### Propósito del Proyecto Integrador
Diseñar, implementar y validar una solución integral basada en principios, tareas y técnicas de minería de datos para determinar la política óptima de sobreventa (*overbooking*) por cabina en la aerolínea **STAN-MX**, maximizando el ingreso esperado por vuelo y minimizando las penalizaciones financieras derivadas de la denegación de embarque (*denied boarding*).

---

## 2. DESCRIPCIÓN DEL ESCENARIO Y REGLAS DE NEGOCIO

La gestión de sobreventa (*overbooking*) en el transporte aéreo comercial consiste en comercializar un número controlado de boletos por encima de la capacidad física de la aeronave con el propósito de compensar las cancelaciones de última hora y las inasistencias de pasajeros al momento del abordaje (*no-shows*). La complejidad operativa radica en equilibrar el costo de oportunidad de volar con asientos vacíos frente a las penalizaciones económicas y reputacionales de negar el embarque cuando se presentan más pasajeros que asientos físicos disponibles.

### 2.1 Configuración de la Aeronave, Estructura Tarifaria y Condiciones de Cambio

La aerolínea STAN-MX opera una ruta comercial con aeronaves de **280 asientos físicos** disponibles para venta, distribuidos en dos cabinas y cinco clases tarifarias con precios base, acumulación de millas y restricciones de modificación diferenciadas, tal como se detalla en la siguiente tabla:

| Cabina | Clase | Asientos | Tarifa Base | Millas | Reglas de Cambio y Penalizaciones |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Premium Business** | PB-top | 10 | $1,800 USD | 120% | Cambios de itinerario permitidos en cualquier momento sin penalización. |
| **Premium Business** | PB-plus | 20 | $1,550 USD | 100% | Cambios de itinerario permitidos en cualquier momento sin penalización. |
| **Turista** | top | 50 | $1,150 USD | 70% | Cambios sin costo hasta 24 h antes; cargo administrativo de $150 USD posterior. |
| **Turista** | plus | 100 | $950 USD | 60% | Cambios hasta 24 h antes con multa de $350 USD; sin cambios ni reembolso después. |
| **Turista** | light | 100 | $800 USD | 50% | Cambios hasta 24 h antes con multa de $500 USD; sin cambios ni reembolso después. |

### 2.2 Reglas de Reacomodo Operativo y Penalizaciones por Denegación de Embarque

Cuando al cierre del registro (*check-in*) y abordaje el número de pasajeros que se presentan supera la capacidad física disponible de una cabina, se aplican las siguientes políticas operativas y financieras:

* **Ascenso Operativo (*Operational Upgrade*):** Si se registra un excedente de pasajeros en Cabina Turista y existen asientos físicamente desocupados en Premium Business, la aerolínea puede reubicar a dichos pasajeros en la cabina superior asumiendo un costo operativo de servicio de **$100 USD** por pasajero, evitando la denegación de embarque. Por política comercial estricta, **no está permitido degradar (*downgrade*)** pasajeros de Premium Business a Cabina Turista.
* **Denegación de Embarque (*Denied Boarding / Bumping*):** Si la cabina correspondiente (considerando las posibilidades válidas de ascenso operativo) alcanza el 100% de su ocupación física, cada pasajero excedente al que se le niegue el abordaje genera un costo por compensación, asistencia y reasignación equivalente al **150% del valor pagado por su boleto**, más una penalización fija de **$400 USD** en Cabina Turista o de **$800 USD** en Premium Business.

### 2.3 Programa de Viajero Frecuente

El **85%** de los pasajeros que viajan en STAN-MX se encuentran inscritos en su programa de lealtad, el cual permite registrar sus preferencias de viaje, historial de reservas y acumulación de millas. El programa se estructura en cuatro niveles anuales según el volumen de vuelos realizados por año: **Azul, Plata, Oro y Platino**. 

Aunque cualquier socio puede adquirir boletos de cualquier clase disponible, el historial comercial muestra patrones marcados de afinidad: los clientes de nivel **Platino** adquieren habitualmente boletos de clase `PB-top`, mientras que los clientes de nivel **Oro** concentran su demanda en `PB-plus` (80%) y `PB-top` (20%).

### 2.4 Línea Base Empírica de Operaciones (Periodo 2024-2025)

Los reportes estadísticos agregados de la aerolínea correspondientes al periodo operativo 2024-2025 establecen las siguientes tasas globales de comportamiento:

* **Cabina Premium Business (`PB-plus` y `PB-top`):** El **35%** de los pasajeros modifica sus planes de viaje antes del cierre del vuelo, amparados en la flexibilidad total de sus tarifas.
* **Cabina Turista (`top`, `plus` y `light`):** El **4%** de los pasajeros solicita cambio de fecha antes de la salida y el **2%** no se presenta al registro (*check-in*) el día programado de su vuelo (*no-show*).

> **Nota Metodológica sobre Variabilidad Individual**  
> Los porcentajes anteriores representan promedios agregados a nivel de flota. En la operación real de STAN-MX, la propensión individual de cada reserva a cancelar o incurrir en *no-show* no es uniforme, sino que responde a interacciones no lineales entre variables observables y latentes: antelación de compra (*lead time*), temporada (alta o baja), día de la semana, horario del vuelo, historial previo de modificaciones del pasajero y nivel en el programa de viajero frecuente.

---

## 3. REQUERIMIENTOS TÉCNICOS Y FASES DE MINERÍA DE DATOS

Debido a que STAN-MX no cuenta con un repositorio histórico abierto para este estudio, cada estudiante deberá construir un entorno experimental completamente reproducible siguiendo las etapas metodológicas obligatorias:

### Fase 1. Ingeniería de Datos Sintéticos y Preprocesamiento
* **Generador Estocástico de Reservas:** Diseñar e implementar un generador de datos históricos transaccionales con un mínimo de **50,000 registros de reservas** distribuidos en al menos **200 vuelos históricos**. El modelo generativo deberá incorporar atributos de la reserva (clase tarifaria, precio pagado, antelación de compra), perfil del pasajero (nivel de viajero frecuente, millas acumuladas, tasa histórica de cambios), contexto temporal (temporada, día de la semana, franja horaria) y ruido estadístico no lineal, garantizando que las distribuciones marginales reproduzcan las reglas de negocio y las tasas empíricas de la Sección 2.

### Fase 2. Optimización Prescriptiva de Sobreventa (Overbooking)
* **Modelo de Decisión bajo Función de Pérdida Asimétrica:** Integrar las probabilidades individuales calibradas en un modelo de optimización o simulación estocástica que balancee el ingreso marginal obtenido por boletos sobrevendidos frente al costo esperado de ascensos operativos ($100 USD) y penalizaciones por denegación de embarque (150% del boleto + multa fija).
* **Política Óptima Segmentada por Cabina:** Determinar el porcentaje y número entero óptimo de boletos a sobrevender por cabina (Cabina Turista y Premium Business) bajo escenarios de alta y baja demanda, presentando un análisis de sensibilidad sobre la utilidad neta esperada por vuelo.

---

## 4. EVALUACIÓN, ENTREGABLES Y CRITERIOS DE PONDERACIÓN

1. **Reporte Técnico Digital y Código Reproducible:** El reporte técnico de la solución (que documente la fundamentación metodológica, diseño del generador de datos sintéticos, hallazgos de minería descriptiva, evaluación de modelos predictivos y política óptima de sobreventa) deberá cargarse en formato digital (PDF) en la plataforma **Microsoft Teams** el día **4 de diciembre de 2026, antes de las 12:00 horas**. El documento deberá incluir el enlace al repositorio con el código fuente y el conjunto de datos generado.
2. **Defensa Técnica Presencial:** La presentación y evaluación oral de la solución se llevará a cabo el día **4 de diciembre de 2026 a las 16:00 horas** en sitio.

> **Nota Tecnológica:** El lenguaje de programación, bibliotecas de ciencia de datos y entorno de software empleados para el desarrollo del sistema y la solución del escenario quedan a criterio del estudiante.