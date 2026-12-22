# STAN-MX: optimización de sobreventa (overbooking) con minería de datos

*Airline overbooking optimization on synthetic data: FP-Growth and Naive Bayes built from scratch, plus Monte Carlo simulation.*

¿Cuántos boletos de más conviene vender en un avión de 280 asientos sin que las denegaciones de embarque se coman la ganancia? Este proyecto responde esa pregunta para la aerolínea ficticia STAN-MX, con dos cabinas (Turista, 250 asientos; Premium Business, 30).

Proyecto final de Minería de Datos, Maestría en Ciencia e Ingeniería de Datos (FIC-UAT), 2026. El planteamiento completo está en [`docs/enunciado.md`](docs/enunciado.md).

## Flujo

1. **Datos sintéticos** (`generador_reglas.py`): 50,000 reservas en 200 vuelos, con reglas de negocio, tasas calibradas de cambio y no-show, interacciones y ruido.
2. **Reglas de asociación** (`fpgrowth_stan.py`): FP-Growth implementado desde cero; coincide con `mlxtend` en itemsets y reglas.
3. **Predicción** (`naive_bayes.py`): Naive Bayes categórico propio, un modelo por cabina, partición 70/30 por vuelo.
4. **Optimización** (`simulacion.py`): Monte Carlo de 2,000 vuelos por política, con ascensos operativos y penalizaciones por denegación.

## Resultados

Utilidad media por vuelo (USD) con la semilla 2026:

| Demanda | Boletos extra (Turista / PB) | Sin sobreventa | Con la política | Mejora |
|---|---|---|---|---|
| Alta (130 % de capacidad) | 22 / 9 | 255,221 | 280,189 | +9.8 % |
| Baja (105 % de capacidad) | 12 / 2 | 255,221 | 267,973 | +5.0 % |

Los valores 9 (PB, demanda alta), 12 y 2 (demanda baja) son el máximo que permite la demanda supuesta: ahí conviene vender todo lo que se pida.

Desempeño del modelo en vuelos de prueba:

| Cabina | Evento | AUC |
|---|---|---|
| Premium Business | Cambio | 0.683 |
| Premium Business | No-show | 0.643 |
| Turista | Cambio | 0.699 |
| Turista | No-show | 0.577 |

## Cómo ejecutarlo

Requiere Python 3.12 o superior.

```bash
git clone https://github.com/jmonrealr/MCID-Overbooking.git
cd MCID-Overbooking
pip install -r requirements.txt
python stan_mx.py              # pipeline completo
python stan_mx.py --verificar  # además compara FP-Growth con mlxtend
```

## Estructura

| Ruta | Contenido |
|---|---|
| `datos_reglas/` | Datos generados y reglas de asociación |
| `resultados/` | Métricas, probabilidades, política óptima y sensibilidad |

## Limitaciones

- Los datos son sintéticos: los resultados muestran que el método funciona bajo estos supuestos, no el comportamiento de una aerolínea real.
- El costo de denegar usa la tarifa media de la cabina, no la de cada boleto.
- La demanda se fija como porcentaje de la capacidad.
- La capacidad de predecir no-shows en Turista es baja (AUC 0.577).

## Licencia

MIT. Ver [`LICENSE`](LICENSE).
