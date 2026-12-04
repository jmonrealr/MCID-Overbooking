"""
STAN-MX | Simulación de sobreventa (Monte Carlo).

Para cada par (k_T, k_PB) se simulan N vuelos:
  1. Se venden capacidad + k boletos por cabina (si la demanda alcanza). Cada boleto es una reserva
     tomada al azar del conjunto de prueba de esa cabina (con su tarifa y sus probabilidades de Naive Bayes).
  2. Se sortea el resultado de cada boleto: cambio / no-show / presente.
  3. Se aplican las reglas del enunciado:
       - Turista excedido -> asciende a PB mientras haya asientos libres ($100 c/u); el resto se deniega.
       - PB excedido -> se deniega (nunca se baja a nadie de PB).
       - Denegar cuesta 150% de la tarifa media de la cabina + multa fija ($400 Turista, $800 PB).
  4. Utilidad = ingreso - ascensos - denegaciones.
Ingreso = tarifa de todo boleto que NO cambia de vuelo (presentes y no-shows; no se reembolsa). Multas de cambio ignoradas.
Demanda: ALTA = 130% de la capacidad (siempre se vende todo lo ofertado); BAJA = 105% de la capacidad.

    python simulacion.py --prob resultados/probabilidades_prueba.csv --out resultados
"""
import argparse, os
import numpy as np, pandas as pd

# ---- CONFIGURACIÓN. Los valores de arriba son los usados en el reporte; los comentarios sugieren alternativas para probar. ----
CAP = {"T": 250, "PB": 30}                   # Capacidad por cabina
MULTA = {"T": 400, "PB": 800}                # Multa fija por denegar el abordaje
#   Otros valores posibles:
#   {"T": 200, "PB": 400} (multa a la mitad)
#   {"T": 800, "PB": 1600} (el doble)
ASCENSO = 100                                # Costo de ascender a un pasajero de Turista a PB.
BUMP_PCT = 1.5                               # Denegar cuesta 150% de la tarifa.
DEMANDA = {"alta": 1.30, "baja": 1.05}       # Boletos que se pueden vender como % de la capacidad.
#   Con 1.00 no hay boletos que sobrevender, es decir no habria efecto
K_MAX = {"T": 45, "PB": 20}                  # Cota de búsqueda: se prueban k de 0 a K_MAX por cabina



class Simulador:
    def __init__(self, prob, n, seed=2026):
        self.n = n; rng = np.random.default_rng(seed); self.d = {}
        for cab in ("T", "PB"):
            r = prob[prob.cabina == cab]; ancho = CAP[cab] + K_MAX[cab]
            idx = rng.integers(0, len(r), (n, ancho))          # números aleatorios  para todos los k
            self.d[cab] = dict(fare=r.precio.values[idx], pc=r.p_cambio.values[idx], pn=r.p_noshow.values[idx],
                               u=rng.random((n, ancho)), media=r.precio.mean())

    def cabina(self, cab, k, escenario, esc_cambio=1.0, esc_noshow=1.0):
        """Devuelve por vuelo: boletos vendidos, presentes e ingreso (con los k boletos extra)."""
        d = self.d[cab]
        vendidos = min(int(round(DEMANDA[escenario] * CAP[cab])), CAP[cab] + k)
        f, u = d["fare"][:, :vendidos], d["u"][:, :vendidos]
        pc, pn = d["pc"][:, :vendidos] * esc_cambio, d["pn"][:, :vendidos] * esc_noshow
        cambio = u < pc; noshow = (~cambio) & (u < pc + pn); presente = ~(cambio | noshow)
        ingreso = (f * ~cambio).sum(1)                            # presentes + no-shows pagan
        return vendidos, presente.sum(1), ingreso

    def utilidad(self, kT, kPB, escenario, mult_bump=1.0, **ajustes):
        vT, shT, ingT = self.cabina("T", kT, escenario, **ajustes)
        vP, shP, ingP = self.cabina("PB", kPB, escenario, **ajustes)
        libres = np.maximum(0, CAP["PB"] - shP)
        exceso = np.maximum(0, shT - CAP["T"])
        asc = np.minimum(exceso, libres); denT = exceso - asc; denP = np.maximum(0, shP - CAP["PB"])
        costo_T = denT * (BUMP_PCT * mult_bump * self.d["T"]["media"] + MULTA["T"])
        costo_P = denP * (BUMP_PCT * mult_bump * self.d["PB"]["media"] + MULTA["PB"])
        util = ingT + ingP - asc * ASCENSO - costo_T - costo_P
        return dict(util=util, vend_T=vT, vend_PB=vP, pres_T=shT, pres_PB=shP, asc=asc, den_T=denT, den_PB=denP)

    def politica(self, escenario, **kw):
        """Recorre todos los pares (k_T, k_PB) y devuelve el de mayor utilidad media."""
        U = np.array([[self.utilidad(kt, kp, escenario, **kw)["util"].mean() for kp in range(K_MAX["PB"] + 1)]
                      for kt in range(K_MAX["T"] + 1)])
        i, j = np.unravel_index(U.argmax(), U.shape)               # empates -> el menor k (primer máximo)
        return i, j, U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", default="resultados/probabilidades_prueba.csv"); ap.add_argument("--out", default="resultados")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    sim = Simulador(pd.read_csv(a.prob), a.n)

    # 1) política óptima por escenario de demanda
    filas, pol = [], {}
    for esc in ("alta", "baja"):
        kt, kp, U = sim.politica(esc); pol[esc] = (kt, kp)
        r = sim.utilidad(kt, kp, esc); r0 = sim.utilidad(0, 0, esc)
        filas.append(dict(demanda=esc, k_T=kt, k_PB=kp, pct_T=round(100 * kt / 250, 1), pct_PB=round(100 * kp / 30, 1),
                          utilidad=round(r["util"].mean()), sin_sobreventa=round(r0["util"].mean()),
                          ganancia=round(r["util"].mean() - r0["util"].mean()),
                          ascensos=round(r["asc"].mean(), 1), denegados_T=round(r["den_T"].mean(), 1),
                          denegados_PB=round(r["den_PB"].mean(), 2)))
    P = pd.DataFrame(filas); P.to_csv(f"{a.out}/politica.csv", index=False)
    print("[POLÍTICA]"); print(P.to_string(index=False))

    # 2) diez casos: 5 vuelos con demanda alta y 5 con baja (con las políticas del escenario)
    casos = []
    for esc in ("alta", "baja"):
        kt, kp = pol[esc]; r = sim.utilidad(kt, kp, esc); r0 = sim.utilidad(0, 0, esc)
        for v in range(5):
            casos.append(dict(demanda=esc, vendidos_T=r["vend_T"], vendidos_PB=r["vend_PB"], presentes_T=int(r["pres_T"][v]),
                              presentes_PB=int(r["pres_PB"][v]), ascensos=int(r["asc"][v]),
                              denegados=int(r["den_T"][v] + r["den_PB"][v]), utilidad=round(r["util"][v]),
                              sin_sobreventa=round(r0["util"][v]), ganancia=round(r["util"][v] - r0["util"][v])))
    C = pd.DataFrame(casos); C.insert(0, "caso", range(1, 11)); C.to_csv(f"{a.out}/diez_casos.csv", index=False)
    print("\n[10 CASOS]"); print(C.to_string(index=False))

    # 3) sensibilidad  (demanda alta): un parámetro a la vez
    sens = []
    for nombre, kw in [("Base", {}), ("Costo de denegación x0.5", dict(mult_bump=.5)),
                       ("Costo de denegación x2", dict(mult_bump=2.0)), ("Cambios -20%", dict(esc_cambio=.8)),
                       ("Cambios +20%", dict(esc_cambio=1.2)), ("No-show x0.5", dict(esc_noshow=.5)),
                       ("No-show x2", dict(esc_noshow=2.0))]:
        kt, kp, U = sim.politica("alta", **kw)
        sens.append(dict(caso=nombre, k_T=kt, k_PB=kp, utilidad=round(U[kt, kp])))
    S = pd.DataFrame(sens); S.to_csv(f"{a.out}/sensibilidad.csv", index=False)
    print("\n[SENSIBILIDAD, demanda alta]"); print(S.to_string(index=False))


if __name__ == "__main__":
    main()
