"""
STAN-MX | Fase 1: generador GUIADO POR REGLAS
  - Reglas de negocio del documento (sección 2): inventario, tarifas, multas, 85% socios, Platino/Oro, tasas 35/4/2.
  - Tabla explícita de reglas condicionales (reglas_generacion.csv) que gobierna P(cambio) y P(no-show):
        odds(evento) = odds_base(cabina) x PRODUCTO de multiplicadores de las reglas que aplican x ruido
    odds_base se calibra por cabina para que la tasa marginal sea EXACTAMENTE la del documento.
  El ruido (sigma_ruido) corresponde al "ruido estadístico no lineal"

    python generador_reglas.py --n 50000 --out datos_reglas
"""
import argparse, json, os
from dataclasses import dataclass, field, asdict
import numpy as np, pandas as pd
from scipy.special import expit

# --------------------------------------------------------------------------
# REGLAS DE NEGOCIO, CONFIGURACIÓN Y UTILIDADES COMUNES
# --------------------------------------------------------------------------
CLASES = {  # clase: (cabina, asientos, tarifa base USD, % millas)
    "PB-top":  ("PB", 10, 1800, 1.20),
    "PB-plus": ("PB", 20, 1550, 1.00),
    "top":     ("T", 50, 1150, 0.70),
    "plus":    ("T", 100, 950, 0.60),
    "light":   ("T", 100, 800, 0.50),
}
NIVELES = ["NoSocio", "Azul", "Plata", "Oro", "Platino"]
# P(nivel | clase). Consistente con: Platino->PB-top; Oro 80% PB-plus / 20% PB-top (Oro 20% de PB-top
# y 40% de PB-plus  =>  10*.2 : 20*.4 = 20% : 80%); 85% socios en total.
P_NIVEL = {
    "PB-top":  [.10, .10, .10, .20, .50],
    "PB-plus": [.10, .20, .25, .40, .05],
    "top":     [.16, .50, .34, .00, .00],
    "plus":    [.14, .55, .31, .00, .00],
    "light":   [.14, .55, .31, .00, .00],
}
# viajes previos esperados por nivel (historia observable de la reserva)
VIAJES_PREV = {"NoSocio": 1, "Azul": 3, "Plata": 8, "Oro": 15, "Platino": 25}
FEE_CAMBIO = {"PB-top": 0, "PB-plus": 0, "top": 150, "plus": 350, "light": 500}  # top: sólo si <24 h


@dataclass
class Config:
    n_reservas: int = 50_000
    n_vuelos: int | None = None           # None -> max(200, lo que implique n_reservas)
    seed: int = 2026
    inicio: str = "2024-01-01"
    dias: int = 730                        # 2024-2025
    meses_alta: tuple = (1, 3, 4, 6, 7, 8, 12)
    carga_alta: tuple = (0.93, 1.04)       # rango de factor de ocupación histórica (ventas / asientos)
    carga_baja: tuple = (0.78, 0.98)
    objetivo: dict = field(default_factory=lambda: {   # tasas marginales a reproducir
        "PB": {"cambio": 0.35, "noshow": 0.02},        # no-show
        "T":  {"cambio": 0.04, "noshow": 0.02}})
    sigma_ruido: float = 0.35              # ruido (desv. est.) sobre el log-odds: efectos no observados
    prob_cambio_ant24: float = 0.80        # fracción de cambios avisados con >=24 h


# --------------------------------------------------------------------------
# 2. UTILIDADES
# --------------------------------------------------------------------------
def calibra_intercepto(eta, objetivo):
    """b0 tal que mean(expit(b0 + eta)) == objetivo  (bisección)."""
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if expit(mid + eta).mean() > objetivo else (mid, hi)
    return (lo + hi) / 2


def tabla_vuelos(cfg, rng):
    n_v = cfg.n_vuelos or max(200, int(np.ceil(cfg.n_reservas / (280 * 0.97))))
    f = pd.DataFrame({"vuelo_id": np.arange(n_v)})
    f["fecha"] = pd.to_datetime(cfg.inicio) + pd.to_timedelta(rng.integers(0, cfg.dias, n_v), unit="D")
    f["mes"] = f.fecha.dt.month
    f["temporada"] = np.where(f.mes.isin(cfg.meses_alta), "alta", "baja")
    f["dia_semana"] = f.fecha.dt.dayofweek                       # 0=lunes
    f["franja"] = rng.choice(["madrugada", "manana", "tarde", "noche"], n_v, p=[.15, .35, .30, .20])
    lo = np.where(f.temporada == "alta", cfg.carga_alta[0], cfg.carga_baja[0])
    hi = np.where(f.temporada == "alta", cfg.carga_alta[1], cfg.carga_baja[1])
    # Uniforme(lo, hi): el factor de carga (ventas / asientos) de cada vuelo cae en el rango de su temporada
    # (carga_alta / carga_baja de Config) sin favorecer ningún valor; en alta ~100% (vuelos llenos), en baja menor.
    f["factor_carga"] = rng.uniform(lo, hi)
    return f


def asigna_reservas(f, cfg, rng):
    """Matriz vuelos x clases con suma EXACTA = n_reservas."""
    seats = np.array([v[1] for v in CLASES.values()], float)
    # Uniforme(0.97, 1.03): variación de +-3% por vuelo y clase para que no todas las clases tengan la misma ocupación.
    m = f.factor_carga.values[:, None] * seats[None, :] * rng.uniform(.97, 1.03, (len(f), len(seats)))
    m *= cfg.n_reservas / m.sum()
    c = np.rint(m).astype(int)
    diff = cfg.n_reservas - c.sum()
    while diff != 0:                                            # ajuste aleatorio ±1 hasta cuadrar N
        i, j = rng.integers(len(f)), rng.integers(len(seats))
        if diff > 0: c[i, j] += 1; diff -= 1
        elif c[i, j] > 0: c[i, j] -= 1; diff += 1
    return c


# --------------------------------------------------------------------------
# TABLA DE REGLAS DE GENERACIÓN  (id, cabina, evento, condición legible, multiplicador de odds)
# 'cond' se evalúa sobre columnas de la reserva. Mult > 1 aumenta la probabilidad; < 1 la reduce.
# --------------------------------------------------------------------------
REGLAS = [
    # ---- cambio de plan, Premium Business (35% base)
    ("C1",  "PB", "cambio", "lead=31-90d",                    2.0),
    ("C3",  "PB", "cambio", "lead=<=7d",                      0.6),
    ("C4",  "PB", "cambio", "hist=alto",                     2.2),
    ("C5",  "PB", "cambio", "hist=bajo",                     0.6),
    ("C6",  "PB", "cambio", "dia=lun_vie",                   1.3),
    ("C7",  "PB", "cambio", "dia=finde",                     0.75),
    ("C8",  "PB", "cambio", "temp=alta",                     0.85),
    ("C9",  "PB", "cambio", "nivel=Platino",                 1.3),
    ("C10", "PB", "cambio", "temp=baja & lead=31-90d",         1.5),    # interacción (no lineal)
    # ---- cambio de plan, Turista (4% base)
    ("C11", "T",  "cambio", "lead=>90d",                      2.2),
    ("C12", "T",  "cambio", "hist=alto",                     2.5),
    ("C13", "T",  "cambio", "hist=bajo",                     0.6),
    ("C14", "T",  "cambio", "clase=top",                     1.4),    # cambios gratis hasta 24 h
    ("C15", "T",  "cambio", "clase=light",                   0.7),    # multa alta desincentiva
    ("C16", "T",  "cambio", "dia=lun_vie",                   1.25),
    ("C17", "T",  "cambio", "temp=alta",                     0.8),
    ("C18", "T",  "cambio", "temp=baja & lead=>90d",          1.5),    # interacción
    # ---- no-show (ambas cabinas: 2% base)
    ("N1",  "*",  "noshow", "franja=madrugada",              2.0),
    ("N2",  "*",  "noshow", "lead=<=7d",                      1.5),
    ("N3",  "*",  "noshow", "nivel=NoSocio",                 1.4),
    ("N4",  "*",  "noshow", "nivel=Oro",                     0.7),
    ("N5",  "*",  "noshow", "nivel=Platino",                 0.7),
    ("N6",  "*",  "noshow", "temp=alta",                     1.2),
    ("N7",  "*",  "noshow", "dia=finde",                     0.8),
    ("N8",  "*",  "noshow", "hist=alto",                     1.5),
    ("N9",  "*",  "noshow", "franja=madrugada & nivel=NoSocio", 1.5),   # interacción
]


def _atributos(df):
    """Columnas discretas sobre las que se evalúan las condiciones (mismo vocabulario que FP-Growth)."""
    a = pd.DataFrame(index=df.index)
    a["lead"] = pd.cut(df.antelacion, [-1, 7, 30, 90, 400], labels=["<=7d", "8-30d", "31-90d", ">90d"]).astype(str)
    a["hist"] = pd.cut(df.tasa_hist_cambios, [-1, .07, .14, 2], labels=["bajo", "medio", "alto"]).astype(str)
    a["dia"] = df.dia_semana.map(lambda d: "finde" if d >= 5 else ("lun_vie" if d in (0, 4) else "mar_mie_jue"))
    a["temp"] = df.temporada; a["franja"] = df.franja; a["nivel"] = df.nivel; a["clase"] = df.clase
    return a


def _cumple(a, cond):
    """cond: 'atributo=valor [& atributo=valor ...]' (FP-Growth)."""
    m = np.ones(len(a), bool)
    for c in cond.split("&"):
        k, _, v = c.strip().partition("=")
        m &= (a[k] == v).values
    return m


def genera(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    vuelos = tabla_vuelos(cfg, rng); cnt = asigna_reservas(vuelos, cfg, rng)
    clases = list(CLASES)
    df = pd.DataFrame({"vuelo_id": np.repeat(np.repeat(vuelos.vuelo_id.values, len(clases)), cnt.ravel()),
                       "clase": np.repeat(np.tile(clases, len(vuelos)), cnt.ravel())})
    df["cabina"] = df.clase.map({k: v[0] for k, v in CLASES.items()})
    df = df.merge(vuelos.drop(columns="factor_carga"), on="vuelo_id").reset_index(drop=True)
    n = len(df); es_pb = df.cabina.eq("PB").values

    # --- regla de negocio 2.3: nivel | clase (85% socios, Platino->PB-top, Oro 80/20)
    nivel = np.empty(n, object)
    for cl, p in P_NIVEL.items():
        m = (df.clase == cl).values
        nivel[m] = rng.choice(NIVELES, m.sum(), p=np.array(p) / sum(p))
    df["nivel"] = nivel

    # --- perfil del pasajero (observable): viajes previos por nivel, tasa histórica de cambios y millas acumuladas
    # Poisson: los viajes previos son un CONTEO (entero >= 0) de vuelos por año; la media λ sale del nivel de
    # lealtad (VIAJES_PREV: Platino 25 ... NoSocio 1)
    viajes = rng.poisson(df.nivel.map(VIAJES_PREV).values)
    df["viajes_previos"] = viajes
    # Beta(1.2, 10): la tasa histórica de cambios es una PROPORCIÓN (0 a 1). La Beta vive en ese intervalo y con estos
    # parámetros es asimétrica: media = 1.2/(1.2+10) = 10.7% y cola a la derecha (pocos pasajeros cambian mucho).
    # Esa cola es la que forma el tramo hist=alto (>14%).
    df["tasa_hist_cambios"] = rng.beta(1.2, 10, n).round(4)
    # Uniforme(3000, 12000): millas promedio por viaje previo, sin preferir ningún valor del rango
    # no hay datos de millas reales). Los NoSocio no acumulan millas (0).
    df["millas_acum"] = np.where(df.nivel.eq("NoSocio"), 0, viajes * rng.uniform(3000, 12000, n)).round()

    # --- reserva: antelación, precio, millas (reglas 2.1)
    mult = df.clase.map({k: v[3] for k, v in CLASES.items()}).values
    pbase = df.clase.map({k: v[2] for k, v in CLASES.items()}).values
    # Gamma(forma=2.2, escala=14): la antelación es positiva y de cola larga a la derecha (muchos compran con pocas
    # semanas, pocos con meses). Media = 2.2*14 = 30.8 días y moda ~17 días; la cola alimenta lead=31-90d y lead=>90d.
    # PB x0.6 (media ~18 días: el ejecutivo compra más tarde); light x1.3 (media ~40 días: la tarifa barata se compra antes).
    lead = rng.gamma(2.2, 14, n) * np.where(es_pb, .6, 1) * np.where(df.clase.eq("light"), 1.3, 1)
    df["antelacion"] = np.clip(lead, 0, 330).round().astype(int)
    # Lognormal(0, 0.04): el precio pagado es la tarifa base por un factor positivo y simétrico en escala log, con
    # media ~1 y dispersión de ~4% (el cliente paga cerca de la tarifa de su clase).
    df["precio"] = (pbase * rng.lognormal(0, .04, n)).round(2)
    df["millas_reserva"] = (df.precio * mult).round()

    # --- PROBABILIDADES: reglas -> log-odds; intercepto calibrado por cabina
    A = _atributos(df); pc = np.zeros(n); pn = np.zeros(n)
    eta = {"cambio": np.zeros(n), "noshow": np.zeros(n)}; aplica = []
    for rid, cab, ev, cond, mu in REGLAS:
        m = _cumple(A, cond) & (es_pb if cab == "PB" else (~es_pb if cab == "T" else True))
        eta[ev] += m * np.log(mu); aplica.append((rid, int(m.sum())))
    for ev in eta:
        eta[ev] += rng.normal(0, cfg.sigma_ruido, n)
    for cab, m in (("PB", es_pb), ("T", ~es_pb)):
        pc[m] = expit(calibra_intercepto(eta["cambio"][m], cfg.objetivo[cab]["cambio"]) + eta["cambio"][m])
        pn[m] = expit(calibra_intercepto(eta["noshow"][m], cfg.objetivo[cab]["noshow"]) + eta["noshow"][m])
    pn = np.minimum(pn, 1 - pc)                       # por si pc + pn > 1 (casi nunca)
    u = rng.random(n)
    df["resultado"] = np.where(u < pc, "cambio", np.where(u < pc + pn, "noshow", "presente"))

    # --- aviso y multa de cambio (reglas 2.1)
    # Uniforme: horas de aviso del cambio. Con prob. 80% el aviso es con 24 h a 20 días (uniforme(24, 480)); con 20%
    # es de última hora (uniforme(1, 24)). En plus/light no se permite cambiar con menos de 24 h (enunciado 2.1),
    # por eso se fuerza >= 24 h (+ hasta 100 h de margen).
    # Afecta la regla de multa_cobrada
    horas = np.where(rng.random(n) < cfg.prob_cambio_ant24, rng.uniform(24, 24 * 20, n), rng.uniform(1, 24, n))
    horas = np.where(df.clase.isin(["plus", "light"]), np.maximum(horas, 24 + rng.uniform(0, 100, n)), horas)
    ch = (df.resultado == "cambio").values
    df["horas_aviso_cambio"] = np.where(ch, horas.round(1), np.nan)
    fee = df.clase.map(FEE_CAMBIO).values.astype(float)
    fee = np.where(df.clase.eq("top"), np.where(horas < 24, 150, 0), fee)
    df["multa_cobrada"] = np.where(ch, fee, 0.0)
    df.insert(0, "reserva_id", np.arange(n))
    verdad = pd.DataFrame({"reserva_id": df.reserva_id, "p_cambio_real": pc, "p_noshow_real": pn})
    return df, vuelos, verdad, A, aplica


def valida(df, cfg):
    rep = {"n_reservas": int(len(df)), "n_vuelos": int(df.vuelo_id.nunique()),
           "ok_minimos": bool(len(df) >= 50_000 and df.vuelo_id.nunique() >= 200) if cfg.n_reservas >= 50_000
           else "n_reservas < 50,000 (sólo pruebas)"}
    tasas = {}
    for cab in ("PB", "T"):
        d = df[df.cabina == cab]; n = len(d)
        for ev, col in (("cambio", "cambio"), ("noshow", "noshow")):
            p = (d.resultado == col).mean(); obj = cfg.objetivo[cab][ev]; se = np.sqrt(obj * (1 - obj) / n)
            tasas[f"{cab}_{ev}"] = dict(observada=round(p, 4), objetivo=obj, dentro_3se=bool(abs(p - obj) < 3 * se))
    rep["tasas"] = tasas
    rep["socios_pct"] = round(100 * (df.nivel != "NoSocio").mean(), 1)
    rep["oro_por_clase"] = df[df.nivel == "Oro"].clase.value_counts(normalize=True).round(3).to_dict()
    rep["platino_por_clase"] = df[df.nivel == "Platino"].clase.value_counts(normalize=True).round(3).to_dict()
    rep["asientos_por_vuelo_medio"] = round(len(df) / df.vuelo_id.nunique(), 1)
    rep["multa_cobrada_media_turista_cambio"] = round(df[(df.cabina == "T") & (df.resultado == "cambio")].multa_cobrada.mean(), 2)
    return rep


def recupera_reglas(df, A):
    """Compara cada multiplicador diseñado con el cociente de momios OBSERVADO (marginal) en los datos."""
    filas = []
    for rid, cab, ev, cond, mu in REGLAS:
        m = _cumple(A, cond) & ((df.cabina == "PB").values if cab == "PB" else ((df.cabina == "T").values if cab == "T" else True))
        d = df[(df.cabina == cab).values] if cab != "*" else df
        mm = m[(df.cabina == cab).values] if cab != "*" else m
        y = (d.resultado == ev).values
        a1, a0 = y[mm].mean(), y[~mm].mean()
        orr = (a1 / (1 - a1)) / (a0 / (1 - a0))
        filas.append(dict(regla=rid, cabina=cab, evento=ev, condicion=cond, n=int(mm.sum()),
                          OR_diseno=mu, OR_observado=round(orr, 2), mismo_sentido=bool((orr > 1) == (mu > 1))))
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000); ap.add_argument("--vuelos", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--out", default="datos_reglas")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cfg = Config(n_reservas=a.n, n_vuelos=a.vuelos, seed=a.seed)
    df, vuelos, verdad, A, aplica = genera(cfg)
    rep = valida(df, cfg); rec = recupera_reglas(df, A)
    pd.DataFrame(REGLAS, columns=["id", "cabina", "evento", "condicion", "multiplicador_odds"]).to_csv(f"{a.out}/reglas_generacion.csv", index=False)
    rec.to_csv(f"{a.out}/recuperacion_reglas.csv", index=False)
    df.to_csv(f"{a.out}/reservas.csv", index=False); vuelos.to_csv(f"{a.out}/vuelos.csv", index=False)
    verdad.to_csv(f"{a.out}/verdad_real.csv", index=False)
    json.dump({"config": asdict(cfg), "validacion": rep}, open(f"{a.out}/meta.json", "w"), indent=2, default=str)
    print(json.dumps({k: rep[k] for k in ("n_reservas", "n_vuelos", "tasas", "socios_pct", "oro_por_clase", "platino_por_clase")}, indent=1, default=str))
    print("\n[REGLAS: diseño vs observado]"); print(rec.to_string(index=False))


if __name__ == "__main__":
    main()
