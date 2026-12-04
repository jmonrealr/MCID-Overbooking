"""
STAN-MX | Modelo predictivo: Naive Bayes categórico (sin ajustes ni selección de atributos).

  - Atributos: los mismos ítems discretos que usa FP-Growth.
  - Un modelo por cabina, suavizado de Laplace, tres clases C: cambio / noshow / presente.
  - Corte 70/30 por vuelo. Evaluación simple: AUC y tasa predicha vs tasa real.
  - Además del modelo, se EXPORTAN las tablas de probabilidad de cada clase):
        priors_clases.csv         P(C)                      (una fila por cabina y clase)
        probabilidades_clases.csv P(Atributo=valor | C) y marginal P(Atributo=valor)

    python naive_bayes.py --datos datos_reglas --out resultados

=====================================================================================================
TEORÍA
=====================================================================================================
Queremos P(C | x) con x = (a1, a2, ..., am) los atributos de una reserva y C ∈ {cambio, noshow, presente}.

  Teorema de Bayes:         P(C | x) = P(x | C) · P(C) / P(x)

  Supuesto :       los atributos son independientes dado C
                            P(x | C) = P(a1|C) · P(a2|C) · ... · P(am|C)

  Como P(x) es igual para las tres clases, sólo se compara el numerador y se normaliza al final:
                            P(C | x)  ∝  P(C) · Π_i P(a_i | C)

Las piezas que se aprenden de los datos de entrenamiento (todas son TABLAS de frecuencias):
  1) Prior            P(C)            = (# reservas de la clase C) / (# reservas)
  2) Verosimilitud    P(a=v | C)      = (# reservas de clase C con a=v) / (# reservas de clase C)
  3) Marginal         P(a=v)          = (# reservas con a=v) / (# reservas)
                                          sirve para interpretar: si P(a=v | C) > P(a=v) el valor "empuja" hacia C

Suavizado de Laplace (evita probabilidades 0 cuando un valor nunca aparece en una clase):
      P(a=v | C) = (cuenta(a=v, C) + 1) / (cuenta(C) + k)        con k = # de valores distintos del atributo a.
Así, para cada clase, las probabilidades de los valores de un atributo SIEMPRE suman 1.

Ejemplo de lectura de probabilidades_clases.csv (valores ilustrativos):
   cabina  atributo  valor        P_valor  P(valor|cambio)  P(valor|noshow)  P(valor|presente)
   PB      antelacion lead=31-90d      0.04     0.09             0.03             0.02
   → entre los que CAMBIAN, el 9% compró con 31-90 días; entre los que se PRESENTAN sólo el 2%.
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score          # sólo para evaluar
from fpgrowth_stan import a_transacciones

CLASES = ["cambio", "noshow", "presente"]


class NaiveBayes:
    def fit(self, X, y):
        """X: DataFrame de atributos categóricos (una columna por atributo). y: clase de cada reserva."""
        self.cols = list(X.columns)
        self.n = len(X)
        self.cuenta_clase = {c: int((y == c).sum()) for c in CLASES}
        # 1) PRIOR  P(C) = cuenta(C) / N
        self.prior = {c: self.cuenta_clase[c] / self.n for c in CLASES}
        self.p = {}            # 2) VEROSIMILITUD: (atributo, clase) -> Serie P(valor | C) con Laplace
        self.marginal = {}     # 3) MARGINAL:      atributo -> Serie P(valor)
        self.cuentas = {}      # conteos crudos:   (atributo, clase) -> Serie cuenta(valor, C)
        for col in self.cols:
            k = X[col].nunique()                                   # nº de valores distintos del atributo
            self.marginal[col] = X[col].value_counts() / self.n
            for c in CLASES:
                cuenta = X.loc[y == c, col].value_counts().reindex(X[col].unique(), fill_value=0)
                self.cuentas[(col, c)] = cuenta
                self.p[(col, c)] = (cuenta + 1) / (cuenta.sum() + k)   # Laplace
        return self

    def predict_proba(self, X):
        """P(C|x) ∝ P(C) · Π P(a_i|C); se trabaja con logaritmos para no perder precisión al multiplicar."""
        logp = np.zeros((len(X), len(CLASES)))
        for j, c in enumerate(CLASES):
            logp[:, j] = np.log(self.prior[c])
            for col in self.cols:
                logp[:, j] += np.log(X[col].map(self.p[(col, c)]).fillna(1e-6).values)
        p = np.exp(logp - logp.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    # ----------------------------------------------------------------------------------------------
    # TABLAS DE PROBABILIDAD
    # ----------------------------------------------------------------------------------------------
    def tabla_priors(self, cabina):
        """P(C): una fila por clase, con su conteo y su probabilidad a priori."""
        return pd.DataFrame({"cabina": cabina, "clase": CLASES,
                             "cuenta": [self.cuenta_clase[c] for c in CLASES],
                             "P_clase": [round(self.prior[c], 6) for c in CLASES]})

    def tabla_atributos(self, cabina):
        """Una fila por (atributo, valor) con:
             n_valor / P_valor           -> marginal P(a=v)
             cuenta_<C>                  -> # reservas de clase C con a=v
             P(valor|<C>)                -> verosimilitud con Laplace, P(a=v | C)
             P(<C>|valor)               -> riesgo simple: de las reservas con a=v, qué fracción es de clase C
             elevacion_<C>               -> lift de FP-Growth: P(C|valor)/P(C). Es la MISMA elevación de la regla de un
                                            ítem  valor -> C  de FP-Growth. Naive Bayes multiplica estas elevaciones:
                                            P(C|x)  ∝  P(C) · Π elevación(a_i -> C)
        """
        filas = []
        for col in self.cols:
            for v in self.marginal[col].index:
                f = {"cabina": cabina, "atributo": col, "valor": v,
                     "n_valor": int(round(self.marginal[col][v] * self.n)),
                     "P_valor": round(self.marginal[col][v], 6)}
                for c in CLASES:
                    f[f"cuenta_{c}"] = int(self.cuentas[(col, c)][v])
                for c in CLASES:
                    f[f"P(valor|{c})"] = round(self.p[(col, c)][v], 6)
                n_v = f["n_valor"]
                for c in CLASES:
                    f[f"P({c}|valor)"] = round(f[f"cuenta_{c}"] / n_v, 6) if n_v else np.nan
                for c in CLASES:       # elevación (lift) de la regla  valor -> c  de FP-Growth = P(valor|c)/P(valor) = P(c|valor)/P(c)
                    f[f"elevacion_{c}"] = round(f[f"P({c}|valor)"] / self.prior[c], 4) if n_v else np.nan
                filas.append(f)
        return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="datos_reglas"); ap.add_argument("--out", default="resultados")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(f"{a.datos}/reservas.csv")
    _, items = a_transacciones(df); X = items.drop(columns="resultado")
    rng = np.random.default_rng(a.seed); vuelos = df.vuelo_id.unique(); rng.shuffle(vuelos)
    te = df.vuelo_id.isin(set(vuelos[: int(.3 * len(vuelos))])).values; tr = ~te   # 30% de vuelos para prueba

    P = np.zeros((len(df), 3)); filas = []; priors = []; tablas = []
    for cab in ("PB", "T"):
        m = (df.cabina == cab).values
        nb = NaiveBayes().fit(X[m & tr], df.resultado[m & tr])      # entrenamiento: sólo vuelos de entrenamiento
        priors.append(nb.tabla_priors(cab)); tablas.append(nb.tabla_atributos(cab))
        P[m & te] = nb.predict_proba(X[m & te])
        for j, ev in enumerate(CLASES[:2]):
            y = (df.resultado[m & te] == ev).astype(int)
            filas.append(dict(cabina=cab, evento=ev, AUC=round(roc_auc_score(y, P[m & te][:, j]), 3),
                              tasa_predicha=round(P[m & te][:, j].mean(), 4), tasa_real=round(y.mean(), 4)))
    R = pd.DataFrame(filas); R.to_csv(f"{a.out}/metricas.csv", index=False)
    print("[Naive Bayes, vuelos de prueba]"); print(R.to_string(index=False))

    # tablas de probabilidad (las aprendidas en base el entrenamiento)
    pd.concat(priors).to_csv(f"{a.out}/priors_clases.csv", index=False)
    T = pd.concat(tablas); T.to_csv(f"{a.out}/probabilidades_clases.csv", index=False)
    print("\n[Priors P(C)]"); print(pd.concat(priors).to_string(index=False))
    print("\n[Ejemplo: P(valor|C) del atributo 'antelacion' en Turista]")
    print(T[(T.cabina == "T") & (T.atributo == "antelacion")][["valor", "P_valor"] + [f"P(valor|{c})" for c in CLASES]].to_string(index=False))

    out = df.loc[te, ["reserva_id", "vuelo_id", "clase", "cabina", "precio", "resultado"]].copy()
    out[["p_cambio", "p_noshow", "p_presente"]] = P[te]
    out.to_csv(f"{a.out}/probabilidades_prueba.csv", index=False)


if __name__ == "__main__":
    main()
