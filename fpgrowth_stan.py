"""
STAN-MX | Fase 2 (descriptiva): FP-Growth implementado desde cero + generación de reglas.

Dos modos:
  base   reglas "base": consecuente = resultado (cambio / noshow), con umbrales -> reglas_base.csv
  todas  TODAS las reglas posibles (cada partición antecedente/consecuente de cada itemset
         frecuente), con soporte, confianza y elevación  -> reglas_todas.csv

    python fpgrowth_stan.py base  --datos datos_50000/reservas.csv --min-soporte 0.002
    python fpgrowth_stan.py todas --datos datos_50000/reservas.csv --min-soporte 0.01
    python fpgrowth_stan.py verificar --datos datos_50000/reservas.csv   # compara contra mlxtend
"""
import argparse, csv, time
from itertools import combinations
import numpy as np
import pandas as pd


# ==========================================================================
# 1. PREPROCESAMIENTO: reservas -> transacciones (un ítem "atributo=valor" por atributo)
# ==========================================================================
def _terciles(x, nombres=("bajo", "medio", "alto")):
    bordes = np.unique(np.quantile(x, [.33, .66]))
    cortes = [-np.inf, *bordes, np.inf]
    return pd.cut(x, cortes, labels=list(nombres)[:len(cortes) - 1]).astype(str)


def a_transacciones(df):
    """Discretiza y devuelve (lista de transacciones, DataFrame de ítems)."""
    dia = df.dia_semana.map(lambda d: "finde" if d >= 5 else ("lun_vie" if d in (0, 4) else "mar_mie_jue"))
    millas = pd.Series("sin_millas", index=df.index)
    pos = df.millas_acum > 0
    millas[pos] = _terciles(df.millas_acum[pos], ("bajas", "medias", "altas"))
    items = pd.DataFrame({
        "clase": "clase=" + df.clase,
        "nivel": "nivel=" + df.nivel,
        "temporada": "temp=" + df.temporada,
        "franja": "franja=" + df.franja,
        "dia": "dia=" + dia,
        "antelacion": "lead=" + pd.cut(df.antelacion, [-1, 7, 30, 90, 400],
                                       labels=["<=7d", "8-30d", "31-90d", ">90d"]).astype(str),
        "historial": "hist=" + pd.cut(df.tasa_hist_cambios, [-1, .07, .14, 2],      # mismos cortes que generador_reglas.py
                                      labels=["bajo", "medio", "alto"]).astype(str),
        "millas": "millas=" + millas,
        "resultado": "RES=" + df.resultado,
    })
    return items.values.tolist(), items


# ==========================================================================
# 2. FP-GROWTH (árbol FP + minería por bases de patrones condicionales)
# ==========================================================================
class Nodo:
    __slots__ = ("item", "cuenta", "padre", "hijos")

    def __init__(self, item, padre):
        self.item, self.cuenta, self.padre, self.hijos = item, 0, padre, {}


def construir_arbol(transacciones, min_cuenta):
    """transacciones: iterable de (lista_de_items, peso). Devuelve (header, orden) o (None, None) si vacío.
    header: item -> lista de nodos de ese ítem (la 'lista enlazada' del FP-tree)."""
    cont = {}
    for items, w in transacciones:
        for it in items:
            cont[it] = cont.get(it, 0) + w
    frecuentes = {i: c for i, c in cont.items() if c >= min_cuenta}
    if not frecuentes:
        return None, None
    orden = {i: r for r, i in enumerate(sorted(frecuentes, key=lambda i: (-frecuentes[i], i)))}
    raiz, header = Nodo(None, None), {i: [] for i in frecuentes}
    for items, w in transacciones:
        camino = sorted((i for i in items if i in orden), key=orden.get)   # filtra y ordena por frecuencia desc.
        nodo = raiz
        for it in camino:
            hijo = nodo.hijos.get(it)
            if hijo is None:
                hijo = nodo.hijos[it] = Nodo(it, nodo)
                header[it].append(hijo)
            hijo.cuenta += w
            nodo = hijo
    return header, frecuentes


def _minar(header, frecuentes, sufijo, min_cuenta, salida):
    # de menor a mayor frecuencia (de la hoja hacia la raíz)
    for item in sorted(frecuentes, key=lambda i: (frecuentes[i], i)):
        nuevo = sufijo + (item,)
        salida[frozenset(nuevo)] = frecuentes[item]
        # base de patrones condicionales: prefijos de cada nodo del ítem, ponderados por su cuenta
        base = []
        for nodo in header[item]:
            camino, p = [], nodo.padre
            while p.item is not None:
                camino.append(p.item); p = p.padre
            if camino:
                base.append((camino, nodo.cuenta))
        h2, f2 = construir_arbol(base, min_cuenta)
        if h2 is not None:
            _minar(h2, f2, nuevo, min_cuenta, salida)


def fp_growth(transacciones, min_soporte):
    """Devuelve (dict {frozenset(items): cuenta absoluta}, N)."""
    N = len(transacciones)
    min_cuenta = int(np.ceil(min_soporte * N))
    header, frec = construir_arbol([(t, 1) for t in transacciones], min_cuenta)
    salida = {}
    if header is not None:
        _minar(header, frec, (), min_cuenta, salida)
    return salida, N


# ==========================================================================
# 3. REGLAS: soporte, confianza, elevación
# ==========================================================================
CAMPOS = ["antecedente", "consecuente", "n_antecedente", "soporte", "soporte_antecedente",
          "soporte_consecuente", "confianza", "elevacion"]


def _fila(A, C, cI, cA, cC, N):
    conf = cI / cA
    return [" & ".join(sorted(A)), " & ".join(sorted(C)), len(A), round(cI / N, 6), round(cA / N, 6),
            round(cC / N, 6), round(conf, 6), round(conf / (cC / N), 6)]


def reglas_todas(itemsets, N, min_conf=0.0, min_lift=0.0):
    """Generador de TODAS las reglas A -> C (A, C no vacíos, disjuntos, A∪C = itemset frecuente).
    Por la propiedad de clausura descendente, todo subconjunto es frecuente y está en `itemsets`."""
    for I, cI in itemsets.items():
        if len(I) < 2:
            continue
        lst = sorted(I)
        for r in range(1, len(lst)):
            for A in combinations(lst, r):
                A = frozenset(A); C = I - A
                cA, cC = itemsets[A], itemsets[C]
                if cI / cA >= min_conf and (cI / cA) / (cC / N) >= min_lift:
                    yield _fila(A, C, cI, cA, cC, N)


def reglas_base(itemsets, N, min_conf, min_lift, consecuentes=("RES=cambio", "RES=noshow")):
    """Reglas base: consecuente = UN ítem de resultado; antecedente = cualquier combinación de las demás
    características (sin incluir el resultado). Mismos cálculos, restringidos y filtrados."""
    for I, cI in itemsets.items():
        if len(I) < 2:
            continue
        for c in consecuentes:
            if c in I:
                A = I - {c}
                if any(i.startswith("RES=") for i in A):
                    continue
                cA, cC = itemsets[A], itemsets[frozenset([c])]
                if cI / cA >= min_conf and (cI / cA) / (cC / N) >= min_lift:
                    yield _fila(A, frozenset([c]), cI, cA, cC, N)


def escribe_csv(filas, ruta, ordenar_por=None):
    """Crea el formato del archivo (para 'todas' pueden ser millones de filas)."""
    n = 0
    if ordenar_por:
        filas = sorted(filas, key=lambda f: -f[CAMPOS.index(ordenar_por)])
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(CAMPOS)
        for f in filas:
            w.writerow(f); n += 1
    return n


# ==========================================================================
# 4. VERIFICACIÓN contra mlxtend (sólo para comprobar la implementación)
# ==========================================================================
def verifica(transacciones, items_df, min_soporte):
    from mlxtend.frequent_patterns import fpgrowth, association_rules
    propios, N = fp_growth(transacciones, min_soporte)
    oh = pd.get_dummies(items_df, prefix="", prefix_sep="").astype(bool)
    ref = fpgrowth(oh, min_support=min_soporte, use_colnames=True)
    ref_d = {frozenset(s): round(sup * N) for s, sup in zip(ref.itemsets, ref.support)}
    ok_sets = set(propios) == set(ref_d)
    dif = max((abs(propios[k] - ref_d[k]) for k in propios if k in ref_d), default=0)
    r_ref = association_rules(ref, num_itemsets=N, metric="confidence", min_threshold=0.0)
    n_ref = len(r_ref); n_mio = sum(1 for _ in reglas_todas(propios, N))
    mio = pd.DataFrame(reglas_todas(propios, N), columns=CAMPOS)
    r_ref["antecedente"] = r_ref.antecedents.apply(lambda s: " & ".join(sorted(s)))
    r_ref["consecuente"] = r_ref.consequents.apply(lambda s: " & ".join(sorted(s)))
    m = mio.merge(r_ref[["antecedente", "consecuente", "confidence", "lift", "support"]],
                  on=["antecedente", "consecuente"])
    print(f"itemsets: propios={len(propios)} mlxtend={len(ref_d)} iguales={ok_sets} dif_max_cuenta={dif}")
    print(f"reglas:   propias={n_mio} mlxtend={n_ref}  emparejadas={len(m)}")
    print("dif_max  soporte=%.2e  confianza=%.2e  elevacion=%.2e" % (
        (m.soporte - m.support).abs().max(), (m.confianza - m.confidence).abs().max(),
        (m.elevacion - m.lift).abs().max()))
    return ok_sets and n_mio == n_ref and len(m) == n_ref


# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["base", "todas", "verificar"])
    ap.add_argument("--datos", default="datos/reservas.csv")
    ap.add_argument("--min-soporte", type=float, default=None)
    ap.add_argument("--min-confianza", type=float, default=None)
    ap.add_argument("--min-elevacion", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    df = pd.read_csv(a.datos)
    trans, items_df = a_transacciones(df)
    t0 = time.time()
    if a.modo == "verificar":
        print("VERIFICACIÓN:", "OK" if verifica(trans, items_df, a.min_soporte or 0.02) else "FALLÓ")
        return
    if a.modo == "base":
        ms = a.min_soporte or 0.002
        its, N = fp_growth(trans, ms)
        out = a.out or "reglas_base.csv"
        n = escribe_csv(reglas_base(its, N, 0.0 if a.min_confianza is None else a.min_confianza, a.min_elevacion or 1.2), out, "elevacion")
        print(f"[base] N={N} min_soporte={ms} itemsets={len(its)} reglas={n} -> {out}  ({time.time()-t0:.1f}s)")
    else:
        ms = a.min_soporte or 0.01
        its, N = fp_growth(trans, ms)
        out = a.out or "reglas_todas.csv"
        n = escribe_csv(reglas_todas(its, N, a.min_confianza or 0.0, a.min_elevacion or 0.0), out)
        print(f"[todas] N={N} min_soporte={ms} itemsets={len(its)} reglas={n} -> {out}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
