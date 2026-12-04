"""
STAN-MX | Ejecuta TODO el proyecto.

  Fase 1  Generador de datos sintéticos      generador_reglas.py -> datos_reglas/{reservas,vuelos,verdad_real,...}.csv
  Fase 2  Minería descriptiva (FP-Growth)     fpgrowth_stan.py    -> datos_reglas/{reglas_base,reglas_todas}.csv
  Fase 3  Modelo + optimización               naive_bayes.py      -> resultados/{metricas,priors_clases,probabilidades_clases,...}.csv
                                              simulacion.py       -> resultados/{politica,diez_casos,sensibilidad}.csv

    python stan_mx.py                          # todo, con N = 50,000 reservas
    python stan_mx.py --n 80000 --seed 7       # otro tamaño / otra semilla (todo es reproducible)
    python stan_mx.py --fases 3                # sólo la fase 3 (reutiliza los datos ya generados)
    python stan_mx.py --verificar              # además compara FP-Growth propio contra mlxtend (requiere mlxtend)
"""
import argparse, os, subprocess, sys, time

AQUI = os.path.dirname(os.path.abspath(__file__))


def ejecutar(titulo, *args):
    """Ejecuta un script del proyecto, se detiene todo si falla."""
    print(f"\n{'=' * 100}\n{titulo}\n{'=' * 100}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, *args], cwd=AQUI)
    if r.returncode != 0:
        sys.exit(f"\n[ERROR] falló: {titulo}")
    print(f"-- listo en {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Ejecuta las fases 1, 2 y 3 del proyecto STAN-MX.")
    ap.add_argument("--n", type=int, default=50_000, help="número de reservas a generar (mínimo del enunciado: 50,000)")
    ap.add_argument("--vuelos", type=int, default=None, help="número de vuelos (por omisión se calcula, mínimo 200)")
    ap.add_argument("--seed", type=int, default=2026, help="semilla (reproducibilidad)")
    ap.add_argument("--datos", default="datos_reglas", help="carpeta de datos de las fases 1 y 2")
    ap.add_argument("--out", default="resultados", help="carpeta de resultados de la fase 3")
    ap.add_argument("--sims", type=int, default=2000, help="vuelos simulados por política en la fase 3")
    ap.add_argument("--fases", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3], help="fases a ejecutar")
    ap.add_argument("--verificar", action="store_true", help="verifica FP-Growth contra mlxtend")
    a = ap.parse_args()
    t0 = time.time()

    reservas = f"{a.datos}/reservas.csv"
    if 1 in a.fases:
        g = ["generador_reglas.py", "--n", str(a.n), "--seed", str(a.seed), "--out", a.datos]
        if a.vuelos:
            g += ["--vuelos", str(a.vuelos)]
        ejecutar("FASE 1 | Generador de datos sintéticos", *g)
    elif not os.path.exists(os.path.join(AQUI, reservas)):
        sys.exit(f"No existe {reservas}: ejecuta primero la fase 1.")

    if 2 in a.fases:
        ejecutar("FASE 2 | FP-Growth: reglas base (consecuente = cambio / no-show)",
              "fpgrowth_stan.py", "base", "--datos", reservas, "--out", f"{a.datos}/reglas_base.csv")
        ejecutar("FASE 2 | FP-Growth: todas las reglas con soporte, confianza y elevación",
              "fpgrowth_stan.py", "todas", "--datos", reservas, "--min-soporte", "0.02", "--out", f"{a.datos}/reglas_todas.csv")
        if a.verificar:
            ejecutar("FASE 2 | Verificación contra mlxtend", "fpgrowth_stan.py", "verificar", "--datos", reservas)

    if 3 in a.fases:
        ejecutar("FASE 3 | Naive Bayes: tablas de probabilidad y predicción por reserva",
              "naive_bayes.py", "--datos", a.datos, "--out", a.out, "--seed", str(a.seed))
        ejecutar("FASE 3 | Simulación Monte Carlo: política óptima de sobreventa, 10 casos y sensibilidad",
              "simulacion.py", "--prob", f"{a.out}/probabilidades_prueba.csv", "--out", a.out, "--n", str(a.sims))

    print(f"\nTerminado en {time.time() - t0:.1f}s. Datos: {a.datos}/  Resultados: {a.out}/")


if __name__ == "__main__":
    main()
