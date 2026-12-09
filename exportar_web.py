"""Prepara docs/datos para la página web: últimos resultados, precios de hoy, SPY/RSP y meta.json."""
import json, re, shutil
from datetime import datetime, timezone
from pathlib import Path

DEST = Path("docs/datos")
DEST.mkdir(parents=True, exist_ok=True)

# 1) últimos resultados del screener
res = sorted(p for p in Path(".").glob("resultados_*.csv") if re.fullmatch(r"resultados_\d{4}-\d{2}-\d{2}\.csv", p.name))
fecha = None
if res:
    fecha = res[-1].stem.replace("resultados_", "")
    shutil.copy(res[-1], DEST / "resultados.csv")

# 2) comparación de fuentes (si existe)
def ultimo(patron):
    fs = sorted(Path(".").glob(patron))
    if not fs:
        return []
    shutil.copy(fs[-1], DEST / fs[-1].name)
    for viejo in DEST.glob(patron):          # no acumular días antiguos
        if viejo.name != fs[-1].name:
            viejo.unlink()
    return [fs[-1].name]

fecha_precios = None
# 3) cierres de hoy de todo el S&P 500 + SPY y RSP (1 año), para comparar la lista del usuario
try:
    import pandas as pd, yfinance as yf
    u = Path("universe_sp500.csv")
    tickers = list(pd.read_csv(u)["ticker"]) if u.exists() else []
    todos = sorted(set(tickers) | {"SPY", "RSP"})
    cierres = yf.download(todos, period="1y", auto_adjust=False, progress=False, threads=True)["Close"]
    cierres = cierres.dropna(how="all")
    if len(cierres):
        fecha_precios = cierres.index[-1].strftime("%Y-%m-%d")   # fecha real del último cierre descargado
        ult = cierres.ffill().iloc[-1]
        sec = pd.read_csv(u).set_index("ticker")["sector"] if u.exists() else pd.Series(dtype=str)
        pp = pd.DataFrame({"ticker": ult.index, "cierre": ult.round(4).values}).dropna()
        pp["sector"] = pp["ticker"].map(sec).fillna("")
        pp.to_csv(DEST / "precios_hoy.csv", index=False)
        ref = cierres[["SPY", "RSP"]].copy()
        ref.index = ref.index.strftime("%Y-%m-%d")
        ref.round(4).to_csv(DEST / "referencia.csv", index_label="fecha")
        print(f"Precios: {len(ult.dropna())} acciones, {len(ref)} días de SPY/RSP")
except Exception as e:
    print("Aviso: no pude bajar los precios de hoy:", e)

# 1b) histórico: una copia por día, con el nombre del día del ÚLTIMO CIERRE (no el de hoy)
# (no se borra nada) + índice con los días disponibles
HIST = DEST / "historico"
HIST.mkdir(parents=True, exist_ok=True)
if res:
    dia = fecha_precios or fecha
    shutil.copy(res[-1], HIST / f"resultados_{dia}.csv")
    if dia != fecha:   # versiones anteriores lo guardaban con la fecha de ejecución: era un nombre equivocado
        (HIST / f"resultados_{fecha}.csv").unlink(missing_ok=True)
dias = sorted(f.name for f in HIST.glob("resultados_*.csv") if re.fullmatch(r"resultados_\d{4}-\d{2}-\d{2}\.csv", f.name))
(HIST / "indice.json").write_text(json.dumps(dias, indent=1), encoding="utf-8")

meta = {
    "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "fecha": fecha,
    "fecha_precios": fecha_precios,
    "fuentes_precios": ultimo("fuentes_precios_*.csv"),
    "fuentes_fundamentales": ultimo("fuentes_fundamentales_*.csv"),
}
(DEST / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
print("Web preparada. Resultados del:", fecha, "| último cierre:", fecha_precios)
