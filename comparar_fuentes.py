#!/usr/bin/env python3
"""
Compara las fuentes de datos: Yahoo (yfinance) contra Stooq (precios) y contra SEC EDGAR (cuentas de las empresas).

Hace tres cosas por cada acción:
  1. PRECIOS: pone el último cierre de Yahoo y el de Stooq lado a lado, para ver si alguno está equivocado.
  2. EDGAR: baja las cuentas oficiales de la empresa (SEC, gratis) y calcula con ellas los ratios del screener.
  3. CONTRASTE: compara cada ratio de Yahoo con el mismo ratio calculado con EDGAR y dice si coinciden.

Uso:
    python comparar_fuentes.py --email tucorreo@ejemplo.com
    python comparar_fuentes.py --email tucorreo@ejemplo.com --archivo 13_11_2026.xlsx
    python comparar_fuentes.py --email tucorreo@ejemplo.com --tickers XOM,NUE,JPM,AAPL
    python comparar_fuentes.py --email tucorreo@ejemplo.com --resultados resultados_2026-12-01.csv --top 30

La SEC exige identificarse con un correo en cada petición (es su norma, no hay que registrarse).
Crea tres archivos CSV con la fecha de hoy: fuentes_precios_*.csv, fuentes_fundamentales_*.csv y
fuentes_ratios_edgar_*.csv. Es una herramienta de comprobación: no cambia el screener.
"""
import argparse
import io
import json
import math
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).parent
CACHE = BASE / "cache_edgar"
TICKERS_POR_DEFECTO = ["XOM", "NUE", "EOG", "HST", "NDSN", "CVX", "COP", "BNY", "CSX", "NTRS",
                       "ROST", "STT", "APH", "GWW", "IEX", "JPM", "AAPL"]

# Etiquetas (tags) de las cuentas de la SEC. Cada empresa usa unas u otras: se prueban por orden.
FLUJOS = {
    "ingresos": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                 "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet"],
    "beneficio_neto": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    "ebit": ["OperatingIncomeLoss"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
           "DepreciationAmortizationAndAccretionNet"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements"],
    "dividendos": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    "recompras": ["PaymentsForRepurchaseOfCommonStock"],
    "emisiones": ["ProceedsFromIssuanceOfCommonStock"],
    "impuestos": ["IncomeTaxExpenseBenefit"],
    "interes": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "antes_impuestos": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
}
INSTANTES = {
    "capital": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "caja": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "activo_corriente": ["AssetsCurrent"],
    "pasivo_corriente": ["LiabilitiesCurrent"],
    "deuda_lp_nc": ["LongTermDebtNoncurrent"],
    "deuda_lp_total": ["LongTermDebt"],
    "deuda_cp": ["LongTermDebtCurrent", "DebtCurrent", "ShortTermBorrowings"],
}
ACCIONES_TAGS = ["CommonStockSharesOutstanding"]

# (clave, texto, tipo de comparación, tolerancia)
#   rel = diferencia relativa en % (importes y múltiplos) | pp = diferencia en puntos porcentuales (ratios en tanto por uno)
COMPARAR = [
    ("market_cap", "capitalización", "rel", 0.10), ("ingresos", "ingresos (12 meses)", "rel", 0.05),
    ("beneficio_neto", "beneficio neto (12 meses)", "rel", 0.10), ("fcf", "caja libre (12 meses)", "rel", 0.15),
    ("roe", "ROE", "pp", 0.03), ("roic", "ROIC", "pp", 0.03), ("rev_growth", "crecimiento de ingresos", "pp", 0.03),
    ("fcf_growth", "crecimiento de la caja libre", "pp", 0.05), ("margin_trend", "mejora del margen operativo", "pp", 0.01),
    ("debt_to_equity", "deuda/capital (%)", "rel", 0.15), ("current_ratio", "ratio de liquidez", "rel", 0.10),
    ("ev_ebitda", "EV/EBITDA", "rel", 0.15), ("fcf_yield", "caja libre / capitalización", "pp", 0.01),
    ("payout_ratio", "payout sobre beneficios", "pp", 0.05), ("payout_fcf", "payout sobre caja libre", "pp", 0.05),
    ("shares_change", "variación del nº de acciones", "pp", 0.01),
    ("shareholder_yield", "rentabilidad total al accionista", "pp", 0.01),
]


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------ SEC EDGAR
def sec_json(url, ua, cache_file, dias):
    """Descarga un JSON de la SEC (con memoria en disco). Máximo permitido por la SEC: 10 peticiones por segundo."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / cache_file
    if f.exists() and (time.time() - f.stat().st_mtime) < dias * 86400:
        return json.loads(f.read_text())
    r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=60)
    time.sleep(0.2)
    r.raise_for_status()
    f.write_text(r.text)
    return r.json()


def mapa_cik(ua):
    d = sec_json("https://www.sec.gov/files/company_tickers.json", ua, "company_tickers.json", 30)
    return {v["ticker"].upper(): int(v["cik_str"]) for v in d.values()}


def facts_de(ticker, cik_map, ua):
    cik = cik_map.get(ticker.upper().replace(".", "-"))
    if cik is None:
        return None
    return sec_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", ua, f"CIK{cik:010d}.json", 7)


def entradas(facts, tags, unidad="USD", taxonomia="us-gaap"):
    """Todos los datos de esos tags sin repetir periodo. Manda el primer tag de la lista; si hay varias
    presentaciones del mismo periodo, la más reciente (las empresas corrigen cifras)."""
    vistos = {}
    for prio, tag in enumerate(tags):
        e = (facts.get("facts", {}).get(taxonomia, {}) or {}).get(tag)
        if not e:
            continue
        for it in (e.get("units", {}) or {}).get(unidad, []):
            if it.get("val") is None or not it.get("end"):
                continue
            k = (it.get("start"), it["end"])
            cand = (prio, "".join(chr(255 - ord(c)) for c in (it.get("filed") or "")), it)   # prio baja y filed alto ganan
            if k not in vistos or cand[:2] < vistos[k][:2]:
                vistos[k] = cand
    return [{"start": k[0], "end": k[1], "val": float(v[2]["val"])} for k, v in vistos.items()]


def _d(x):
    return pd.Timestamp(x)


def _dur(e):
    return (_d(e["end"]) - _d(e["start"])).days if e.get("start") else None


def anuales(ent):
    """Periodos de un año (flujos), del más reciente al más antiguo."""
    return sorted([e for e in ent if e.get("start") and 340 <= _dur(e) <= 380], key=lambda e: e["end"], reverse=True)


def doce_meses(ent):
    """Últimos 12 meses = último año fiscal + lo acumulado del año en curso - lo mismo del año anterior.
    Devuelve (valor, '12 meses' | 'año fiscal')."""
    an = anuales(ent)
    if not an:
        return None, None
    fy = an[0]
    ini = _d(fy["end"]) + pd.Timedelta(days=1)
    ytd = [e for e in ent if e.get("start") and abs((_d(e["start"]) - ini).days) <= 6
           and _d(e["end"]) > _d(fy["end"]) and 60 <= _dur(e) <= 300]
    if not ytd:
        return fy["val"], "año fiscal"
    cur = max(ytd, key=lambda e: e["end"])
    for e in ent:
        if not e.get("start"):
            continue
        if (abs((_d(e["start"]) - (_d(cur["start"]) - pd.DateOffset(years=1))).days) <= 8
                and abs((_d(e["end"]) - (_d(cur["end"]) - pd.DateOffset(years=1))).days) <= 8
                and abs(_dur(e) - _dur(cur)) <= 8):
            return fy["val"] + cur["val"] - e["val"], "12 meses"
    return fy["val"], "año fiscal"


def instante(ent, fecha=None, tol=20):
    """Dato de balance. Sin fecha: el más reciente. Con fecha: el más cercano a ella (±tol días)."""
    ins = [e for e in ent if not e.get("start")]
    if not ins:
        return None
    if fecha is None:
        e = max(ins, key=lambda e: e["end"])
        return e["val"]
    best = min(ins, key=lambda e: abs((_d(e["end"]) - _d(fecha)).days))
    return best["val"] if abs((_d(best["end"]) - _d(fecha)).days) <= tol else None


def por_fin(ent):
    return {e["end"]: e["val"] for e in anuales(ent)}


def calcular_edgar(facts, precio):
    """Calcula con las cuentas de la SEC los mismos ratios que usa el screener con los datos de Yahoo."""
    out, notas = {}, []
    F = {k: entradas(facts, t) for k, t in FLUJOS.items()}
    I = {k: entradas(facts, t) for k, t in INSTANTES.items()}
    acc = entradas(facts, ACCIONES_TAGS, "shares") or entradas(facts, ["WeightedAverageNumberOfDilutedSharesOutstanding"], "shares")
    acc += entradas(facts, ["EntityCommonStockSharesOutstanding"], "shares", "dei")

    an_ing = anuales(F["ingresos"]) or anuales(F["ebit"]) or anuales(F["beneficio_neto"])
    if not an_ing:
        return out, ["sin cuentas anuales en EDGAR"]
    fy_end = an_ing[0]["end"]
    out["fecha_cierre_fiscal"] = fy_end
    if (pd.Timestamp.today() - _d(fy_end)).days > 550:
        notas.append("las cuentas anuales están desactualizadas (más de 18 meses)")

    ttm = {k: doce_meses(F[k]) for k in ("ingresos", "beneficio_neto", "ebit", "da", "ocf", "capex", "dividendos")}
    val = {k: v[0] for k, v in ttm.items()}
    if val["ebit"] is None:          # muchas empresas (energía, seguros, bancos) no informan "resultado operativo"
        pre, _ = doce_meses(F["antes_impuestos"])
        if pre is not None:
            val["ebit"] = pre + (doce_meses(F["interes"])[0] or 0.0)
            notas.append("EBIT estimado = beneficio antes de impuestos + intereses")
    out["periodo_base"] = ttm["ingresos"][1] or ttm["beneficio_neto"][1]
    out["ingresos"], out["beneficio_neto"] = val["ingresos"], val["beneficio_neto"]
    out["ebit_12m"] = val["ebit"]

    capital, caja = instante(I["capital"]), instante(I["caja"])
    ac, pc = instante(I["activo_corriente"]), instante(I["pasivo_corriente"])

    def deuda_en(fecha=None):
        nc = instante(I["deuda_lp_nc"], fecha)
        if nc is not None:
            return nc + (instante(I["deuda_cp"], fecha) or 0.0)
        return instante(I["deuda_lp_total"], fecha)

    deuda = deuda_en()
    out.update(capital=capital, caja=caja, deuda=deuda)
    if deuda is not None and capital and capital > 0:
        out["debt_to_equity"] = 100 * deuda / capital
    if ac is not None and pc:
        out["current_ratio"] = ac / pc
    if val["beneficio_neto"] is not None and capital and capital > 0:
        out["roe"] = val["beneficio_neto"] / capital

    # caja libre = caja de operaciones - inversiones en inmovilizado
    if val["ocf"] is not None and val["capex"] is not None:
        out["fcf"] = val["ocf"] - val["capex"]

    # acciones y capitalización (con el precio dado)
    acciones = max(acc, key=lambda e: e["end"])["val"] if acc else None
    out["acciones"] = acciones
    mc = precio * acciones if (precio and acciones) else None
    out["market_cap"] = mc
    if mc and out.get("fcf") is not None:
        out["fcf_yield"] = out["fcf"] / mc
    if val["ebit"] is not None and mc and deuda is not None:
        ebitda = val["ebit"] + (val["da"] or 0.0)
        if ebitda > 0:
            out["ev_ebitda"] = (mc + deuda - (caja or 0.0)) / ebitda
    div = val["dividendos"]
    if div and div > 0:
        if val["beneficio_neto"] and val["beneficio_neto"] > 0:
            out["payout_ratio"] = div / val["beneficio_neto"]
        if out.get("fcf") and out["fcf"] > 0:
            out["payout_fcf"] = div / out["fcf"]

    # crecimiento de ingresos: último trimestre contra el mismo del año anterior (como Yahoo); si no hay, año contra año
    ing = F["ingresos"]
    trim = [e for e in ing if e.get("start") and 80 <= _dur(e) <= 100]
    fy_ing = anuales(ing)
    crec = None
    if trim and fy_ing and max(trim, key=lambda e: e["end"])["end"] > fy_ing[0]["end"]:
        q = max(trim, key=lambda e: e["end"])
        for e in trim:
            if abs((_d(e["end"]) - (_d(q["end"]) - pd.DateOffset(years=1))).days) <= 8 and e["val"] > 0:
                crec = q["val"] / e["val"] - 1
                break
    if crec is None and len(fy_ing) >= 2 and fy_ing[1]["val"] > 0:
        crec = fy_ing[0]["val"] / fy_ing[1]["val"] - 1
        notas.append("crecimiento de ingresos: año contra año (no hay trimestre más reciente)")
    if crec is not None:
        out["rev_growth"] = crec

    # --- Indicadores que el screener calcula con el último año fiscal ---
    A = {k: por_fin(F[k]) for k in ("ingresos", "ebit", "ocf", "capex", "dividendos", "recompras", "emisiones",
                                    "impuestos", "antes_impuestos", "interes")}
    if not A["ebit"]:
        A["ebit"] = {e: v + A["interes"].get(e, 0.0) for e, v in A["antes_impuestos"].items()}
    fy = max(A["ebit"]) if A["ebit"] else None
    if fy:
        ebit = A["ebit"][fy]
        tasa = None
        if fy in A["impuestos"] and A["antes_impuestos"].get(fy):
            tasa = A["impuestos"][fy] / A["antes_impuestos"][fy]
        if tasa is None or not (0 < tasa < 0.5):
            tasa = 0.21
        d_fy, c_fy, k_fy = deuda_en(fy), instante(I["caja"], fy), instante(I["capital"], fy)
        if d_fy is not None and k_fy is not None:
            inv = d_fy + k_fy - (c_fy or 0.0)
            if inv > 0:
                out["roic"] = ebit * (1 - tasa) / inv
    fcf_fy = {e: A["ocf"][e] - A["capex"][e] for e in A["ocf"] if e in A["capex"]}
    ends = sorted(fcf_fy, reverse=True)
    if len(ends) >= 2 and fcf_fy[ends[1]] > 0:
        out["fcf_growth"] = fcf_fy[ends[0]] / fcf_fy[ends[1]] - 1
    ends_m = sorted(e for e in A["ebit"] if A["ingresos"].get(e))
    if len(ends_m) >= 2:
        ult = min(len(ends_m) - 1, 3)
        e0, en = ends_m[-1], ends_m[-1 - ult]
        if A["ingresos"][e0] > 0 and A["ingresos"][en] > 0:
            out["margin_trend"] = A["ebit"][e0] / A["ingresos"][e0] - A["ebit"][en] / A["ingresos"][en]
    if fy:
        s0 = instante(acc, fy, 30)
        s1 = instante(acc, str((_d(fy) - pd.DateOffset(years=1)).date()), 30)
        if s0 and s1:
            out["shares_change"] = s0 / s1 - 1
        else:
            W = por_fin(entradas(facts, ["WeightedAverageNumberOfDilutedSharesOutstanding"], "shares"))
            we = sorted(W, reverse=True)
            if len(we) >= 2 and W[we[1]] > 0:
                out["shares_change"] = W[we[0]] / W[we[1]] - 1
                notas.append("variación de acciones: media ponderada de acciones diluidas")
        if mc:
            out["shareholder_yield"] = (A["dividendos"].get(fy, 0.0) + A["recompras"].get(fy, 0.0)
                                        - A["emisiones"].get(fy, 0.0)) / mc
    out["notas"] = "; ".join(notas)
    return out, notas


# ------------------------------------------------------------------ precios
def cierres_yahoo(tickers):
    import yfinance as yf
    data = yf.download(tickers, period="1mo", auto_adjust=False, progress=False, threads=False)
    c = data["Close"]
    if isinstance(c, pd.Series):
        c = c.to_frame(tickers[0])
    if getattr(c.index, "tz", None) is not None:
        c.index = c.index.tz_localize(None)
    return c


def cierres_stooq(t, clave=None):
    """Cierres diarios de Stooq (CSV). Desde marzo de 2026 Stooq pide una clave gratuita.
    Devuelve (serie, mensaje de error)."""
    url = f"https://stooq.com/q/d/l/?s={t.lower()}.us&i=d" + (f"&apikey={clave}" if clave else "")
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        txt = r.text.strip()
    except Exception as e:
        return None, f"sin conexión ({e.__class__.__name__})"
    if not txt.lower().startswith("date,"):
        if txt.lstrip().lower().startswith(("<!doctype", "<html")):
            return None, ("Stooq devuelve una página web, no datos" if clave else
                          "Stooq pide una clave gratuita (ver instrucciones)")
        return None, "Stooq no devolvió datos: " + txt[:100].replace("\n", " ")
    df = pd.read_csv(io.StringIO(txt))
    df["Date"] = pd.to_datetime(df["Date"])
    s = df.dropna(subset=["Close"]).set_index("Date")["Close"]
    return (s.tail(15), None) if len(s) else (None, "Stooq no tiene filas para este valor")


def comparar_precios(t, cy, cs, err_s):
    fila = {"ticker": t, "precio_yahoo": None, "fecha_yahoo": None, "precio_stooq": None, "fecha_stooq": None,
            "yahoo_en_fecha_stooq": None, "dif_%": None, "aviso": ""}
    sy = cy[t].dropna() if t in cy.columns else pd.Series(dtype=float)
    if len(sy):
        fila["precio_yahoo"], fila["fecha_yahoo"] = float(sy.iloc[-1]), str(sy.index[-1].date())
    if cs is not None and len(cs):
        fila["precio_stooq"], fila["fecha_stooq"] = float(cs.iloc[-1]), str(cs.index[-1].date())
        if len(sy):
            prev = sy[sy.index <= cs.index[-1]]
            if len(prev) and (cs.index[-1] - prev.index[-1]).days <= 4:
                y = float(prev.iloc[-1])
                fila["yahoo_en_fecha_stooq"] = y
                fila["dif_%"] = 100 * (y / fila["precio_stooq"] - 1)
                if abs(fila["dif_%"]) > 0.5:
                    fila["aviso"] = "DIFIEREN: revisar"
    elif err_s:
        fila["aviso"] = err_s
    return fila


# ------------------------------------------------------------------ contraste
def veredicto(y, e, tipo, tol):
    if y is None and e is None:
        return None, "ninguno"
    if y is None:
        return None, "solo EDGAR"
    if e is None:
        return None, "solo Yahoo"
    if tipo == "rel":
        base = abs(y) if abs(y) > 1e-9 else None
        if base is None:
            return None, "no comparable"
        d = (e - y) / base
    else:
        d = e - y
    a = abs(d)
    return d, "coincide" if a <= tol else ("parecido" if a <= 2.5 * tol else "difiere")


def fmt(x, tipo=None):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if abs(x) >= 1e6:
        return f"{x/1e6:,.0f} M"
    return f"{x:,.3f}"


def leer_tickers(args):
    if args.tickers:
        return [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if args.resultados:
        p = Path(args.resultados)
        if not p.exists():
            sys.exit(f"No encuentro {args.resultados}")
        df = pd.read_csv(p)
        if "cumple_obligatorios" in df.columns:
            df = df[df["cumple_obligatorios"].astype(str).str.lower() != "false"]
        df = df.sort_values("match_repartido_%", ascending=False).head(args.top)
        return list(dict.fromkeys(df["ticker"].astype(str).str.strip().str.upper()))
    if args.archivo:
        p = Path(args.archivo)
        if not p.exists():
            sys.exit(f"No encuentro {args.archivo}")
        df = pd.read_excel(p) if p.suffix.lower().startswith(".xls") else pd.read_csv(p)
        col = next((c for c in df.columns if str(c).strip().upper().startswith("TICKER")), None)
        if col is None:
            sys.exit("No encuentro la columna TICKER en el archivo.")
        return list(dict.fromkeys(df[col].astype(str).str.strip().str.upper()))
    return TICKERS_POR_DEFECTO


def diagnostico(ticker, ua):
    cik = mapa_cik(ua)
    facts = facts_de(ticker, cik, ua)
    if facts is None:
        sys.exit(f"{ticker} no está en EDGAR")
    print(f"Cuentas de {ticker} en EDGAR (etiqueta: nº de datos | nº anuales | último periodo)\n")
    for grupo, tags in {**FLUJOS, **INSTANTES}.items():
        print(f"[{grupo}]")
        for t in tags:
            e = entradas(facts, [t])
            if e:
                print(f"   {t}: {len(e)} | {len(anuales(e))} | {max(x['end'] for x in e)}")
            else:
                print(f"   {t}: no existe")
    print("\nOtras etiquetas que contienen 'Revenue' o 'Sales':")
    for t, v in (facts.get("facts", {}).get("us-gaap", {}) or {}).items():
        if "Revenue" in t or "Sales" in t:
            e = entradas(facts, [t])
            print(f"   {t}: {len(e)} | {len(anuales(e))} | {max([x['end'] for x in e], default='-')}")


def main():
    ap = argparse.ArgumentParser(description="Compara Yahoo, Stooq y SEC EDGAR")
    ap.add_argument("--email", default=os.environ.get("SEC_EMAIL"), help="tu correo (lo exige la SEC para identificarse)")
    ap.add_argument("--tickers", help="lista separada por comas, p. ej. XOM,NUE,JPM")
    ap.add_argument("--archivo", help="Excel/CSV con una columna TICKER (p. ej. tu cartera de papel)")
    ap.add_argument("--stooq-clave", help="clave gratuita de Stooq (mejor como variable STOOQ_APIKEY; no la pegues en el chat)")
    ap.add_argument("--diagnostico", metavar="TICKER", help="muestra qué cuentas encuentra EDGAR para una empresa y sale")
    ap.add_argument("--resultados", help="resultados_AAAA-MM-DD.csv del screener: analiza sus mejores candidatas")
    ap.add_argument("--top", type=int, default=30, help="con --resultados: cuántas candidatas (por defecto 30)")
    ap.add_argument("--sin-yahoo-fundamentales", action="store_true", help="solo precios y EDGAR (más rápido)")
    args = ap.parse_args()
    if not args.email or "@" not in args.email:
        sys.exit("Falta tu correo. Ejemplo:  python comparar_fuentes.py --email tucorreo@ejemplo.com\n"
                 "(La SEC pide identificarse con un correo en cada petición; solo se usa para eso.)")
    ua = f"ScreenerPersonal {args.email}"
    if args.diagnostico:
        diagnostico(args.diagnostico.upper(), ua)
        return
    clave = args.stooq_clave or os.environ.get("STOOQ_APIKEY")
    tickers = leer_tickers(args)
    hoy = date.today().isoformat()
    print(f"Comparando {len(tickers)} acciones: {', '.join(tickers)}\n")

    # 1) Precios
    print("1/3  Precios de Yahoo y Stooq...")
    try:
        cy = cierres_yahoo(tickers)
    except Exception as e:
        print(f"  Yahoo no respondió ({e.__class__.__name__}).")
        cy = pd.DataFrame()
    precios = []
    for t in tickers:
        cs, err = cierres_stooq(t, clave)
        precios.append(comparar_precios(t, cy, cs, err))
        time.sleep(0.3)
    dfp = pd.DataFrame(precios)
    dfp.to_csv(f"fuentes_precios_{hoy}.csv", index=False)
    print(f"\n{'ACCIÓN':8} {'PRECIO YAHOO':>13} {'FECHA':>11} {'PRECIO STOOQ':>13} {'FECHA':>11} {'DIF %':>7}  AVISO")
    for r in precios:
        f = lambda v, d=2: "–" if v is None or pd.isna(v) else f"{v:,.{d}f}"
        print(f"{r['ticker']:8} {f(r['precio_yahoo']):>13} {str(r['fecha_yahoo'] or '–'):>11} {f(r['precio_stooq']):>13} "
              f"{str(r['fecha_stooq'] or '–'):>11} {f(r['dif_%']):>7}  {r['aviso']}")
    precio_ref = {r["ticker"]: (r["precio_yahoo"] or r["precio_stooq"]) for r in precios}

    # 2) EDGAR
    print("\n2/3  Cuentas oficiales de la SEC (EDGAR)...")
    try:
        cik = mapa_cik(ua)
    except Exception as e:
        sys.exit(f"No pude hablar con la SEC ({e}). Si dice 403, el correo no es válido o se hicieron demasiadas peticiones.")
    edgar = {}
    for t in tickers:
        try:
            facts = facts_de(t, cik, ua)
        except Exception as e:
            print(f"  {t}: error al bajar datos de la SEC ({e.__class__.__name__})")
            edgar[t] = {"notas": "error al bajar de EDGAR"}
            continue
        if facts is None:
            print(f"  {t}: no está en EDGAR")
            edgar[t] = {"notas": "no está en EDGAR"}
            continue
        edgar[t], notas = calcular_edgar(facts, precio_ref.get(t))
        if edgar[t].get("periodo_base"):
            print(f"  {t}: ok ({edgar[t]['periodo_base']}, cierre fiscal {edgar[t].get('fecha_cierre_fiscal', '?')})")
        else:
            print(f"  {t}: EDGAR no tiene cuentas utilizables ({'; '.join(notas)})")
    pd.DataFrame([{"ticker": t, **{k: v for k, v in d.items()}} for t, d in edgar.items()]).to_csv(
        f"fuentes_ratios_edgar_{hoy}.csv", index=False)

    # 3) Contraste con Yahoo
    print("\n3/3  Contraste con los datos de Yahoo...")
    filas = []
    yahoo = {}
    if not args.sin_yahoo_fundamentales:
        try:
            from screener import get_fundamentals
            import yfinance as yf
        except Exception as e:
            sys.exit(f"No pude cargar screener.py (debe estar en esta carpeta): {e}")
        for t in tickers:
            try:
                d = get_fundamentals(t) or {}
                info = yf.Ticker(t).info or {}
                d["ingresos"], d["beneficio_neto"] = _num(info.get("totalRevenue")), _num(info.get("netIncomeToCommon"))
            except Exception:
                d = {}
            yahoo[t] = d
            time.sleep(0.3)
    for t in tickers:
        for clave, texto, tipo, tol in COMPARAR:
            y, e = _num(yahoo.get(t, {}).get(clave)), _num(edgar.get(t, {}).get(clave))
            d, v = veredicto(y, e, tipo, tol)
            filas.append({"ticker": t, "dato": texto, "yahoo": y, "edgar": e,
                          "diferencia": d if d is None else (round(100 * d, 1) if tipo == "rel" else round(100 * d, 2)),
                          "unidad_diferencia": "% relativo" if tipo == "rel" else "puntos porcentuales",
                          "veredicto": v})
    dfc = pd.DataFrame(filas)
    dfc.to_csv(f"fuentes_fundamentales_{hoy}.csv", index=False)

    print("\nRESUMEN POR DATO (cuántas acciones coinciden entre Yahoo y EDGAR)")
    for clave, texto, tipo, tol in COMPARAR:
        s = dfc[dfc["dato"] == texto]["veredicto"].value_counts()
        g = lambda k: int(s.get(k, 0))
        print(f"  {texto:36} coincide {g('coincide'):2} | parecido {g('parecido'):2} | difiere {g('difiere'):2} | "
              f"solo EDGAR {g('solo EDGAR'):2} | solo Yahoo {g('solo Yahoo'):2} | ninguno {g('ninguno'):2}")
    n = len(tickers) * len(COMPARAR)
    print(f"\n  Datos que EDGAR consigue calcular: {int(dfc['edgar'].notna().sum())} de {n}"
          f" | los que consigue Yahoo: {int(dfc['yahoo'].notna().sum())} de {n}")
    print("\n  Ojo: 'difiere' no siempre es un error. Yahoo y EDGAR no definen igual la deuda (Yahoo suma los alquileres)")
    print("  ni el periodo. Mira las filas con 'difiere' y los dos números antes de decidir cuál creer.")
    print(f"\nGuardado: fuentes_precios_{hoy}.csv, fuentes_fundamentales_{hoy}.csv, fuentes_ratios_edgar_{hoy}.csv")


if __name__ == "__main__":
    main()
