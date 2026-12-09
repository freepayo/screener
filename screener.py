#!/usr/bin/env python3
"""
Screener S&P 500 - v0.4

Puntúa cada acción con 37 subcriterios agrupados en 7 bloques. Cada dato recibe una nota de 0 a 10
(escala lineal entre un mínimo y un máximo, o según su posición dentro del S&P 500), que se multiplica
por el peso del subcriterio. Da dos porcentajes: "repartido" (lo no encontrado no cuenta) y "estricto"
(lo no encontrado cuenta como 0), y avisa de las que superan el umbral.
Es una herramienta de FILTRADO, no una recomendación: valida los criterios con datos antes de usar dinero real.

Uso:
    python screener.py                       # usa config_sp500.yaml
    python screener.py --config otro.yaml
    python screener.py --sin-avisos          # solo informe y CSV (no registra ni avisa)
    python screener.py --seguimiento         # qué pasó con las señales a 3, 6 y 9 meses

Cartera (opcional): crea portfolio.txt con un ticker por línea para recibir
avisos de revisión cuando una posición baje de los umbrales de salida (dos niveles).

Avisos por Telegram (opcional): define las variables de entorno
TELEGRAM_TOKEN y TELEGRAM_CHAT_ID. Sin ellas, los avisos salen por consola.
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

import numpy as np
import pandas as pd
import requests
import yaml
import yfinance as yf

BASE = Path(__file__).parent
NA = "NA"          # "no aplica": el criterio no se puede aplicar a esa empresa (no suma ni resta)
CERO = "CERO"      # nota 0 directa (empresas sin dividendo cuando se elige dividendos_sin_pago: cero)


# ----------------------------------------------------------------- universo
def get_universe():
    """Tickers del S&P 500 y su sector (Wikipedia; con copia local de respaldo)."""
    cache = BASE / "universe_sp500.csv"
    try:
        r = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        )
        r.raise_for_status()
        df = pd.read_html(io.StringIO(r.text))[0][["Symbol", "GICS Sector"]]
        df.columns = ["ticker", "sector"]
        df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
        df.to_csv(cache, index=False)
    except Exception as e:
        if cache.exists():
            print(f"Aviso: no se pudo actualizar la lista ({e}); uso la copia local.")
            df = pd.read_csv(cache)
        else:
            sys.exit(f"No se pudo obtener la lista del S&P 500: {e}")
    return df


# ------------------------------------------------------------------- precios
def download_prices(tickers, period, ref):
    """Descarga precios y volumen; las acciones que fallen (p. ej. 'database is locked') se reintentan una a una."""
    todos = list(tickers) + [ref]
    data = yf.download(todos, period=period, auto_adjust=True, progress=False, threads=True)
    close, volume = data["Close"].copy(), data["Volume"].copy()

    def fallidas():
        return [t for t in todos if t not in close.columns or close[t].dropna().empty]

    for intento in range(2):
        faltan = fallidas()
        if not faltan:
            break
        print(f"Reintentando {len(faltan)} descargas fallidas: {', '.join(faltan[:10])}")
        time.sleep(2)
        for t in faltan:
            try:
                d = yf.download(t, period=period, auto_adjust=True, progress=False, threads=False)
                c, v = d["Close"], d["Volume"]
                c = c[t] if isinstance(c, pd.DataFrame) else c
                v = v[t] if isinstance(v, pd.DataFrame) else v
                if not c.dropna().empty:
                    close[t], volume[t] = c.reindex(close.index), v.reindex(close.index)
            except Exception:
                pass
    quedan = fallidas()
    if quedan:
        print(f"Aviso: no se pudieron descargar: {', '.join(quedan)}")
    return close, volume


def price_metrics(close, volume, sectors, proy, ventanas, spy):
    """Métricas calculadas solo con precios y volumen (rápidas, para todo el índice)."""
    close = close.dropna(axis=1, thresh=260)       # al menos ~1 año de datos
    volume = volume[close.columns]
    spy = spy.reindex(close.index)
    nan = float("nan")
    m = pd.DataFrame(index=close.columns)
    m["price"] = close.iloc[-1]
    m["mom_12_1"] = close.iloc[-22] / close.iloc[-253] - 1      # 12 meses sin el último
    m["ret_6m"] = close.iloc[-1] / close.iloc[-127] - 1
    m["ret_vs_spy"] = m["ret_6m"] - (spy.iloc[-1] / spy.iloc[-127] - 1)
    m["ret_5d"] = close.iloc[-1] / close.iloc[-6] - 1          # última semana (5 sesiones)
    m["ret_1m"] = close.iloc[-1] / close.iloc[-22] - 1         # último mes (21 sesiones)
    m["sma50"] = close.rolling(50).mean().iloc[-1]
    m["sma200"] = close.rolling(200).mean().iloc[-1]
    m["high52"] = close.iloc[-252:].max()
    m["avg_dollar_vol"] = (close * volume).iloc[-60:].mean()

    # Estabilidad (últimas 126 sesiones)
    r6 = close.pct_change().iloc[-126:]
    sd = r6.std().replace(0, nan)
    m["vol_anual"] = sd * (252 ** 0.5)
    m["sharpe"] = r6.mean() / sd * (252 ** 0.5)
    bajada = ((r6.clip(upper=0) ** 2).mean() ** 0.5 * (252 ** 0.5)).replace(0, nan)
    m["sortino"] = r6.mean() * 252 / bajada
    srets = spy.pct_change().iloc[-126:]
    m["beta"] = r6.apply(lambda c: c.cov(srets)) / srets.var()
    ventana = close.iloc[-126:]
    m["max_dd"] = (1 - ventana / ventana.cummax()).max()
    m["suavidad"] = (r6 > 0).sum() / r6.notna().sum().replace(0, nan)

    # Beneficio proyectado: crecimiento medio diario (geométrico) de la ventana, mantenido durante el horizonte
    w, h = proy["ventana_dias"], proy["horizonte_dias"]
    g = (close.iloc[-1] / close.iloc[-(w + 1)]) ** (1 / w) - 1
    m["proy_ret"] = (1 + g) ** h - 1

    # Constancia: en qué fracción de las ventanas móviles (ene-jun, feb-jul...) de todo el histórico
    # la acción subió más del mínimo, subió algo, o batió al S&P 500.
    vv, pp, umbral = ventanas["ventana_dias"], ventanas["paso_dias"], ventanas["rentabilidad_min"]
    rets, srets_w, fin = [], [], len(close) - 1
    while fin - vv >= 0:
        rets.append(close.iloc[fin] / close.iloc[fin - vv] - 1)
        srets_w.append(spy.iloc[fin] / spy.iloc[fin - vv] - 1)
        fin -= pp
    if rets:
        r = pd.DataFrame(rets)
        s_ = pd.Series(srets_w, index=r.index)
        validas = r.notna().sum().replace(0, nan)
        m["vent_8"] = (r > umbral).sum() / validas
        m["vent_pos"] = (r > 0).sum() / validas
        m["vent_spy"] = r.gt(s_, axis=0).sum() / validas
        m["vent_n"] = len(rets)

    m["sector"] = sectors.reindex(m.index)
    m["ret_vs_sector"] = m["ret_6m"] - m.groupby("sector")["ret_6m"].transform("median")
    return m


# ------------------------------------------------------------- fundamentales
def _num(x):
    """Convierte a número; devuelve None si no es un número finito (p. ej. 'Infinity')."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _valor(df, nombres, col=0):
    """Valor de la primera fila encontrada (por nombre) en la columna `col` de un estado financiero
    de Yahoo (0 = año más reciente). Devuelve None si no existe."""
    try:
        if df is None or df.empty or df.shape[1] <= col:
            return None
        for n in nombres:
            if n in df.index:
                v = _num(df.loc[n].iloc[col])
                if v is not None:
                    return v
    except Exception:
        pass
    return None


def _estado(t, atributo):
    try:
        return getattr(t, atributo)
    except Exception:
        return None


def get_fundamentals(ticker):
    """Datos de yfinance (no oficial: pueden faltar o cambiar). Todo en try/except.
    Devuelve un diccionario solo con números, textos y booleanos (se guarda en la memoria en disco)."""
    out = {}
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception:
        info = {}

    if info:
        fcf, mc = _num(info.get("freeCashflow")), _num(info.get("marketCap"))
        peg = _num(info.get("pegRatio"))
        if peg is None:
            peg = _num(info.get("trailingPegRatio"))
        drate, trate = _num(info.get("dividendRate")), _num(info.get("trailingAnnualDividendRate"))
        paga = bool((drate or 0) > 0 or (trate or 0) > 0)
        tasa = drate if drate else trate
        acciones = _num(info.get("sharesOutstanding"))
        eps_t, eps_f = _num(info.get("trailingEps")), _num(info.get("forwardEps"))
        out.update(
            roe=_num(info.get("returnOnEquity")),
            debt_to_equity=_num(info.get("debtToEquity")),
            fcf=fcf,
            market_cap=mc,
            rev_growth=_num(info.get("revenueGrowth")),
            current_ratio=_num(info.get("currentRatio")),
            pe_fwd=_num(info.get("forwardPE")),
            peg=peg,
            ev_ebitda=_num(info.get("enterpriseToEbitda")),
            fcf_yield=(fcf / mc) if (fcf is not None and mc) else None,
            paga_dividendo=paga,
            dividend_rate=tasa if paga else None,
            payout_ratio=_num(info.get("payoutRatio")) if paga else None,
            payout_fcf=(tasa * acciones / fcf) if (paga and tasa and acciones and fcf and fcf > 0) else None,
            eps_growth_fwd=(eps_f / eps_t - 1) if (eps_t and eps_t > 0 and eps_f is not None) else None,
        )

    try:                                    # revisiones de analistas (últimos 30 días)
        rev = t.eps_revisions
        out["rev_up"] = float(rev["upLast30days"].sum())
        out["rev_down"] = float(rev["downLast30days"].sum())
    except Exception:
        pass

    try:                                    # crecimiento esperado del beneficio (este año y el próximo)
        ee = t.earnings_estimate
        if ee is not None and "growth" in ee.columns:
            g0, g1 = _num(ee.loc["0y", "growth"]), _num(ee.loc["+1y", "growth"])
            if g0 is not None:
                out["eps_growth_fwd"] = g0
            out["eps_growth_next"] = g1
    except Exception:
        pass

    try:                                    # sorpresas de los últimos trimestres
        eh = t.earnings_history
        if eh is not None and not eh.empty and {"epsActual", "epsEstimate"} <= set(eh.columns):
            s = []
            for a, e in zip(eh["epsActual"], eh["epsEstimate"]):
                a, e = _num(a), _num(e)
                if a is not None and e not in (None, 0):
                    s.append((a - e) / abs(e))
            if s:
                out["surprise_avg"] = sum(s) / len(s)
    except Exception:
        pass

    try:                                    # próxima fecha de resultados (se guarda la fecha, no los días)
        cal = t.calendar
        fechas = []
        if isinstance(cal, dict):
            v = cal.get("Earnings Date") or []
            fechas = list(v) if isinstance(v, (list, tuple)) else [v]
        elif cal is not None and "Earnings Date" in getattr(cal, "index", []):
            fechas = list(cal.loc["Earnings Date"].dropna())
        hoy = date.today()
        futuras = [pd.Timestamp(f).date() for f in fechas if f is not None]
        futuras = [f for f in futuras if f >= hoy]
        if futuras:
            out["fecha_resultados"] = min(futuras).isoformat()
    except Exception:
        pass

    # Estados financieros anuales (balance, resultados, flujo de caja)
    inc, bal, cf = _estado(t, "income_stmt"), _estado(t, "balance_sheet"), _estado(t, "cashflow")
    try:
        ebit = _valor(inc, ["EBIT", "Operating Income"])
        tasa_imp = _valor(inc, ["Tax Rate For Calcs"])
        if tasa_imp is None or not (0 < tasa_imp < 0.5):
            tasa_imp = 0.21
        deuda = _valor(bal, ["Total Debt"])
        capital = _valor(bal, ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"])
        caja = _valor(bal, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]) or 0.0
        if ebit is not None and deuda is not None and capital is not None:
            invertido = deuda + capital - caja
            if invertido > 0:
                out["roic"] = ebit * (1 - tasa_imp) / invertido
    except Exception:
        pass
    try:
        f0, f1 = _valor(cf, ["Free Cash Flow"], 0), _valor(cf, ["Free Cash Flow"], 1)
        if f0 is not None and f1 is not None and f1 > 0:
            out["fcf_growth"] = f0 / f1 - 1
    except Exception:
        pass
    try:
        ult = min(inc.shape[1] - 1, 3)
        rev0, op0 = _valor(inc, ["Total Revenue"], 0), _valor(inc, ["Operating Income", "EBIT"], 0)
        revn, opn = _valor(inc, ["Total Revenue"], ult), _valor(inc, ["Operating Income", "EBIT"], ult)
        if ult >= 1 and all(v is not None for v in (rev0, op0, revn, opn)) and rev0 > 0 and revn > 0:
            out["margin_trend"] = op0 / rev0 - opn / revn
    except Exception:
        pass
    try:
        s0 = _valor(bal, ["Ordinary Shares Number", "Share Issued"], 0)
        s1 = _valor(bal, ["Ordinary Shares Number", "Share Issued"], 1)
        if s0 is not None and s1 is not None and s1 > 0:
            out["shares_change"] = s0 / s1 - 1
    except Exception:
        pass
    try:                                    # dividendos + recompras - emisiones, sobre capitalización
        mc = out.get("market_cap")
        if cf is not None and not cf.empty and mc:
            div = _valor(cf, ["Cash Dividends Paid", "Common Stock Dividend Paid"]) or 0.0
            rec = _valor(cf, ["Repurchase Of Capital Stock", "Common Stock Payments"]) or 0.0
            emi = _valor(cf, ["Issuance Of Capital Stock", "Common Stock Issuance"]) or 0.0
            out["shareholder_yield"] = (-div - rec - emi) / mc
    except Exception:
        pass
    return out


def get_fundamentals_cached(ticker, cache, dias):
    """Usa la memoria en disco si los datos son recientes; si no, los pide a Yahoo."""
    hoy = date.today()
    e = cache.get(ticker)
    datos = None
    if e and dias > 0 and (hoy - date.fromisoformat(e["fecha"])).days < dias:
        datos = dict(e["datos"])
        fr = datos.get("fecha_resultados")
        if fr and date.fromisoformat(fr) < hoy:      # la fecha guardada ya pasó: datos desfasados
            datos = None
    desde_memoria = datos is not None
    if datos is None:
        datos = get_fundamentals(ticker)
        if datos:
            cache[ticker] = {"fecha": hoy.isoformat(), "datos": dict(datos)}
    fr = datos.get("fecha_resultados")
    if fr:
        d = (date.fromisoformat(fr) - hoy).days
        datos["dias_hasta_resultados"] = d if d >= 0 else None
    return datos, desde_memoria


# ----------------------------------------------------------------- puntuación
def _ok(x):
    return x is not None and not isinstance(x, str) and not pd.isna(x)


def filtros_detalle(row, fund, cfg):
    """Lista de (filtro, cumple, texto) de los filtros obligatorios activos (sirve para explicar por qué se descarta)."""
    o = cfg["obligatorios"]
    out = []

    def fmt(x, d=2):
        return f"{x:,.{d}f}" if _ok(x) else "sin dato"

    out.append(("precio mínimo", _ok(row.price) and row.price >= o["precio_min"],
                f"{fmt(row.price)} (mínimo {o['precio_min']})"))
    out.append(("volumen diario en dólares", _ok(row.avg_dollar_vol) and row.avg_dollar_vol >= o["volumen_diario_usd_min"],
                f"{fmt(row.avg_dollar_vol, 0)} (mínimo {o['volumen_diario_usd_min']:,})"))
    pmin = o["proyeccion"]["beneficio_min"]
    out.append(("beneficio proyectado mínimo", _ok(row.proy_ret) and row.proy_ret >= pmin,
                f"{fmt(100 * row.proy_ret if _ok(row.proy_ret) else None, 1)} % (mínimo {100 * pmin:.1f} %)"))
    tope = o["proyeccion"].get("beneficio_max")
    if tope is not None:
        out.append(("beneficio proyectado máximo", not (_ok(row.proy_ret) and row.proy_ret > tope),
                    f"{fmt(100 * row.proy_ret if _ok(row.proy_ret) else None, 1)} % (máximo {100 * tope:.1f} %)"))
    cmin = o.get("consistencia_min")
    if cmin is not None:
        v = getattr(row, "vent_8", None)
        out.append(("constancia mínima", not (_ok(v) and v < cmin), f"{fmt(v)} (mínimo {cmin})"))
    tope_vol = o.get("vol_anual_max")
    if tope_vol is not None:
        out.append(("volatilidad máxima", not (_ok(row.vol_anual) and row.vol_anual > tope_vol),
                    f"{fmt(row.vol_anual)} (máximo {tope_vol})"))
    mcmin = o.get("market_cap_min")
    if mcmin is not None:
        mc = fund.get("market_cap")
        out.append(("capitalización mínima", not (_ok(mc) and mc < mcmin), f"{fmt(mc, 0)} (mínimo {mcmin:,})"))
    if o.get("fcf_positivo"):
        fcf = fund.get("fcf")
        out.append(("caja libre positiva", not (_ok(fcf) and fcf < 0), f"{fmt(fcf, 0)}"))
    de = fund.get("debt_to_equity")
    out.append(("deuda/capital máximo", not (_ok(de) and de > o["deuda_capital_max"]),
                f"{fmt(de, 1)} % (máximo {o['deuda_capital_max']} %)"))
    return out


def passes_mandatory(row, fund, cfg):
    return all(cumple for _, cumple, _ in filtros_detalle(row, fund, cfg))


# Columna de `m` (métricas de precio) que corresponde a cada subcriterio, para poder usar percentiles
COL_PRECIO = {
    "mom_12_1": "mom_12_1", "vs_spy_6m": "ret_vs_spy", "vs_sector_6m": "ret_vs_sector",
    "volatilidad": "vol_anual", "caida_maxima": "max_dd", "rentabilidad_por_riesgo": "sharpe",
    "sortino": "sortino", "beta": "beta", "ventanas_8pct": "vent_8", "ventanas_baten_spy": "vent_spy",
    "ventanas_positivas": "vent_pos", "suavidad_dias_al_alza": "suavidad", "beneficio_proyectado": "proy_ret",
}
DIVIDENDOS = {"rentabilidad_dividendo", "payout_beneficios", "payout_caja_libre"}


def _alto(x):
    """Para métricas donde menos es mejor: un valor negativo o cero (p. ej. empresa con pérdidas) saca 0."""
    return 1e9 if (x is not None and x <= 0) else x


def extraer(nombre, row, fund, cfg):
    """Valor de un subcriterio: un número, None (no encontrado), NA (no aplica) o CERO."""
    if nombre in DIVIDENDOS:
        paga = fund.get("paga_dividendo")
        if paga is None:
            return None
        if paga is False:
            return NA if cfg.get("dividendos_sin_pago", "no_aplica") == "no_aplica" else CERO
    g = lambda k: getattr(row, k, None)          # noqa: E731  (métricas de precio)
    f = fund.get                                  # noqa: E731  (métricas de fundamentales)
    try:
        v = {
            "mom_12_1": lambda: g("mom_12_1"),
            "vs_spy_6m": lambda: g("ret_vs_spy"),
            "vs_sector_6m": lambda: g("ret_vs_sector"),
            "precio_sobre_media50": lambda: g("price") / g("sma50") - 1,
            "media50_sobre_media200": lambda: g("sma50") / g("sma200") - 1,
            "cercania_maximo_52s": lambda: g("price") / g("high52"),
            "beneficio_proyectado": lambda: g("proy_ret"),
            "ventanas_8pct": lambda: g("vent_8"),
            "ventanas_baten_spy": lambda: g("vent_spy"),
            "ventanas_positivas": lambda: g("vent_pos"),
            "suavidad_dias_al_alza": lambda: g("suavidad"),
            "revisiones_netas": lambda: (f("rev_up") - f("rev_down")) / (f("rev_up") + f("rev_down"))
            if (_ok(f("rev_up")) and _ok(f("rev_down")) and f("rev_up") + f("rev_down") > 0) else None,
            "crecimiento_eps_esperado": lambda: f("eps_growth_fwd"),
            "crecimiento_eps_proximo_ano": lambda: f("eps_growth_next"),
            "sorpresas_resultados": lambda: f("surprise_avg"),
            "dias_hasta_resultados": lambda: f("dias_hasta_resultados"),
            "roe": lambda: f("roe"),
            "roic": lambda: f("roic"),
            "crecimiento_ingresos": lambda: f("rev_growth"),
            "crecimiento_fcf": lambda: f("fcf_growth"),
            "mejora_margen_operativo": lambda: f("margin_trend"),
            "deuda_capital": lambda: CERO if (_ok(f("debt_to_equity")) and f("debt_to_equity") < 0) else f("debt_to_equity"),  # patrimonio negativo: 0 puntos, no la nota máxima
            "ratio_liquidez": lambda: f("current_ratio"),
            "volatilidad": lambda: g("vol_anual"),
            "caida_maxima": lambda: g("max_dd"),
            "rentabilidad_por_riesgo": lambda: g("sharpe"),
            "sortino": lambda: g("sortino"),
            "beta": lambda: g("beta"),
            "per_esperado": lambda: _alto(f("pe_fwd")),
            "peg": lambda: _alto(f("peg")),
            "ev_ebitda": lambda: _alto(f("ev_ebitda")),
            "rentabilidad_caja_libre": lambda: f("fcf_yield"),
            "rentabilidad_dividendo": lambda: f("dividend_rate") / g("price"),
            "payout_beneficios": lambda: f("payout_ratio"),
            "payout_caja_libre": lambda: f("payout_fcf"),
            "evolucion_acciones": lambda: f("shares_change"),
            "rentabilidad_accionista_total": lambda: f("shareholder_yield"),
        }[nombre]()
    except KeyError:
        sys.exit(f"El subcriterio '{nombre}' del archivo de configuración no existe en el programa.")
    except Exception:
        return None
    return v if (isinstance(v, str) and v == CERO) or _ok(v) else None


def puntuar(nombre, valor, spec, umbrales):
    """Nota de 0 a 10 de un valor según su escala (min/max, percentil o puntos). None si no se puede."""
    if "puntos" in spec:
        pts = sorted((float(x), float(y)) for x, y in spec["puntos"])
    elif "percentil" in spec:
        if nombre not in umbrales:
            return None
        a, b = umbrales[nombre]
        pts = sorted([(a, 0.0), (b, 10.0)])
    else:
        pts = sorted([(float(spec["min"]), 0.0), (float(spec["max"]), 10.0)])
    xs, ys = zip(*pts)
    return float(np.interp(valor, xs, ys))


def calcular_umbrales(m, cfg):
    """Para los subcriterios con 'percentil': los valores del S&P 500 que equivalen a 0 y a 10 puntos."""
    out = {}
    for subs in cfg["criterios"].values():
        for nombre, spec in subs.items():
            if "percentil" in spec and nombre in COL_PRECIO and COL_PRECIO[nombre] in m:
                serie = m[COL_PRECIO[nombre]].dropna()
                if len(serie) >= 20:
                    p0, p10 = spec["percentil"]
                    out[nombre] = (float(serie.quantile(p0 / 100)), float(serie.quantile(p10 / 100)))
    return out


def evaluate(row, fund, cfg, umbrales):
    """Evalúa todos los subcriterios. Devuelve un diccionario con:
      notas   {subcriterio: nota 0-10, None si no se encontró el dato, NA si no aplica}
      pesos   {subcriterio: peso}      bloque {subcriterio: bloque}
      faltas  textos agrupados por bloque con lo no encontrado      na  lo que no aplica
    """
    notas, pesos, bloque = {}, {}, {}
    faltan, no_aplica = {}, []
    for b, subs in cfg["criterios"].items():
        for nombre, spec in subs.items():
            pesos[nombre], bloque[nombre] = spec["peso"], b
            sin_sentido = (cfg.get("no_aplica_por_sector") or {}).get(getattr(row, "sector", None), [])
            v = NA if nombre in sin_sentido else extraer(nombre, row, fund, cfg)
            if v == NA:
                notas[nombre] = NA
                no_aplica.append(nombre)
            elif v == CERO:
                notas[nombre] = 0.0
            elif v is None:
                notas[nombre] = None
                faltan.setdefault(b, []).append(nombre)
            else:
                notas[nombre] = puntuar(nombre, v, spec, umbrales)
                if notas[nombre] is None:
                    faltan.setdefault(b, []).append(nombre)
    faltas = [f"{b}: " + ", ".join(ns) for b, ns in faltan.items()]
    return {"notas": notas, "pesos": pesos, "bloque": bloque, "faltas": faltas, "na": no_aplica}


def match_pct(ev):
    """Devuelve (repartido, estricto, cobertura), los tres en %.
      repartido: los subcriterios sin datos no cuentan; su peso se reparte entre el resto.
      estricto:  lo no encontrado cuenta como 0 (sobre el peso total).
      cobertura: % del peso total para el que había datos.
    Los 'no aplica' no cuentan en ninguno de los tres."""
    notas, pesos = ev["notas"], ev["pesos"]
    aplican = {n: w for n, w in pesos.items() if notas[n] != NA}
    total = sum(aplican.values())
    con_datos = {n: w for n, w in aplican.items() if notas[n] is not None}
    den = sum(con_datos.values())
    repartido = round(100 * sum(w * notas[n] / 10 for n, w in con_datos.items()) / den, 1) if den else None
    estricto = round(100 * sum(w * (notas[n] or 0) / 10 for n, w in con_datos.items()) / total, 1) if total else None
    cobertura = round(100 * den / total, 1) if total else None
    return repartido, estricto, cobertura


def puntos_bloques(ev):
    """% de cada bloque (sobre los datos disponibles de ese bloque)."""
    out = {}
    for b in dict.fromkeys(ev["bloque"].values()):
        subs = [n for n in ev["pesos"] if ev["bloque"][n] == b and ev["notas"][n] not in (None, NA)]
        w = sum(ev["pesos"][n] for n in subs)
        out[b] = round(100 * sum(ev["pesos"][n] * ev["notas"][n] / 10 for n in subs) / w, 1) if w else None
    return out


# -------------------------------------------------------------------- avisos
def send_alert(text):
    print(text)
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        try:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": chat, "text": text}, timeout=15,
            )
        except Exception as e:
            print(f"(No se pudo enviar a Telegram: {e})")


# ------------------------------------------------------- registro de señales
HORIZONTES = {"3m": 91, "6m": 182, "9m": 274}      # días naturales desde el aviso
COLS_BASE = ["fecha", "ticker", "sector", "precio_entrada", "spy_entrada", "match_repartido_%",
             "match_estricto_%", "cobertura_%", "proyeccion_6m_%", "no_encontrado", "avisado",
             "version_reglas", "vol_anual_%", "consistencia_%", "dias_hasta_resultados",
             "cambio_5d_%", "cambio_1m_%", "puesto_sector"]
COLS_RESULTADO = [c for h in HORIZONTES for c in (f"precio_{h}", f"rent_{h}_%", f"spy_{h}_%")]


def cols_registro(cfg):
    subs = [n for b in cfg["criterios"].values() for n in b]
    return COLS_BASE + [f"nota_{n}" for n in subs] + COLS_RESULTADO


def _leer_registro(f, cfg):
    """Lee el registro conservando las columnas de versiones anteriores (no se pierde ningún dato)."""
    cols = cols_registro(cfg)
    if f.exists():
        reg = pd.read_csv(f)
        extra = [c for c in reg.columns if c not in cols]
        return reg.reindex(columns=cols + extra), cols + extra
    return pd.DataFrame(columns=cols), cols


def registrar_senales(df, spy_ult, hoy, col, cfg):
    """Guarda en registro_senales.csv las candidatas que superan el umbral de registro,
    como mucho una vez cada `dias_entre_registros` días por acción."""
    f = BASE / "registro_senales.csv"
    reg, cols = _leer_registro(f, cfg)
    subs = [n for b in cfg["criterios"].values() for n in b]
    nuevas = []
    cand = df[df["cumple_obligatorios"] & (df[col] >= cfg["umbral_registro"])]
    for _, r in cand.iterrows():
        previos = reg[reg["ticker"] == r.ticker]
        if len(previos):
            ultimo = pd.to_datetime(previos["fecha"]).max().date()
            if (date.fromisoformat(hoy) - ultimo).days < cfg["dias_entre_registros"]:
                continue
        nuevas.append({
            "fecha": hoy, "ticker": r.ticker, "sector": r.sector, "precio_entrada": r.precio,
            "spy_entrada": round(float(spy_ult), 2), "match_repartido_%": r["match_repartido_%"],
            "match_estricto_%": r["match_estricto_%"], "cobertura_%": r["cobertura_%"],
            "proyeccion_6m_%": r["proyeccion_6m_%"], "no_encontrado": r["no_encontrado"],
            "avisado": bool(r[col] >= cfg["umbral_aviso"]),
            "version_reglas": cfg.get("version_reglas", ""),
            "vol_anual_%": r["vol_anual_%"], "consistencia_%": r["consistencia_%"],
            "dias_hasta_resultados": r["dias_hasta_resultados"],
            "cambio_5d_%": r["cambio_5d_%"], "cambio_1m_%": r["cambio_1m_%"], "puesto_sector": r["puesto_sector"],
            **{f"nota_{n}": r[f"nota_{n}"] for n in subs},     # nota de cada subcriterio en ese momento
        })
    if nuevas:
        nuevo = pd.DataFrame(nuevas)
        reg = pd.concat([reg, nuevo], ignore_index=True) if len(reg) else nuevo
        reg.reindex(columns=cols).to_csv(f, index=False)
    return len(nuevas)


def seguimiento(cfg):
    """Rellena en el registro lo que pasó a 3, 6 y 9 meses de cada señal y lo compara con el S&P 500."""
    f = BASE / "registro_senales.csv"
    if not f.exists():
        print("Todavía no hay señales registradas (se registran al ejecutar sin --sin-avisos).")
        return
    reg, cols = _leer_registro(f, cfg)
    reg["fecha"] = pd.to_datetime(reg["fecha"])
    ref = cfg["regimen_mercado"]["referencia"]
    tickers = sorted(set(reg["ticker"]) | {ref})
    data = yf.download(tickers, start=reg["fecha"].min().strftime("%Y-%m-%d"),
                       auto_adjust=True, progress=False, threads=True)["Close"]
    if getattr(data.index, "tz", None) is not None:
        data.index = data.index.tz_localize(None)

    for i, r in reg.iterrows():
        for h, dias in HORIZONTES.items():
            if pd.notna(r[f"rent_{h}_%"]):
                continue
            objetivo = r["fecha"] + pd.Timedelta(days=dias)
            if objetivo > data.index[-1]:
                continue                                   # el plazo aún no se ha cumplido
            idx = data.index.searchsorted(objetivo)
            p, s_ = data[r["ticker"]].iloc[idx], data[ref].iloc[idx]
            if pd.isna(p) or pd.isna(s_):
                continue
            reg.loc[i, f"precio_{h}"] = round(float(p), 2)
            reg.loc[i, f"rent_{h}_%"] = round(100 * (p / r["precio_entrada"] - 1), 1)
            reg.loc[i, f"spy_{h}_%"] = round(100 * (s_ / r["spy_entrada"] - 1), 1)

    reg["fecha"] = reg["fecha"].dt.strftime("%Y-%m-%d")
    reg.to_csv(f, index=False)

    objetivo_pct = 100 * cfg["obligatorios"]["proyeccion"]["beneficio_min"]
    print(f"\nRESUMEN DE SEÑALES (rentabilidad desde el aviso; objetivo mínimo {objetivo_pct:.1f} %)")
    for nombre, sub_reg in [("avisadas", reg[reg["avisado"] == True]), ("todas las registradas", reg)]:  # noqa: E712
        print(f"- {nombre}:")
        for h in HORIZONTES:
            sub = sub_reg[sub_reg[f"rent_{h}_%"].notna()]
            if sub.empty:
                print(f"    {h}: aún no hay señales con ese plazo cumplido")
                continue
            r_, s_ = sub[f"rent_{h}_%"], sub[f"spy_{h}_%"]
            aviso = "  (¡muestra pequeña: no sacar conclusiones!)" if len(sub) < 30 else ""
            print(f"    {h}: {len(sub)} señales | media {r_.mean():.1f} % | mediana {r_.median():.1f} % | "
                  f"llegan al objetivo: {100 * (r_ >= objetivo_pct).mean():.0f} % | "
                  f"S&P 500 mismas fechas: {s_.mean():.1f} % | superan al S&P: {100 * (r_ > s_).mean():.0f} %{aviso}")


def load_json(path):
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except Exception:
        return {}


# ------------------------------------------------------------------ explicar
def _fmt_valor(v):
    if v is None:
        return "NO ENCONTRADO"
    if isinstance(v, str):
        return "no aplica" if v == NA else "(sin dividendo)"
    return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.1f}"


def explicar(t, m, umbrales, pre, candidatos, df, cache, dias_cache, cfg, col):
    """Explica paso a paso por qué una acción sale (o no sale) en la lista."""
    t = t.upper()
    print("\n" + "=" * 78 + f"\nEXPLICACIÓN DE {t}\n" + "=" * 78)
    if t not in m.index:
        print("No está en el S&P 500 analizado, o no tiene al menos un año de histórico, o falló su descarga.")
        return
    row = m.loc[t]
    fund, _ = get_fundamentals_cached(t, cache, dias_cache)
    ajuste = (cfg.get("ajuste_sector") or {}).get(row.sector, 0)
    print(f"Sector: {row.sector} | variación: {100 * row.ret_5d:+.1f} % en 5 sesiones, "
          f"{100 * row.ret_1m:+.1f} % en el último mes, {100 * row.ret_6m:+.1f} % en 6 meses")

    print("\n1) Filtros obligatorios (si falla uno, se descarta):")
    det = filtros_detalle(row, fund, cfg)
    for nombre, cumple, texto in det:
        print(f"   [{'OK   ' if cumple else 'FALLA'}] {nombre}: {texto}")
    pasa = all(c for _, c, _ in det)

    orden = sorted(pre, key=pre.get, reverse=True)
    if t in pre:
        pos = orden.index(t) + 1
        corte = pre[candidatos[-1]] if candidatos else float("nan")
        estado = "pasó a la fase 2" if t in candidatos else "NO llegó a la fase 2 (quedó fuera del corte)"
        print(f"\n2) Fase 1 (solo precios): puesto {pos} de {len(orden)} con {pre[t]:.1f} puntos; "
              f"el corte de las {len(candidatos)} candidatas estaba en {corte:.1f}. -> {estado}.")
    else:
        print("\n2) Fase 1: no superó los filtros obligatorios de precio, así que ni siquiera se puntuó.")

    ev = evaluate(row, fund, cfg, umbrales)
    rep_, est_, cob_ = match_pct(ev)
    filas = []
    for n, nota in ev["notas"].items():
        valor = NA if nota == NA else extraer(n, row, fund, cfg)
        peso = ev["pesos"][n]
        filas.append({"bloque": ev["bloque"][n], "subcriterio": n, "valor": _fmt_valor(valor),
                      "nota_0_10": "—" if nota in (None, NA) else f"{nota:.1f}",
                      "peso": peso, "puntos": "—" if nota in (None, NA) else f"{peso * nota / 10:.2f}"})
    print("\n3) Puntuación detallada (valor -> nota de 0 a 10 -> puntos = peso x nota / 10):")
    print(pd.DataFrame(filas).to_string(index=False))
    perdidas = sorted(((ev["pesos"][n] * (10 - x) / 10, n) for n, x in ev["notas"].items()
                       if x not in (None, NA)), reverse=True)[:6]
    print("\n   Donde más puntos pierde: " + ", ".join(f"{n} (-{p:.1f})" for p, n in perdidas))
    if ev["faltas"]:
        print("   Sin datos: " + " | ".join(ev["faltas"]))
    ajustado_r = None if rep_ is None else round(rep_ - ajuste, 1)
    ajustado_e = None if est_ is None else round(est_ - ajuste, 1)
    extra = f"  (ajuste por sector {row.sector}: -{ajuste} puntos)" if ajuste else ""
    print(f"\n   Resultado: repartido {ajustado_r} % | estricto {ajustado_e} % | cobertura {cob_} %{extra}")
    print("   Por bloque: " + " | ".join(f"{b} {v}" for b, v in puntos_bloques(ev).items()))

    print("\n4) Posición en la lista final:")
    if df is not None and not df.empty and t in set(df["ticker"]):
        lista = list(df["ticker"])
        pos = lista.index(t) + 1
        puesto15 = df[col].iloc[min(14, len(df) - 1)]
        print(f"   Puesto {pos} de {len(df)} (según {col}). La nota de la acción en el puesto 15 era {puesto15}; "
              f"el umbral de aviso es {cfg['umbral_aviso']}.")
        fila = df[df["ticker"] == t].iloc[0]
        lim = cfg.get("max_por_sector")
        if lim:
            print(f"   Puesto {int(fila['puesto_sector'])} dentro de {row.sector}; el límite es {lim} por sector"
                  + ("" if fila["dentro_limite"] else " -> QUEDA FUERA de la tabla y de los avisos por ese límite") + ".")
    elif not pasa:
        print("   No aparece porque falla algún filtro obligatorio (ver punto 1).")
    elif t not in candidatos:
        print("   No aparece porque no llegó a la fase 2 (ver punto 2).")
    else:
        print("   No aparece en la lista final.")


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BASE / "config_sp500.yaml"))
    ap.add_argument("--sin-avisos", action="store_true",
                    help="solo informe y CSV: no registra señales ni envía avisos")
    ap.add_argument("--seguimiento", action="store_true",
                    help="actualiza el registro de señales con lo ocurrido a 3, 6 y 9 meses")
    ap.add_argument("--explicar", metavar="TICKER",
                    help="explica por qué una acción (p. ej. GWW) sale o no sale en la lista; no registra ni avisa")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    hoy = date.today().isoformat()
    if args.seguimiento:
        seguimiento(cfg)
        return
    col = "match_repartido_%" if cfg.get("porcentaje_para_avisos", "repartido") == "repartido" else "match_estricto_%"

    universe = get_universe().set_index("ticker")
    ref = cfg["regimen_mercado"]["referencia"]
    print(f"Descargando precios de {len(universe)} acciones...")
    close, volume = download_prices(universe.index, cfg["historico"], ref)

    # Contexto de mercado (informativo)
    n = cfg["regimen_mercado"]["media_dias"]
    spy_full = close[ref]
    spy = spy_full.dropna()
    spy_ult = spy.iloc[-1]
    sobre_media = spy_ult > spy.rolling(n).mean().iloc[-1]
    regimen = f"{ref} {'POR ENCIMA' if sobre_media else 'POR DEBAJO'} de su media de {n} días"
    close, volume = close.drop(columns=ref), volume.drop(columns=ref)

    # Fase 1: solo precios, para todo el índice
    m = price_metrics(close, volume, universe["sector"], cfg["obligatorios"]["proyeccion"],
                      cfg["ventanas"], spy_full)
    if "vent_8" in m:                        # ayuda a calibrar la constancia
        serie = m["vent_8"].dropna()
        if len(serie):
            tramos = " | ".join(f"al menos {int(u * 100)} %: {int((serie >= u).sum())}"
                                for u in (0.5, 0.6, 0.7, 0.8, 0.9))
            print(f"Constancia: acciones (de {len(serie)}) que subieron más de "
                  f"{100 * cfg['ventanas']['rentabilidad_min']:.0f} % en ... de las {int(m['vent_n'].iloc[0])} "
                  f"ventanas de {cfg['ventanas']['ventana_dias']} sesiones: {tramos}")
    umbrales = calcular_umbrales(m, cfg)
    ajustes = cfg.get("ajuste_sector") or {}        # puntos que se restan por sector (preferencia de riesgo)
    pre = {}
    for t, row in m.iterrows():
        if passes_mandatory(row, {}, cfg):
            pre[t] = (match_pct(evaluate(row, {}, cfg, umbrales))[0] or 0) - ajustes.get(row.sector, 0)
    candidatos = sorted(pre, key=pre.get, reverse=True)[: cfg["candidatos_fundamentales"]]

    # Fase 2: fundamentales solo para los candidatos (más lenta; con memoria en disco)
    cartera = []
    pf = BASE / "portfolio.txt"
    if pf.exists():
        cartera = [x.strip().upper() for x in pf.read_text().splitlines() if x.strip()]
    a_revisar = list(dict.fromkeys(candidatos + [t for t in cartera if t in m.index]))
    print(f"Analizando fundamentales de {len(a_revisar)} acciones (la primera vez tarda; luego usa la memoria)...")
    for t in cartera:
        if t not in m.index:
            print(f"Aviso: {t} (de tu cartera) no está en el S&P 500 analizado o no tiene histórico suficiente.")

    cache_f = BASE / "cache_fundamentales.json"
    cache = load_json(cache_f)
    dias_cache, pausa = cfg.get("cache_fundamentales_dias", 3), cfg.get("pausa_entre_descargas", 0.3)
    filas = []
    for i, t in enumerate(a_revisar, 1):
        row = m.loc[t]
        fund, de_memoria = get_fundamentals_cached(t, cache, dias_cache)
        if not de_memoria and pausa:
            time.sleep(pausa)
        if i % 20 == 0:
            print(f"  {i}/{len(a_revisar)}")
            if dias_cache:                    # guarda lo descargado: si se corta, la próxima vez continúa
                try:
                    cache_f.write_text(json.dumps(cache))
                except Exception:
                    pass
        cumple = passes_mandatory(row, fund, cfg)
        if not cumple and t not in cartera:
            continue          # las posiciones de tu cartera se evalúan siempre
        ev = evaluate(row, fund, cfg, umbrales)
        rep, est, cob = match_pct(ev)
        aj = ajustes.get(row.sector, 0)
        rep = None if rep is None else round(rep - aj, 1)
        est = None if est is None else round(est - aj, 1)
        bl = puntos_bloques(ev)
        filas.append({"ticker": t, "sector": row.sector, "match_repartido_%": rep,
                      "match_estricto_%": est, "cobertura_%": cob, "ajuste_sector": aj,
                      "cumple_obligatorios": cumple, "precio": round(row.price, 2),
                      "proyeccion_6m_%": round(100 * row.proy_ret, 1),
                      "vol_anual_%": round(100 * row.vol_anual, 1) if _ok(row.vol_anual) else None,
                      "caida_max_%": round(100 * row.max_dd, 1) if _ok(row.max_dd) else None,
                      "consistencia_%": round(100 * row.vent_8) if _ok(getattr(row, "vent_8", None)) else None,
                      "cambio_5d_%": round(100 * row.ret_5d, 1) if _ok(row.ret_5d) else None,
                      "cambio_1m_%": round(100 * row.ret_1m, 1) if _ok(row.ret_1m) else None,
                      "dias_hasta_resultados": fund.get("dias_hasta_resultados"),
                      "no_encontrado": "; ".join(ev["faltas"]) or "-",
                      "no_aplica": ", ".join(ev["na"]) or "-",
                      **{f"{b}_%": v for b, v in bl.items()},
                      **{f"nota_{k}": (None if v is None else (v if v == NA else round(v, 1)))
                         for k, v in ev["notas"].items()}})
    if dias_cache:
        try:
            cache_f.write_text(json.dumps(cache))
        except Exception as e:
            print(f"(No se pudo guardar la memoria de datos: {e})")
    if not filas:
        print("Ninguna acción supera los filtros obligatorios.")
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(filas).sort_values(col, ascending=False)
        # Puesto dentro de su sector (solo entre las que cumplen los filtros) y límite por sector
        df["puesto_sector"] = 999
        base_ok = df[df["cumple_obligatorios"]]
        rk = base_ok[col].fillna(-1e9).groupby(base_ok["sector"]).rank(ascending=False, method="first")
        df.loc[base_ok.index, "puesto_sector"] = rk.astype(int)
        maxs = cfg.get("max_por_sector")
        if maxs:        # las de tu cartera y las que no cumplen filtros no se ocultan nunca
            df["dentro_limite"] = (df["puesto_sector"] <= maxs) | df["ticker"].isin(cartera) | ~df["cumple_obligatorios"]
        else:
            df["dentro_limite"] = True
        df.to_csv(BASE / f"resultados_{hoy}.csv", index=False)

    if filas and not args.explicar:
        # Informe
        bloques = list(cfg["criterios"])
        print(f"\nContexto: {regimen}")
        print("repartido = lo no encontrado no cuenta | estricto = lo no encontrado cuenta como 0 | "
              "cobertura = % del peso con datos")
        vista = ["ticker", "sector", "match_repartido_%", "match_estricto_%", "cobertura_%",
                 "precio", "cambio_5d_%", "cambio_1m_%", "proyeccion_6m_%", "vol_anual_%", "dias_hasta_resultados"]
        top = df[df["dentro_limite"]].head(15)
        ocultas = int((~df["dentro_limite"]).sum())
        if ocultas:
            print(f"(Límite de {cfg['max_por_sector']} por sector: {ocultas} acciones quedan fuera de esta tabla; "
                  f"siguen en el archivo de resultados con su puesto dentro del sector.)")
        print(top[vista].to_string(index=False))
        print("\nNota por bloque (0-100, sobre los datos disponibles de cada bloque):")
        print(top[["ticker"] + [f"{b}_%" for b in bloques]].to_string(index=False))
        for _, r in top.iterrows():
            extra = []
            if r["no_encontrado"] != "-":
                extra.append(f"sin datos: {r['no_encontrado']}")
            if r["no_aplica"] != "-":
                extra.append(f"no aplica: {r['no_aplica']}")
            if extra:
                print(f"  {r['ticker']}: " + " | ".join(extra))

    if args.explicar:
        explicar(args.explicar, m, umbrales, pre, candidatos, df, cache, dias_cache, cfg, col)
        return
    if not filas:
        return

    if args.sin_avisos:
        return
    estado_f = BASE / "avisos_enviados.json"
    estado = load_json(estado_f)

    registradas = registrar_senales(df[~df["ticker"].isin(cartera)], spy_ult, hoy, col, cfg)
    if registradas:
        print(f"Registradas {registradas} señales nuevas en registro_senales.csv")

    def puede_avisar(clave):
        ultimo = estado.get(clave)
        return (not ultimo) or (date.fromisoformat(hoy) - date.fromisoformat(ultimo)).days >= cfg["repetir_aviso_dias"]

    def resumen(r):
        nota = "" if r["no_encontrado"] == "-" else f" | Sin datos: {r['no_encontrado']}"
        return (f"{r['match_repartido_%']}% repartido / {r['match_estricto_%']}% estricto "
                f"(cobertura {r['cobertura_%']}%){nota}")

    mensajes = []
    # Nuevas candidatas (las que ya tienes en cartera no se vuelven a avisar como entrada)
    nuevas = df[df["cumple_obligatorios"] & df["dentro_limite"] & (df[col] >= cfg["umbral_aviso"])
                & ~df["ticker"].isin(cartera)]
    for _, r in nuevas.iterrows():
        clave = f"{r.ticker}:entrada"
        if puede_avisar(clave):
            mensajes.append(f"{r.ticker} ({r.sector}): {resumen(r)} | precio {r.precio}, "
                            f"proyección a 6 meses {r['proyeccion_6m_%']}%")
            estado[clave] = hoy
    # Posiciones de tu cartera: dos niveles de aviso (85 % y 80 %, o incumple obligatorios)
    for _, r in df[df["ticker"].isin(cartera)].iterrows():
        if not r.cumple_obligatorios:
            nivel, txt = 2, f"REVISAR URGENTE {r.ticker}: ya no cumple los filtros obligatorios ({resumen(r)})"
        elif r[col] < cfg["umbral_salida_critico"]:
            nivel, txt = 2, f"REVISAR URGENTE {r.ticker}: por debajo de {cfg['umbral_salida_critico']}% ({resumen(r)})"
        elif r[col] < cfg["umbral_salida"]:
            nivel, txt = 1, f"REVISAR {r.ticker}: por debajo de {cfg['umbral_salida']}% ({resumen(r)})"
        else:
            continue
        clave = f"{r.ticker}:salida{nivel}"
        if puede_avisar(clave):
            mensajes.append(txt)
            estado[clave] = hoy
    if mensajes:
        send_alert(f"Screener S&P 500 - {hoy}\n{regimen}\n" + "\n\n".join(mensajes))
    else:
        print("Sin avisos nuevos.")
    estado_f.write_text(json.dumps(estado, indent=2))


if __name__ == "__main__":
    main()
