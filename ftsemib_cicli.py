import os
import json
import webbrowser
from datetime import datetime
from zoneinfo import ZoneInfo
import yfinance as yf
import pandas as pd
import numpy as np

# ==============================================================================
# 1. PARAMETRI DI CONFIGURAZIONE (FTSE MIB)
# ==============================================================================
TICKER = "FTSEMIB.MI"
START_DATE = "2022-01-01"

# Durate cicliche in giorni di borsa aperta
CICLO_3G = 3            # Micro-ciclo a 3 giorni
CICLO_SETTIMANALE = 5   # Ciclo settimanale (~5 sedute)
CICLO_BREVE = 10        # ~2 settimane
CICLO_MENSILE = 22      # ~1 mese di borsa (T+2)
CICLO_INTERMEDIO = 66   # ~1 trimestre (T+3)

# Gestione del rischio, target e costi realistici
ATR_PERIOD = 14
ATR_STOP_MULT = 2.0
ATR_TARGET1_MULT = 2.0
ATR_TARGET2_MULT = 4.0
COMMISSIONE_PCT = 0.001 # 0.10% per eseguito

# Percorsi automatici nella stessa cartella dello script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_CSV_STORICO = os.path.join(BASE_DIR, "ftsemib_storico_cicli.csv")
FILE_XLSX_STORICO = os.path.join(BASE_DIR, "ftsemib_storico_cicli.xlsx")
FILE_XLSX_PIANO = os.path.join(BASE_DIR, "ftsemib_piano_operativo.xlsx")
FILE_HTML_DASHBOARD = os.path.join(BASE_DIR, "to_borsa.html")


# ==============================================================================
# 2. SCARICAMENTO DATI E CALCOLO INDICATORI CICLICI (INDICE + INVERSO)
# ==============================================================================
def scarica_dati(ticker: str, start: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    return df


def calcola_cicli(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    cicli = [
        ("3g", CICLO_3G),
        ("settimanale", CICLO_SETTIMANALE),
        ("breve", CICLO_BREVE),
        ("mensile", CICLO_MENSILE),
        ("intermedio", CICLO_INTERMEDIO),
    ]

    for nome, periodo in cicli:
        mezza_onda = max(2, periodo // 2)
        step_vel = 1 if periodo <= 5 else 2

        # --- INDICE (ciclicita' dei minimi / chiusure) ---
        sma = data["Close"].rolling(mezza_onda).mean()
        data[f"osc_{nome}"] = ((data["Close"] - sma) / sma) * 100
        data[f"vel_{nome}"] = data[f"osc_{nome}"].diff(step_vel)

        # --- INVERSO (ciclicita' dei massimi vista al contrario) ---
        sma_inv = data["High"].rolling(mezza_onda).mean()
        data[f"osc_inv_{nome}"] = ((sma_inv - data["High"]) / sma_inv) * 100
        data[f"vel_inv_{nome}"] = data[f"osc_inv_{nome}"].diff(step_vel)

        # Polarita' approssimata del sottociclo: +1 se min finale > min iniziale, -1 se inferiore
        min_fin = data["Low"].rolling(periodo).min()
        min_ini = data["Low"].shift(periodo).rolling(periodo).min()
        data[f"pol_{nome}"] = np.where(min_fin >= min_ini, 1, -1)

        # Posizione relativa nella finestra ciclica (0.0 -> 1.0) per distinguere 1° e 2° 50%
        roll_min = data["Low"].rolling(periodo).min()
        roll_max = data["High"].rolling(periodo).max()
        span = (roll_max - roll_min).replace(0, np.nan)
        data[f"pos_ciclo_{nome}"] = ((data["Close"] - roll_min) / span).fillna(0.5)

    # Vincolo sequenziale sul ciclo mensile (22g) basato sui sottocicli settimanali (5g)
    pol_s = data["pol_settimanale"]
    seq_vincolo_neg = (
        (pol_s.shift(10) == 1)
        & (pol_s.shift(5) == 1)
        & (pol_s == -1)
    )
    data["vincolo_mensile_neg"] = seq_vincolo_neg.astype(int)

    # Swing condizionato (1° 50% del ciclo settimanale) vs incondizionato (2° 50%)
    rottura_min_sett = data["Close"] < data["Low"].shift(1)
    data["swing_condizionato"] = (rottura_min_sett & (data["pos_ciclo_settimanale"] <= 0.5)).astype(int)
    data["swing_incondizionato"] = (rottura_min_sett & (data["pos_ciclo_settimanale"] > 0.5)).astype(int)

    high_low = data["High"] - data["Low"]
    high_close = (data["High"] - data["Close"].shift()).abs()
    low_close = (data["Low"] - data["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    data["ATR"] = tr.rolling(ATR_PERIOD).mean()

    data.dropna(inplace=True)
    return data


# ==============================================================================
# 3. MOTORE SEGNALI CON TEMPO > VINCOLO > PREZZO E RECIPROCITA'
# ==============================================================================
def esegui_strategia(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    n = len(data)

    posizione = np.zeros(n, dtype=int)
    segnale = [""] * n
    segnale_inverso = [""] * n
    stop_loss_attivo = np.full(n, np.nan)
    equity = np.ones(n)
    stop_corrente = np.nan

    for i in range(1, n):
        prev = data.iloc[i - 1]
        curr = data.iloc[i]
        pos_prev = posizione[i - 1]

        # Segnali puri del ciclo inverso (partenza ciclo inverso al rialzo/ribasso sui massimi)
        inv_start_up = (prev["osc_inv_3g"] < 0.5) and (prev["vel_inv_3g"] > 0) and (prev["vel_inv_settimanale"] > 0)
        inv_start_down = (prev["osc_inv_3g"] > -0.5) and (prev["vel_inv_3g"] < 0) and (prev["vel_inv_settimanale"] < 0)
        if inv_start_up and not inv_start_down:
            segnale_inverso[i] = "INV_RIALZO"
        elif inv_start_down and not inv_start_up:
            segnale_inverso[i] = "INV_RIBASSO"

        if pos_prev == 0:
            rip_3g_long = (prev["osc_3g"] < 0.5) and (prev["vel_3g"] > 0)
            rip_sett_long = (prev["osc_settimanale"] < 1.0) and (prev["vel_settimanale"] > 0)
            no_vincolo_ribasso = (prev["vincolo_mensile_neg"] == 0) or (prev["Close"] > prev["High"])
            reciprocita_long = prev["vel_inv_settimanale"] < 0
            candela_rialzo = prev["Close"] >= prev["Open"]

            cond_long = rip_3g_long and rip_sett_long and no_vincolo_ribasso and reciprocita_long and candela_rialzo

            esa_3g_short = (prev["osc_3g"] > -0.5) and (prev["vel_3g"] < 0)
            esa_sett_short = (prev["osc_settimanale"] > -1.0) and (prev["vel_settimanale"] < 0)
            swing_o_vincolo_short = (
                (prev["swing_incondizionato"] == 1)
                or (prev["swing_condizionato"] == 1 and prev["vel_breve"] < 0)
                or (prev["vincolo_mensile_neg"] == 1 and prev["vel_3g"] < 0)
            )
            reciprocita_short = prev["vel_inv_settimanale"] > 0
            candela_ribasso = prev["Close"] <= prev["Open"]

            cond_short = esa_3g_short and esa_sett_short and (swing_o_vincolo_short or reciprocita_short) and candela_ribasso

            if cond_long and not cond_short:
                posizione[i] = 1
                prezzo_ing = curr["Open"]
                stop_corrente = prezzo_ing - (ATR_STOP_MULT * prev["ATR"])
                stop_loss_attivo[i] = stop_corrente
                segnale[i] = "BUY_LONG"
                equity[i] = equity[i - 1] * (1 - COMMISSIONE_PCT)

            elif cond_short and not cond_long:
                posizione[i] = -1
                prezzo_ing = curr["Open"]
                stop_corrente = prezzo_ing + (ATR_STOP_MULT * prev["ATR"])
                stop_loss_attivo[i] = stop_corrente
                segnale[i] = "SELL_SHORT"
                equity[i] = equity[i - 1] * (1 - COMMISSIONE_PCT)

            else:
                posizione[i] = 0
                stop_corrente = np.nan
                equity[i] = equity[i - 1]

        elif pos_prev == 1:
            rend_giorno = (curr["Close"] / prev["Close"]) - 1
            if curr["Low"] <= stop_corrente:
                uscita = min(curr["Open"], stop_corrente)
                rend_uscita = (uscita / prev["Close"]) - 1
                equity[i] = equity[i - 1] * (1 + rend_uscita) * (1 - COMMISSIONE_PCT)
                posizione[i] = 0
                stop_loss_attivo[i] = stop_corrente
                segnale[i] = "STOP_LONG"
                stop_corrente = np.nan
                continue

            nuovo_stop = curr["Close"] - (ATR_STOP_MULT * curr["ATR"])
            if np.isnan(stop_corrente) or nuovo_stop > stop_corrente:
                stop_corrente = nuovo_stop

            uscita_long = (
                (prev["swing_incondizionato"] == 1)
                or ((prev["vel_3g"] < 0) and (prev["vel_settimanale"] < 0) and (prev["Close"] < prev["Open"]))
            )
            if uscita_long:
                uscita = curr["Open"]
                rend_uscita = (uscita / prev["Close"]) - 1
                equity[i] = equity[i - 1] * (1 + rend_uscita) * (1 - COMMISSIONE_PCT)
                posizione[i] = 0
                segnale[i] = "EXIT_LONG"
                stop_corrente = np.nan
            else:
                posizione[i] = 1
                stop_loss_attivo[i] = stop_corrente
                equity[i] = equity[i - 1] * (1 + rend_giorno)

        elif pos_prev == -1:
            rend_giorno = -((curr["Close"] / prev["Close"]) - 1)
            if curr["High"] >= stop_corrente:
                uscita = max(curr["Open"], stop_corrente)
                rend_uscita = -((uscita / prev["Close"]) - 1)
                equity[i] = equity[i - 1] * (1 + rend_uscita) * (1 - COMMISSIONE_PCT)
                posizione[i] = 0
                stop_loss_attivo[i] = stop_corrente
                segnale[i] = "STOP_SHORT"
                stop_corrente = np.nan
                continue

            nuovo_stop = curr["Close"] + (ATR_STOP_MULT * curr["ATR"])
            if np.isnan(stop_corrente) or nuovo_stop < stop_corrente:
                stop_corrente = nuovo_stop

            uscita_short = (
                (prev["vel_3g"] > 0)
                and (prev["vel_settimanale"] > 0)
                and (prev["vel_inv_settimanale"] < 0)
                and (prev["Close"] > prev["Open"])
            )
            if uscita_short:
                uscita = curr["Open"]
                rend_uscita = -((uscita / prev["Close"]) - 1)
                equity[i] = equity[i - 1] * (1 + rend_uscita) * (1 - COMMISSIONE_PCT)
                posizione[i] = 0
                segnale[i] = "COVER_SHORT"
                stop_corrente = np.nan
            else:
                posizione[i] = -1
                stop_loss_attivo[i] = stop_corrente
                equity[i] = equity[i - 1] * (1 + rend_giorno)

    data["Posizione"] = posizione
    data["Segnale"] = segnale
    data["Segnale_Inverso"] = segnale_inverso
    data["Stop_Loss_Attivo"] = stop_loss_attivo
    data["Equity_Strategia"] = equity
    data["Equity_BuyHold"] = data["Close"] / data["Close"].iloc[0]
    return data


# ==============================================================================
# 4. GENERAZIONE AUTOMATICA DI to_borsa.html, CSV ED EXCEL
# ==============================================================================
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FTSE MIB — Analisi Ciclica Indice & Inverso</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #162032;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --green: #22c55e;
      --green-bg: rgba(34, 197, 94, 0.14);
      --red: #ef4444;
      --red-bg: rgba(239, 68, 68, 0.14);
      --amber: #f59e0b;
      --blue: #38bdf8;
      --purple: #a78bfa;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 20px;
      line-height: 1.45;
    }
    .container { max-width: 1400px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 14px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
    }
    h1 { font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em; }
    .subtitle { color: var(--muted); font-size: 0.88rem; margin-top: 2px; }
    .badge {
      padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.85rem;
      border: 1px solid var(--border); background: var(--panel);
    }
    .badge.long { color: var(--green); background: var(--green-bg); border-color: rgba(34,197,94,0.4); }
    .badge.short { color: var(--red); background: var(--red-bg); border-color: rgba(239,68,68,0.4); }
    .badge.flat { color: var(--amber); background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.4); }

    .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px; margin-bottom: 20px;
    }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 15px 16px;
    }
    .card-label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .card-val { font-size: 1.4rem; font-weight: 700; margin-top: 4px; }
    .card-sub { color: var(--muted); font-size: 0.8rem; margin-top: 3px; }

    .cycles-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px; margin-bottom: 20px;
    }
    .cycle-card {
      background: var(--panel-alt); border: 1px solid var(--border);
      border-radius: 10px; padding: 13px 15px;
    }
    .cycle-title { font-weight: 600; font-size: 0.92rem; margin-bottom: 8px; display: flex; justify-content: space-between; }
    .cycle-metrics { display: flex; justify-content: space-between; font-size: 0.84rem; margin-top: 4px; }
    .pos { color: var(--green); font-weight: 600; }
    .neg { color: var(--red); font-weight: 600; }

    .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
    @media (max-width: 900px) { .two-col { grid-template-columns: 1fr; } }

    .plan-box h3 { font-size: 1rem; margin-bottom: 10px; display: flex; align-items: center; gap: 8px; }
    .plan-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    .plan-table td { padding: 7px 6px; border-bottom: 1px solid rgba(51,65,85,0.6); }
    .plan-table td:last-child { text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }

    .chart-box {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 16px; margin-bottom: 20px;
    }
    .chart-header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 10px; margin-bottom: 12px;
    }
    .chart-header h2 { font-size: 1.02rem; font-weight: 600; }
    .legend-hint { font-size: 0.8rem; color: var(--muted); }
    .toggles { display: flex; flex-wrap: wrap; gap: 8px; }
    .toggle-btn {
      background: var(--bg); color: var(--muted); border: 1px solid var(--border);
      padding: 4px 10px; border-radius: 6px; font-size: 0.78rem; cursor: pointer;
    }
    .toggle-btn.active { color: var(--text); border-color: var(--blue); background: rgba(56,189,248,0.12); }
    .canvas-wrap { position: relative; height: 320px; width: 100%; }
    .candle-wrap { position: relative; height: 390px; width: 100%; }
    .vol-note { font-size: 0.78rem; color: var(--amber); margin-top: 8px; display: none; }
    .canvas-wrap-sm { position: relative; height: 230px; width: 100%; }

    .table-wrap { overflow-x: auto; }
    table.signals { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    table.signals th, table.signals td {
      padding: 9px 10px; text-align: left; border-bottom: 1px solid var(--border);
      font-variant-numeric: tabular-nums;
    }
    table.signals th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }

    .sim-box {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 16px; margin-bottom: 20px;
    }
    .sim-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px; margin-top: 12px; margin-bottom: 14px;
    }
    .sim-field label {
      display: block; color: var(--muted); font-size: 0.76rem;
      text-transform: uppercase; letter-spacing: 0.03em; margin-bottom: 4px;
    }
    .sim-field input, .sim-field select {
      width: 100%; background: var(--bg); color: var(--text);
      border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px;
      font-size: 0.9rem; font-variant-numeric: tabular-nums;
    }
    .sim-field input:focus, .sim-field select:focus {
      outline: none; border-color: var(--blue);
    }
    .sim-actions {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px;
    }
    .btn-primary {
      background: var(--blue); color: #081226; font-weight: 700;
      border: none; border-radius: 7px; padding: 8px 14px; font-size: 0.84rem; cursor: pointer;
    }
    .btn-secondary {
      background: var(--bg); color: var(--text); font-weight: 600;
      border: 1px solid var(--border); border-radius: 7px; padding: 8px 12px; font-size: 0.84rem; cursor: pointer;
    }
    .btn-danger {
      background: rgba(239,68,68,0.12); color: #fca5a5; font-weight: 600;
      border: 1px solid rgba(239,68,68,0.35); border-radius: 7px; padding: 8px 12px; font-size: 0.84rem; cursor: pointer;
    }
    .sim-summary {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px; background: var(--panel-alt); border: 1px solid var(--border);
      border-radius: 8px; padding: 12px; margin-bottom: 14px;
    }
    .sim-stat-label { color: var(--muted); font-size: 0.74rem; text-transform: uppercase; }
    .sim-stat-val { font-size: 1.15rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
    .del-btn {
      background: transparent; color: var(--muted); border: 1px solid var(--border);
      border-radius: 5px; padding: 2px 7px; font-size: 0.76rem; cursor: pointer;
    }
    .del-btn:hover { color: var(--red); border-color: var(--red); }

    .sig-pill {
      padding: 3px 8px; border-radius: 5px; font-weight: 700; font-size: 0.76rem; display: inline-block;
    }
    .sig-BUY_LONG { background: var(--green-bg); color: var(--green); }
    .sig-SELL_SHORT { background: var(--red-bg); color: var(--red); }
    .sig-EXIT_LONG, .sig-STOP_LONG { background: rgba(34,197,94,0.08); color: #86efac; }
    .sig-COVER_SHORT, .sig-STOP_SHORT { background: rgba(239,68,68,0.08); color: #fca5a5; }
  </style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>FTSE MIB — Dashboard Analisi Ciclica Indice & Inverso</h1>
      <div class="subtitle" id="sub-info">Caricamento dati...</div>
    </div>
    <div id="pos-badge" class="badge flat">STATO: IN ATTESA</div>
  </header>

  <div class="kpi-grid">
    <div class="card">
      <div class="card-label">Ultimo Prezzo Chiusura</div>
      <div class="card-val" id="kpi-close">—</div>
      <div class="card-sub" id="kpi-atr">ATR(14): —</div>
    </div>
    <div class="card">
      <div class="card-label">Rendimento Strategia (Backtest)</div>
      <div class="card-val" id="kpi-rend">—</div>
      <div class="card-sub" id="kpi-bh">Buy & Hold: —</div>
    </div>
    <div class="card">
      <div class="card-label">Operazioni Long / Short</div>
      <div class="card-val" id="kpi-trades">—</div>
      <div class="card-sub" id="kpi-dd">Max Drawdown: —</div>
    </div>
    <div class="card">
      <div class="card-label">Vincoli, Swing & Inverso</div>
      <div class="card-val" style="font-size:1.05rem;" id="kpi-levels">—</div>
      <div class="card-sub" id="kpi-stop">Stop attivo: —</div>
    </div>
  </div>

  <div class="cycles-grid" id="cycles-container"></div>


  <div class="sim-box" id="sim-section">
    <div class="chart-header">
      <h2>Simulatore Ingressi Personali (LONG / SHORT) & Performance</h2>
      <div class="legend-hint" id="sim-comm-hint">Commissioni considerate: 0.10% ingresso + 0.10% uscita</div>
    </div>

    <div class="sim-grid">
      <div class="sim-field">
        <label for="sim-side">Direzione</label>
        <select id="sim-side">
          <option value="LONG">LONG (Rialzo)</option>
          <option value="SHORT">SHORT (Ribasso)</option>
        </select>
      </div>
      <div class="sim-field">
        <label for="sim-entry">Prezzo Ingresso (pt)</label>
        <input type="number" step="0.01" id="sim-entry" />
      </div>
      <div class="sim-field">
        <label for="sim-exit">Prezzo Uscita / Attuale (pt)</label>
        <input type="number" step="0.01" id="sim-exit" />
      </div>
      <div class="sim-field">
        <label for="sim-stop">Stop Loss Rif. (pt)</label>
        <input type="number" step="0.01" id="sim-stop" />
      </div>
      <div class="sim-field">
        <label for="sim-capital">Capitale Allocato (€)</label>
        <input type="number" step="100" min="100" id="sim-capital" value="10000" />
      </div>
    </div>

    <div class="sim-actions">
      <button type="button" class="btn-primary" id="btn-add-sim">+ Aggiungi alla simulazione</button>
      <button type="button" class="btn-secondary" id="btn-sync-close">Usa ultimo prezzo (Chiusura)</button>
      <button type="button" class="btn-danger" id="btn-clear-sim">Svuota lista</button>
    </div>

    <div class="sim-summary">
      <div>
        <div class="sim-stat-label">Performance Operazione Attuale</div>
        <div class="sim-stat-val" id="sim-curr-perf">—</div>
      </div>
      <div>
        <div class="sim-stat-label">Punti / Rischio Stop</div>
        <div class="sim-stat-val" id="sim-curr-pts">—</div>
      </div>
      <div>
        <div class="sim-stat-label">Totale Salvato (€ / %)</div>
        <div class="sim-stat-val" id="sim-tot-perf">—</div>
      </div>
      <div>
        <div class="sim-stat-label">Dettaglio Long / Short</div>
        <div class="sim-stat-val" id="sim-tot-split">—</div>
      </div>
    </div>

    <div class="table-wrap">
      <table class="signals">
        <thead>
          <tr>
            <th>Dir.</th>
            <th>Ingresso</th>
            <th>Uscita</th>
            <th>Stop</th>
            <th>Punti</th>
            <th>Perf. Netta %</th>
            <th>P&L Netto (€)</th>
            <th>Azioni</th>
          </tr>
        </thead>
        <tbody id="sim-body"></tbody>
      </table>
    </div>
  </div>

  <div class="two-col">
    <div class="card plan-box">
      <h3><span style="color:var(--green);">▲</span> Piano Operativo LONG (Partenza Rialzo Indice)</h3>
      <table class="plan-table" id="table-long"></table>
    </div>
    <div class="card plan-box">
      <h3><span style="color:var(--red);">▼</span> Piano Operativo SHORT (Partenza Ribasso Indice)</h3>
      <table class="plan-table" id="table-short"></table>
    </div>
  </div>

  <div class="chart-box">
    <div class="chart-header">
      <h2>1. Grafico INDICE (Candele OHLC & Volumi) — FTSE MIB & Segnali Operativi</h2>
      <div class="legend-hint">Candele giornaliere + volumi • ▲ ingresso LONG • ▼ ingresso SHORT • ● uscita/stop</div>
    </div>
    <div class="candle-wrap" id="candleChart"></div>
    <div class="vol-note" id="vol-note">Nota: Yahoo Finance riporta volume 0 o non disponibile per questo indice su alcune sedute.</div>
  </div>

  <div class="chart-box">
    <div class="chart-header">
      <h2>2. Grafico INVERSO (Massimi Rovesciati) — Reciprocità Ciclica</h2>
      <div class="legend-hint">Scala rovesciata: valli = massimi dell'indice (partenza cicli inversi)</div>
    </div>
    <div class="canvas-wrap"><canvas id="inverseChart"></canvas></div>
  </div>

  <div class="chart-box">
    <div class="chart-header">
      <h2>3. Oscillatori Ciclici Indice & Inverso (%)</h2>
      <div class="toggles" id="cycle-toggles"></div>
    </div>
    <div class="canvas-wrap-sm"><canvas id="cycleChart"></canvas></div>
  </div>

  <div class="chart-box">
    <div class="chart-header">
      <h2>Storico Ultimi Segnali Generati</h2>
    </div>
    <div class="table-wrap">
      <table class="signals">
        <thead>
          <tr>
            <th>Data</th>
            <th>Segnale</th>
            <th>Prezzo</th>
            <th>Ciclo 3g</th>
            <th>Settimanale</th>
            <th>Inverso 5g</th>
            <th>Mensile (22g)</th>
            <th>Intermedio (66g)</th>
          </tr>
        </thead>
        <tbody id="signals-body"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const data = __BORSA_JSON_DATA__;

document.getElementById("sub-info").textContent = `Strumento: ${data.ticker} • Dati al: ${data.updated_at} • Generato: ${data.generated_at} (IT)`;
const badge = document.getElementById("pos-badge");
if (data.posizione === 1) { badge.textContent = "POSIZIONE ATTUALE: LONG (+1)"; badge.className = "badge long"; }
else if (data.posizione === -1) { badge.textContent = "POSIZIONE ATTUALE: SHORT (-1)"; badge.className = "badge short"; }
else { badge.textContent = "POSIZIONE ATTUALE: FLAT (FUORI MERCATO)"; badge.className = "badge flat"; }

document.getElementById("kpi-close").textContent = `${data.close.toLocaleString("it-IT")} pt`;
document.getElementById("kpi-atr").textContent = `ATR(14): ${data.atr.toLocaleString("it-IT")} pt`;

const rendEl = document.getElementById("kpi-rend");
rendEl.textContent = `${data.metriche.rend_strat >= 0 ? "+" : ""}${data.metriche.rend_strat}%`;
rendEl.style.color = data.metriche.rend_strat >= 0 ? "var(--green)" : "var(--red)";
document.getElementById("kpi-bh").textContent = `Buy & Hold: ${data.metriche.rend_bh >= 0 ? "+" : ""}${data.metriche.rend_bh}%`;

document.getElementById("kpi-trades").textContent = `${data.metriche.n_long} Long / ${data.metriche.n_short} Short`;
document.getElementById("kpi-dd").textContent = `Max Drawdown: ${data.metriche.max_dd}%`;

document.getElementById("kpi-levels").textContent = data.stato_struttura;
document.getElementById("kpi-stop").textContent = `Stop attivo: ${data.stop_attivo ? data.stop_attivo + " pt" : "Nessuno"} • Inverso 5g vel: ${data.vel_inv_sett}`;

const cyclesContainer = document.getElementById("cycles-container");
Object.values(data.cicli).forEach(c => {
  const dir = c.vel >= 0 ? "▲ Rialzo" : "▼ Ribasso";
  const dirClass = c.vel >= 0 ? "pos" : "neg";
  const oscClass = c.osc >= 0 ? "pos" : "neg";
  const invClass = c.vel_inv >= 0 ? "pos" : "neg";
  const polTxt = c.pol >= 0 ? "Pol: +" : "Pol: -";
  cyclesContainer.innerHTML += `
    <div class="cycle-card">
      <div class="cycle-title"><span>${c.label}</span><span class="${dirClass}">${dir} (${polTxt})</span></div>
      <div class="cycle-metrics">
        <span>Indice: <strong class="${oscClass}">${c.osc >= 0 ? "+" : ""}${c.osc}%</strong></span>
        <span>Vel: <strong class="${dirClass}">${c.vel >= 0 ? "+" : ""}${c.vel}</strong></span>
      </div>
      <div class="cycle-metrics">
        <span>Inverso: <strong class="${invClass}">${c.osc_inv >= 0 ? "+" : ""}${c.osc_inv}%</strong></span>
        <span>Vel Inv: <strong class="${invClass}">${c.vel_inv >= 0 ? "+" : ""}${c.vel_inv}</strong></span>
      </div>
    </div>`;
});

document.getElementById("table-long").innerHTML = `
  <tr><td>Ingresso Indicativo</td><td>${data.piano_long.ingresso} pt</td></tr>
  <tr><td>Stop Loss Iniziale (-2.0 ATR)</td><td style="color:var(--red)">${data.piano_long.stop} pt</td></tr>
  <tr><td>Target 1 Breve/Sett. (+2.0 ATR)</td><td style="color:var(--green)">${data.piano_long.t1} pt</td></tr>
  <tr><td>Target 2 Mensile (+4.0 ATR)</td><td style="color:var(--green)">${data.piano_long.t2} pt</td></tr>
`;
document.getElementById("table-short").innerHTML = `
  <tr><td>Ingresso Indicativo</td><td>${data.piano_short.ingresso} pt</td></tr>
  <tr><td>Stop Loss Iniziale (+2.0 ATR)</td><td style="color:var(--red)">${data.piano_short.stop} pt</td></tr>
  <tr><td>Target 1 Breve/Sett. (-2.0 ATR)</td><td style="color:var(--green)">${data.piano_short.t1} pt</td></tr>
  <tr><td>Target 2 Mensile (-4.0 ATR)</td><td style="color:var(--green)">${data.piano_short.t2} pt</td></tr>
`;

const labels = data.serie.map(r => r.date);
const highs = data.serie.map(r => r.high);

const candleContainer = document.getElementById("candleChart");
const hasValidVolumes = data.serie.some(r => (r.volume || 0) > 0);
if (!hasValidVolumes) {
  document.getElementById("vol-note").style.display = "block";
}

const lwChart = LightweightCharts.createChart(candleContainer, {
  width: candleContainer.clientWidth,
  height: 390,
  layout: {
    background: { type: "solid", color: "#1e293b" },
    textColor: "#cbd5e1",
  },
  grid: {
    vertLines: { color: "rgba(51, 65, 85, 0.45)" },
    horzLines: { color: "rgba(51, 65, 85, 0.45)" },
  },
  rightPriceScale: {
    borderColor: "#334155",
    scaleMargins: {
      top: 0.08,
      bottom: hasValidVolumes ? 0.26 : 0.08,
    },
  },
  timeScale: {
    borderColor: "#334155",
    timeVisible: false,
  },
  crosshair: {
    mode: LightweightCharts.CrosshairMode.Normal,
  },
});

const candleSeries = lwChart.addCandlestickSeries({
  upColor: "#22c55e",
  downColor: "#ef4444",
  borderVisible: false,
  wickUpColor: "#22c55e",
  wickDownColor: "#ef4444",
});

candleSeries.setData(
  data.serie.map(r => ({
    time: r.date,
    open: r.open,
    high: r.high,
    low: r.low,
    close: r.close,
  }))
);

const markers = [];
data.serie.forEach(r => {
  if (r.segnale === "BUY_LONG") {
    markers.push({ time: r.date, position: "belowBar", color: "#22c55e", shape: "arrowUp", text: "LONG" });
  } else if (r.segnale === "SELL_SHORT") {
    markers.push({ time: r.date, position: "aboveBar", color: "#ef4444", shape: "arrowDown", text: "SHORT" });
  } else if (["EXIT_LONG", "STOP_LONG", "COVER_SHORT", "STOP_SHORT"].includes(r.segnale)) {
    markers.push({ time: r.date, position: "aboveBar", color: "#f59e0b", shape: "circle", text: r.segnale });
  }
});
candleSeries.setMarkers(markers);

if (hasValidVolumes) {
  const volumeSeries = lwChart.addHistogramSeries({
    priceFormat: { type: "volume" },
    priceScaleId: "",
  });
  volumeSeries.priceScale().applyOptions({
    scaleMargins: { top: 0.78, bottom: 0 },
  });
  volumeSeries.setData(
    data.serie.map(r => ({
      time: r.date,
      value: r.volume || 0,
      color: r.close >= r.open ? "rgba(34, 197, 94, 0.42)" : "rgba(239, 68, 68, 0.42)",
    }))
  );
}

lwChart.timeScale().fitContent();
window.addEventListener("resize", () => {
  lwChart.applyOptions({ width: candleContainer.clientWidth });
});

const invUpPts = data.serie.map(r => r.segnale_inv === "INV_RIALZO" ? r.high : null);
const invDownPts = data.serie.map(r => r.segnale_inv === "INV_RIBASSO" ? r.high : null);

new Chart(document.getElementById("inverseChart"), {
  type: "line",
  data: {
    labels,
    datasets: [
      { label: "INVERSO (Massimi Rovesciati)", data: highs, borderColor: "#a78bfa", borderWidth: 1.8, pointRadius: 0, tension: 0.1 },
      { label: "PARTENZA CICLO INVERSO (Top Indice)", data: invUpPts, borderColor: "#ef4444", backgroundColor: "#ef4444", pointStyle: "triangle", pointRadius: 9, showLine: false },
      { label: "CHIUSURA CICLO INVERSO (Bottom Indice)", data: invDownPts, borderColor: "#22c55e", backgroundColor: "#22c55e", pointStyle: "triangle", rotation: 180, pointRadius: 9, showLine: false }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { labels: { color: "#cbd5e1", usePointStyle: true } },
      tooltip: {
        callbacks: {
          afterBody(items) {
            const idx = items[0]?.dataIndex;
            if (idx === undefined) return "";
            const row = data.serie[idx];
            if (row.segnale_inv === "INV_RIALZO") return `>> Partenza ciclo inverso (Max relativo a ${row.high} pt)`;
            if (row.segnale_inv === "INV_RIBASSO") return `>> Chiusura ciclo inverso / Ripresa indice (${row.high} pt)`;
            return "";
          }
        }
      }
    },
    scales: {
      x: { ticks: { color: "#94a3b8", maxTicksLimit: 12 }, grid: { color: "rgba(51,65,85,0.4)" } },
      y: {
        reverse: true,
        ticks: { color: "#94a3b8" },
        grid: { color: "rgba(51,65,85,0.4)" }
      }
    }
  }
});

const cycleDefs = [
  { key: "osc_3g", label: "Indice 3g", color: "#f59e0b", hidden: false },
  { key: "osc_sett", label: "Indice 5g", color: "#06b6d4", hidden: false },
  { key: "osc_breve", label: "Indice 10g", color: "#38bdf8", hidden: false },
  { key: "osc_mensile", label: "Indice 22g", color: "#3b82f6", hidden: false },
  { key: "osc_intermedio", label: "Indice 66g", color: "#a78bfa", hidden: false },
  { key: "osc_inv_sett", label: "Inverso 5g", color: "#f43f5e", hidden: false },
  { key: "osc_inv_mensile", label: "Inverso 22g", color: "#ec4899", hidden: true }
];

const cycleChart = new Chart(document.getElementById("cycleChart"), {
  type: "line",
  data: {
    labels,
    datasets: cycleDefs.map(c => ({
      label: c.label,
      data: data.serie.map(r => r[c.key]),
      borderColor: c.color,
      borderWidth: c.key.startsWith("osc_inv") ? 1.8 : 1.5,
      borderDash: c.key.startsWith("osc_inv") ? [5, 4] : [],
      pointRadius: 0,
      hidden: c.hidden,
      tension: 0.2
    }))
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { color: "#94a3b8", maxTicksLimit: 12 }, grid: { color: "rgba(51,65,85,0.4)" } },
      y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } }
    }
  }
});

const togglesDiv = document.getElementById("cycle-toggles");
cycleDefs.forEach((c, idx) => {
  const btn = document.createElement("button");
  btn.className = "toggle-btn" + (c.hidden ? "" : " active");
  btn.textContent = c.label;
  btn.style.borderLeft = `4px solid ${c.color}`;
  btn.onclick = () => {
    const meta = cycleChart.getDatasetMeta(idx);
    meta.hidden = meta.hidden === null ? !cycleChart.data.datasets[idx].hidden : !meta.hidden;
    btn.classList.toggle("active", !meta.hidden);
    cycleChart.update();
  };
  togglesDiv.appendChild(btn);
});


const commRate = (data.commissione_pct || 0.001);
document.getElementById("sim-comm-hint").textContent =
  `Commissioni considerate: ${(commRate * 100).toFixed(2)}% ingresso + ${(commRate * 100).toFixed(2)}% uscita`;

const sideEl = document.getElementById("sim-side");
const entryEl = document.getElementById("sim-entry");
const exitEl = document.getElementById("sim-exit");
const stopEl = document.getElementById("sim-stop");
const capEl = document.getElementById("sim-capital");

function impostaValoriDefault() {
  entryEl.value = data.close.toFixed(2);
  exitEl.value = data.close.toFixed(2);
  const stopSuggerito = sideEl.value === "LONG"
    ? (data.close - 2.0 * data.atr)
    : (data.close + 2.0 * data.atr);
  stopEl.value = stopSuggerito.toFixed(2);
}

impostaValoriDefault();

sideEl.addEventListener("change", () => {
  const entryVal = parseFloat(entryEl.value) || data.close;
  const stopSuggerito = sideEl.value === "LONG"
    ? (entryVal - 2.0 * data.atr)
    : (entryVal + 2.0 * data.atr);
  stopEl.value = stopSuggerito.toFixed(2);
  aggiornaAnteprimaSim();
});

document.getElementById("btn-sync-close").addEventListener("click", () => {
  exitEl.value = data.close.toFixed(2);
  aggiornaAnteprimaSim();
});

function calcolaSingolaSim(side, entry, exit, stop, capital) {
  if (!entry || entry <= 0 || !exit || exit <= 0) return null;
  const mult = side === "LONG" ? 1 : -1;
  const punti = (exit - entry) * mult;
  const lordoPct = ((exit / entry) - 1) * mult * 100;
  const costiPct = commRate * 2 * 100;
  const nettoPct = lordoPct - costiPct;
  const pnlEuro = (capital || 0) * (nettoPct / 100);
  const riskPts = (stop && stop > 0) ? Math.abs(entry - stop) * mult : null;
  return { punti, lordoPct, nettoPct, pnlEuro, riskPts };
}

function aggiornaAnteprimaSim() {
  const side = sideEl.value;
  const entry = parseFloat(entryEl.value);
  const exit = parseFloat(exitEl.value);
  const stop = parseFloat(stopEl.value);
  const capital = parseFloat(capEl.value) || 0;
  const res = calcolaSingolaSim(side, entry, exit, stop, capital);

  const perfEl = document.getElementById("sim-curr-perf");
  const ptsEl = document.getElementById("sim-curr-pts");
  if (!res) {
    perfEl.textContent = "—";
    ptsEl.textContent = "—";
    return;
  }
  const sign = res.nettoPct >= 0 ? "+" : "";
  perfEl.textContent = `${sign}${res.nettoPct.toFixed(2)}% (${sign}${res.pnlEuro.toFixed(2)} €)`;
  perfEl.className = "sim-stat-val " + (res.nettoPct >= 0 ? "pos" : "neg");

  const ptsSign = res.punti >= 0 ? "+" : "";
  const stopTxt = res.riskPts !== null ? ` • Stop: ${res.riskPts.toFixed(1)} pt` : "";
  ptsEl.textContent = `${ptsSign}${res.punti.toFixed(2)} pt${stopTxt}`;
}

[entryEl, exitEl, stopEl, capEl].forEach(el => el.addEventListener("input", aggiornaAnteprimaSim));
aggiornaAnteprimaSim();

const STORAGE_KEY = "ftsemib_sim_trades_v1";
let simTrades = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");

function salvaERenderizzaSim() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(simTrades));
  const tbody = document.getElementById("sim-body");
  tbody.innerHTML = "";

  let totEuro = 0;
  let totCap = 0;
  let longEuro = 0;
  let shortEuro = 0;

  simTrades.forEach((t, idx) => {
    const res = calcolaSingolaSim(t.side, t.entry, t.exit, t.stop, t.capital);
    if (!res) return;
    totEuro += res.pnlEuro;
    totCap += t.capital;
    if (t.side === "LONG") longEuro += res.pnlEuro;
    else shortEuro += res.pnlEuro;

    const dirBadge = t.side === "LONG"
      ? `<span class="sig-pill sig-BUY_LONG">LONG</span>`
      : `<span class="sig-pill sig-SELL_SHORT">SHORT</span>`;
    const cls = res.nettoPct >= 0 ? "pos" : "neg";
    const sgn = res.nettoPct >= 0 ? "+" : "";
    const ptsSgn = res.punti >= 0 ? "+" : "";

    tbody.innerHTML += `
      <tr>
        <td>${dirBadge}</td>
        <td>${t.entry.toFixed(2)} pt</td>
        <td>${t.exit.toFixed(2)} pt</td>
        <td>${t.stop ? t.stop.toFixed(2) + " pt" : "—"}</td>
        <td class="${cls}">${ptsSgn}${res.punti.toFixed(2)} pt</td>
        <td class="${cls}">${sgn}${res.nettoPct.toFixed(2)}%</td>
        <td class="${cls}">${sgn}${res.pnlEuro.toFixed(2)} €</td>
        <td><button type="button" class="del-btn" onclick="rimuoviSim(${idx})">✕</button></td>
      </tr>`;
  });

  if (simTrades.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" style="color:var(--muted);text-align:center;">Nessuna operazione simulata salvata. Inserisci i valori sopra e clicca su "+ Aggiungi alla simulazione".</td></tr>`;
  }

  const totPerfEl = document.getElementById("sim-tot-perf");
  const totPct = totCap > 0 ? (totEuro / totCap) * 100 : 0;
  const totSgn = totEuro >= 0 ? "+" : "";
  totPerfEl.textContent = `${totSgn}${totEuro.toFixed(2)} € (${totSgn}${totPct.toFixed(2)}%)`;
  totPerfEl.className = "sim-stat-val " + (totEuro >= 0 ? "pos" : "neg");

  document.getElementById("sim-tot-split").textContent =
    `L: ${longEuro >= 0 ? "+" : ""}${longEuro.toFixed(0)}€ / S: ${shortEuro >= 0 ? "+" : ""}${shortEuro.toFixed(0)}€`;
}

window.rimuoviSim = function(idx) {
  simTrades.splice(idx, 1);
  salvaERenderizzaSim();
};

document.getElementById("btn-add-sim").addEventListener("click", () => {
  const entry = parseFloat(entryEl.value);
  const exit = parseFloat(exitEl.value);
  const stop = parseFloat(stopEl.value);
  const capital = parseFloat(capEl.value) || 10000;
  if (!entry || entry <= 0 || !exit || exit <= 0) return;

  simTrades.unshift({
    side: sideEl.value,
    entry,
    exit,
    stop: stop && stop > 0 ? stop : null,
    capital
  });
  salvaERenderizzaSim();
});

document.getElementById("btn-clear-sim").addEventListener("click", () => {
  simTrades = [];
  salvaERenderizzaSim();
});

salvaERenderizzaSim();

const sigRows = data.serie.filter(r => r.segnale).reverse().slice(0, 15);
const tbody = document.getElementById("signals-body");
sigRows.forEach(r => {
  tbody.innerHTML += `
    <tr>
      <td>${r.date}</td>
      <td><span class="sig-pill sig-${r.segnale}">${r.segnale}</span></td>
      <td><strong>${r.close} pt</strong></td>
      <td>${r.osc_3g >= 0 ? "+" : ""}${r.osc_3g}%</td>
      <td>${r.osc_sett >= 0 ? "+" : ""}${r.osc_sett}%</td>
      <td>${r.osc_inv_sett >= 0 ? "+" : ""}${r.osc_inv_sett}%</td>
      <td>${r.osc_mensile >= 0 ? "+" : ""}${r.osc_mensile}%</td>
      <td>${r.osc_intermedio >= 0 ? "+" : ""}${r.osc_intermedio}%</td>
    </tr>`;
});
</script>
</body>
</html>
"""


def esporta_tutto(df: pd.DataFrame):
    export_df = df.copy()
    export_df.index = export_df.index.strftime("%Y-%m-%d")
    export_df.index.name = "Data"

    export_df.to_csv(FILE_CSV_STORICO, sep=";", decimal=",")

    with pd.ExcelWriter(FILE_XLSX_STORICO, engine="openpyxl") as writer:
        export_df.to_excel(writer, sheet_name="Storico_Cicli")
        export_df[export_df["Segnale"] != ""].to_excel(writer, sheet_name="Segnali_Operativi")

    ultimo = df.iloc[-1]
    prezzo_rif = float(ultimo["Close"])
    atr = float(ultimo["ATR"])

    stato_parti = []
    if int(ultimo["vincolo_mensile_neg"]) == 1:
        stato_parti.append("Vincolo 22g (-)")
    if int(ultimo["swing_incondizionato"]) == 1:
        stato_parti.append("Swing Incond.")
    elif int(ultimo["swing_condizionato"]) == 1:
        stato_parti.append("Swing Cond.")
    if not stato_parti:
        stato_parti.append("Sequenza Regolare")

    piano_rows = [
        {"Sezione": "STATO", "Voce": "Data Ultima Chiusura", "Valore": df.index[-1].strftime("%Y-%m-%d")},
        {"Sezione": "STATO", "Voce": "Prezzo Chiusura (pt)", "Valore": round(prezzo_rif, 2)},
        {"Sezione": "STATO", "Voce": "ATR 14 Giorni (pt)", "Valore": round(atr, 2)},
        {"Sezione": "STATO", "Voce": "Struttura / Vincoli / Swing", "Valore": " | ".join(stato_parti)},
        {"Sezione": "PIANO LONG", "Voce": "Ingresso Indicativo (pt)", "Valore": round(prezzo_rif, 2)},
        {"Sezione": "PIANO LONG", "Voce": "Stop Loss Iniziale (-2.0 ATR)", "Valore": round(prezzo_rif - ATR_STOP_MULT * atr, 2)},
        {"Sezione": "PIANO LONG", "Voce": "Target 1 Breve/Sett. (+2.0 ATR)", "Valore": round(prezzo_rif + ATR_TARGET1_MULT * atr, 2)},
        {"Sezione": "PIANO LONG", "Voce": "Target 2 Mensile (+4.0 ATR)", "Valore": round(prezzo_rif + ATR_TARGET2_MULT * atr, 2)},
        {"Sezione": "PIANO SHORT", "Voce": "Ingresso Indicativo (pt)", "Valore": round(prezzo_rif, 2)},
        {"Sezione": "PIANO SHORT", "Voce": "Stop Loss Iniziale (+2.0 ATR)", "Valore": round(prezzo_rif + ATR_STOP_MULT * atr, 2)},
        {"Sezione": "PIANO SHORT", "Voce": "Target 1 Breve/Sett. (-2.0 ATR)", "Valore": round(prezzo_rif - ATR_TARGET1_MULT * atr, 2)},
        {"Sezione": "PIANO SHORT", "Voce": "Target 2 Mensile (-4.0 ATR)", "Valore": round(prezzo_rif - ATR_TARGET2_MULT * atr, 2)},
    ]
    with pd.ExcelWriter(FILE_XLSX_PIANO, engine="openpyxl") as writer:
        pd.DataFrame(piano_rows).to_excel(writer, sheet_name="Piano_Operativo", index=False)

    n_long = int((df["Segnale"] == "BUY_LONG").sum())
    n_short = int((df["Segnale"] == "SELL_SHORT").sum())
    rend_tot = round((float(df["Equity_Strategia"].iloc[-1]) - 1) * 100, 2)
    rend_bh = round((float(df["Equity_BuyHold"].iloc[-1]) - 1) * 100, 2)
    max_dd = round(((df["Equity_Strategia"] / df["Equity_Strategia"].cummax()) - 1).min() * 100, 2)

    recent = df.tail(250)
    serie_storica = []
    for idx, row in recent.iterrows():
        vol_val = 0 if ("Volume" not in row or pd.isna(row["Volume"])) else int(row["Volume"])
        serie_storica.append({
            "date": idx.strftime("%Y-%m-%d"),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": vol_val,
            "osc_3g": round(float(row["osc_3g"]), 2),
            "vel_3g": round(float(row["vel_3g"]), 2),
            "osc_sett": round(float(row["osc_settimanale"]), 2),
            "vel_sett": round(float(row["vel_settimanale"]), 2),
            "osc_breve": round(float(row["osc_breve"]), 2),
            "vel_breve": round(float(row["vel_breve"]), 2),
            "osc_mensile": round(float(row["osc_mensile"]), 2),
            "vel_mensile": round(float(row["vel_mensile"]), 2),
            "osc_intermedio": round(float(row["osc_intermedio"]), 2),
            "vel_intermedio": round(float(row["vel_intermedio"]), 2),
            "osc_inv_sett": round(float(row["osc_inv_settimanale"]), 2),
            "osc_inv_mensile": round(float(row["osc_inv_mensile"]), 2),
            "pos": int(row["Posizione"]),
            "segnale": row["Segnale"],
            "segnale_inv": row["Segnale_Inverso"],
            "stop": None if np.isnan(row["Stop_Loss_Attivo"]) else round(float(row["Stop_Loss_Attivo"]), 2),
        })

    payload = {
        "ticker": TICKER,
        "updated_at": df.index[-1].strftime("%Y-%m-%d"),
        "generated_at": datetime.now(ZoneInfo("Europe/Rome")).strftime("%Y-%m-%d %H:%M"),
        "close": round(prezzo_rif, 2),
        "atr": round(atr, 2),
        "posizione": int(ultimo["Posizione"]),
        "stop_attivo": None if np.isnan(ultimo["Stop_Loss_Attivo"]) else round(float(ultimo["Stop_Loss_Attivo"]), 2),
        "stato_struttura": " | ".join(stato_parti),
        "vel_inv_sett": round(float(ultimo["vel_inv_settimanale"]), 2),
        "cicli": {
            "3g": {
                "label": "3 Giorni (3g)",
                "osc": round(float(ultimo["osc_3g"]), 2),
                "vel": round(float(ultimo["vel_3g"]), 2),
                "osc_inv": round(float(ultimo["osc_inv_3g"]), 2),
                "vel_inv": round(float(ultimo["vel_inv_3g"]), 2),
                "pol": int(ultimo["pol_3g"]),
            },
            "settimanale": {
                "label": "Settimanale (5g)",
                "osc": round(float(ultimo["osc_settimanale"]), 2),
                "vel": round(float(ultimo["vel_settimanale"]), 2),
                "osc_inv": round(float(ultimo["osc_inv_settimanale"]), 2),
                "vel_inv": round(float(ultimo["vel_inv_settimanale"]), 2),
                "pol": int(ultimo["pol_settimanale"]),
            },
            "breve": {
                "label": "Breve (10g)",
                "osc": round(float(ultimo["osc_breve"]), 2),
                "vel": round(float(ultimo["vel_breve"]), 2),
                "osc_inv": round(float(ultimo["osc_inv_breve"]), 2),
                "vel_inv": round(float(ultimo["vel_inv_breve"]), 2),
                "pol": int(ultimo["pol_breve"]),
            },
            "mensile": {
                "label": "Mensile (22g)",
                "osc": round(float(ultimo["osc_mensile"]), 2),
                "vel": round(float(ultimo["vel_mensile"]), 2),
                "osc_inv": round(float(ultimo["osc_inv_mensile"]), 2),
                "vel_inv": round(float(ultimo["vel_inv_mensile"]), 2),
                "pol": int(ultimo["pol_mensile"]),
            },
            "intermedio": {
                "label": "Intermedio (66g)",
                "osc": round(float(ultimo["osc_intermedio"]), 2),
                "vel": round(float(ultimo["vel_intermedio"]), 2),
                "osc_inv": round(float(ultimo["osc_inv_intermedio"]), 2),
                "vel_inv": round(float(ultimo["vel_inv_intermedio"]), 2),
                "pol": int(ultimo["pol_intermedio"]),
            },
        },
        "piano_long": {
            "ingresso": round(prezzo_rif, 2),
            "stop": round(prezzo_rif - ATR_STOP_MULT * atr, 2),
            "t1": round(prezzo_rif + ATR_TARGET1_MULT * atr, 2),
            "t2": round(prezzo_rif + ATR_TARGET2_MULT * atr, 2),
        },
        "piano_short": {
            "ingresso": round(prezzo_rif, 2),
            "stop": round(prezzo_rif + ATR_STOP_MULT * atr, 2),
            "t1": round(prezzo_rif - ATR_TARGET1_MULT * atr, 2),
            "t2": round(prezzo_rif - ATR_TARGET2_MULT * atr, 2),
        },
        "commissione_pct": COMMISSIONE_PCT,
        "metriche": {
            "n_long": n_long,
            "n_short": n_short,
            "rend_strat": rend_tot,
            "rend_bh": rend_bh,
            "max_dd": max_dd,
        },
        "serie": serie_storica,
    }

    html_finale = HTML_TEMPLATE.replace("__BORSA_JSON_DATA__", json.dumps(payload, ensure_ascii=False))
    with open(FILE_HTML_DASHBOARD, "w", encoding="utf-8") as f:
        f.write(html_finale)

    print("=" * 70)
    print(f"AGGIORNAMENTO COMPLETATO ({df.index[-1].strftime('%Y-%m-%d')})")
    print(f"Prezzo FTSE MIB : {prezzo_rif:.2f} pt | ATR(14): {atr:.2f} pt")
    print(f"Struttura       : {' | '.join(stato_parti)} | Inverso 5g vel: {float(ultimo['vel_inv_settimanale']):+.2f}")
    print(f"Ingressi LONG/SHORT: {n_long} / {n_short}")
    print(f"File creati in  : {BASE_DIR}")
    print("=" * 70)

    if not os.environ.get("GITHUB_ACTIONS"):
        webbrowser.open("file://" + FILE_HTML_DASHBOARD)


if __name__ == "__main__":
    dati_grezzi = scarica_dati(TICKER, START_DATE)
    dati_cicli = calcola_cicli(dati_grezzi)
    risultati = esegui_strategia(dati_cicli)
    esporta_tutto(risultati)
