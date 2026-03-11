# ============================================================
# NGCF TRADING BOT v5 — FIXED
# ============================================================
# Fixes from v4:
#   - LOT_SIZE errors fixed (respects Binance quantity rules)
#   - Markov no longer resets coins that have no open trade
#   - Position tracker monitors APT and sells at right time
#   - Only 1 trade open at a time, properly managed
#
# ONLY TWO THINGS TO DO:
#   1. Paste your Binance API Key   on line: API_KEY = ""
#   2. Paste your Binance Secret    on line: API_SECRET = ""
#   3. Run the cell
# ============================================================

import os, csv, time, math, requests, numpy as np, pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# YOUR KEYS
# ============================================================

API_KEY    = ""   # ← PASTE KEY HERE
API_SECRET = ""   # ← PASTE SECRET HERE

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    "TRADING_MODE":             "live",
    "BINANCE_API_KEY":          API_KEY,
    "BINANCE_API_SECRET":       API_SECRET,

    "TIER1_COINS": [
        "BTCUSDT",  "ETHUSDT",  "BNBUSDT",  "SOLUSDT",  "XRPUSDT",
        "ADAUSDT",  "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
        "LTCUSDT",  "UNIUSDT",  "ATOMUSDT", "NEARUSDT", "APTUSDT",
        "ARBUSDT",  "OPUSDT",   "SUIUSDT",  "TIAUSDT",  "INJUSDT",
    ],

    "TIER2_COINS": [
        "FETUSDT",   "RENDERUSDT","THETAUSDT", "EGLDUSDT", "FLOWUSDT",
        "XTZUSDT",   "AAVEUSDT",  "MKRUSDT",   "SNXUSDT",  "COMPUSDT",
        "CRVUSDT",   "1INCHUSDT", "ZILUSDT",   "IOTAUSDT", "ONTUSDT",
        "ZECUSDT",   "DASHUSDT",  "WAVESUSDT", "KSMUSDT",  "CELOUSDT",
        "STORJUSDT", "BANDUSDT",  "SKLUSDT",   "ANKRUSDT", "CTSIUSDT",
        "KLAYUSDT",  "HBARUSDT",  "ICPUSDT",   "FILUSDT",  "STXUSDT",
    ],

    "CANCER_STRIKE_THRESHOLD":  0.65,
    "CANCER_HEALTHY_THRESHOLD": 0.30,
    "CSYS_DANGER":              0.60,
    "MARKOV_STRIKE_CONFIRMS":   2,
    "MAX_PORTFOLIO_RISK":       0.60,
    "HARD_STOP_LOSS":           0.05,
    "TAKE_PROFIT":              0.04,   # close trade at 4% profit
    "MAX_OPEN_TRADES":          1,
    "TIER1_INTERVAL_SECONDS":   300,
    "TIER2_INTERVAL_SECONDS":   900,
    "LOG_FILE":                 "ngcf_scan_log.csv",
    "TRADE_LOG":                "ngcf_trades.csv",
}

BINANCE_BASES = ["https://api.binance.com", "https://api.binance.us"]

# ============================================================
# DATA LAYER
# ============================================================

def fetch_klines(symbol, interval="1h", limit=200):
    for base in BINANCE_BASES:
        try:
            r    = requests.get(f"{base}/api/v3/klines",
                                params={"symbol": symbol, "interval": interval, "limit": limit},
                                timeout=10)
            data = r.json()
            if isinstance(data, list) and len(data) > 10:
                df = pd.DataFrame(data, columns=[
                    "time","open","high","low","close","volume",
                    "close_time","quote_vol","trades",
                    "taker_buy_base","taker_buy_quote","ignore"
                ])
                df["time"] = pd.to_datetime(df["time"], unit="ms")
                for col in ["open","high","low","close","volume",
                            "quote_vol","taker_buy_base","taker_buy_quote"]:
                    df[col] = df[col].astype(float)
                df["trades"] = df["trades"].astype(float)
                df.set_index("time", inplace=True)
                return df
        except:
            continue
    return None

def fetch_order_book(symbol, limit=20):
    for base in BINANCE_BASES:
        try:
            r = requests.get(f"{base}/api/v3/depth",
                             params={"symbol": symbol, "limit": limit}, timeout=8)
            return r.json()
        except:
            continue
    return None

def fetch_ticker_24h(symbol):
    for base in BINANCE_BASES:
        try:
            r = requests.get(f"{base}/api/v3/ticker/24hr",
                             params={"symbol": symbol}, timeout=8)
            d = r.json()
            if "symbol" in d:
                return d
        except:
            continue
    return None

def fetch_symbol_info(symbol):
    """Get Binance exchange info for a symbol — needed for LOT_SIZE fix."""
    for base in BINANCE_BASES:
        try:
            r = requests.get(f"{base}/api/v3/exchangeInfo",
                             params={"symbol": symbol}, timeout=10)
            data = r.json()
            for s in data.get("symbols", []):
                if s["symbol"] == symbol:
                    return s
        except:
            continue
    return None

def get_lot_size(symbol):
    """Returns (min_qty, step_size) for a symbol."""
    info = fetch_symbol_info(symbol)
    if not info:
        return 1.0, 1.0
    for f in info.get("filters", []):
        if f["filterType"] == "LOT_SIZE":
            return float(f["minQty"]), float(f["stepSize"])
    return 1.0, 1.0

def round_quantity(quantity, step_size):
    """Round quantity down to valid step size."""
    precision = int(round(-math.log10(step_size)))
    return math.floor(quantity * 10**precision) / 10**precision

def get_current_price(symbol):
    for base in BINANCE_BASES:
        try:
            r = requests.get(f"{base}/api/v3/ticker/price",
                             params={"symbol": symbol}, timeout=5)
            return float(r.json()["price"])
        except:
            continue
    return None

# ============================================================
# CANCER INDEX
# ============================================================

def compute_cancer_index(df):
    if df is None or len(df) < 48:
        return None
    try:
        taker          = (df["taker_buy_quote"] / df["quote_vol"].replace(0, np.nan)).fillna(0.5)
        net_extraction = (1 - taker.iloc[-24:].mean()) - taker.iloc[-24:].mean()
        returns        = df["close"].pct_change().dropna()
        recent_vol     = returns.iloc[-24:].std()
        base_vol       = returns.iloc[-96:-24].std() if len(returns) > 96 else returns.std()
        vol_ratio      = recent_vol / (base_vol + 1e-10)
        price_24h      = (df["close"].iloc[-1] - df["close"].iloc[-25]) / (df["close"].iloc[-25] + 1e-10) if len(df) >= 25 else 0
        recent_rev     = (df["close"].iloc[-1] - df["close"].iloc[-6])  / (df["close"].iloc[-6]  + 1e-10) if len(df) >= 6  else 0
        exhaustion     = abs(price_24h) * (1 if np.sign(price_24h) != np.sign(recent_rev) else 0.2)
        vol_growth     = df["volume"].iloc[-24:].mean() / (df["volume"].iloc[-96:-24].mean() if len(df) > 96 else df["volume"].mean() + 1e-10)
        range_recent   = (df["high"].iloc[-24:] - df["low"].iloc[-24:]).mean()
        range_base     = (df["high"].iloc[-96:-24] - df["low"].iloc[-96:-24]).mean() if len(df) > 96 else range_recent
        range_stress   = range_recent / (range_base + 1e-10)

        def norm(x, lo, hi):
            return float(np.clip((x - lo) / (hi - lo + 1e-10), 0, 1))

        Ci = (
            norm(net_extraction, -0.4, 0.4)  * 0.30 +
            norm(vol_ratio,       0.5, 4.0)  * 0.25 +
            norm(exhaustion,      0.0, 0.12) * 0.20 +
            norm(range_stress,    0.5, 3.0)  * 0.15 +
            norm(vol_growth,      0.3, 4.0)  * 0.10
        )
        return {"Ci": float(Ci), "price": df["close"].iloc[-1]}
    except:
        return None

def compute_system_cancer(all_results):
    valid = [v["Ci"] for v in all_results.values() if v]
    return sum(valid) / len(valid) if valid else 0.0

# ============================================================
# TOPOLOGICAL TRACKER
# ============================================================

def compute_topology(all_dfs):
    returns = {s: df["close"].pct_change().dropna().iloc[-48:].values
               for s, df in all_dfs.items()
               if df is not None and len(df) >= 48}
    if len(returns) < 2:
        return {}
    symbols = list(returns.keys())
    matrix  = np.corrcoef([returns[s] for s in symbols])
    partners = {}
    for i, sym in enumerate(symbols):
        j = np.argmin(matrix[i])
        if matrix[i][j] < -0.3:
            partners[sym] = {"partner": symbols[j], "corr": round(matrix[i][j], 3)}
    return partners

# ============================================================
# MARKOV STATE MACHINE
# ============================================================

class MarkovStateMachine:
    def __init__(self):
        self.states    = {}
        self.confirms  = {}
        self.direction = {}

    def get_state(self, symbol):
        return self.states.get(symbol, "MONITOR")

    def force_state(self, symbol, state):
        """Manually set state — used to inject known positions."""
        self.states[symbol] = state

    def transition(self, symbol, ci, csys, danger_triggered):
        current  = self.get_state(symbol)
        required = CONFIG["MARKOV_STRIKE_CONFIRMS"]

        # Danger edge only cancels THIS symbol — not everything
        if danger_triggered:
            self.states[symbol]   = "CANCEL"
            self.confirms[symbol] = 0
            return "CANCEL", "Danger edge triggered"

        if csys > CONFIG["CSYS_DANGER"]:
            if current in ("STRIKE", "CONFIRMING"):
                self.states[symbol]   = "CANCEL"
                self.confirms[symbol] = 0
                return "CANCEL", f"System cancer {csys:.3f}"
            self.states[symbol] = "MONITOR"
            return "MONITOR", "System cancer elevated"

        new_dir = ("short" if ci > CONFIG["CANCER_STRIKE_THRESHOLD"]
                   else "long" if ci < CONFIG["CANCER_HEALTHY_THRESHOLD"]
                   else None)

        if current == "MONITOR":
            if new_dir:
                self.states[symbol]    = "CONFIRMING"
                self.confirms[symbol]  = 1
                self.direction[symbol] = new_dir
                return "CONFIRMING", f"Ci={ci:.3f} signal 1/{required}"
            return "MONITOR", f"Ci={ci:.3f} watching"

        elif current == "CONFIRMING":
            if new_dir and new_dir == self.direction.get(symbol):
                self.confirms[symbol] = self.confirms.get(symbol, 1) + 1
                if self.confirms[symbol] >= required:
                    self.states[symbol]   = "STRIKE"
                    self.confirms[symbol] = 0
                    return "STRIKE", f"Ci={ci:.3f} {new_dir} CONFIRMED"
                return "CONFIRMING", f"Ci={ci:.3f} confirm {self.confirms[symbol]}/{required}"
            self.states[symbol]   = "MONITOR"
            self.confirms[symbol] = 0
            return "MONITOR", f"Ci={ci:.3f} signal lost"

        elif current == "STRIKE":
            if 0.30 <= ci <= 0.65:
                self.states[symbol]   = "CANCEL"
                self.confirms[symbol] = 0
                return "CANCEL", f"Ci={ci:.3f} normalized — closing"
            return "STRIKE", f"Ci={ci:.3f} holding"

        elif current == "CANCEL":
            self.states[symbol]   = "MONITOR"
            self.confirms[symbol] = 0
            return "MONITOR", "Reset"

        return current, ""

# ============================================================
# DANGER EDGE
# ============================================================

class DangerEdge:
    def __init__(self):
        self.open_trades = {}

    def register(self, symbol, price, direction, quantity):
        self.open_trades[symbol] = {
            "entry":     price,
            "direction": direction,
            "quantity":  quantity,
            "time":      datetime.now(),
        }
        print(f"  📌 Position registered: {symbol} {direction} @ ${price:.4f}  qty={quantity}")

    def close(self, symbol):
        return self.open_trades.pop(symbol, None)

    def has_position(self, symbol):
        return symbol in self.open_trades

    def count(self):
        return len(self.open_trades)

    def check(self, symbol, price, csys):
        # Block new trades if max open reached
        if self.count() >= CONFIG["MAX_OPEN_TRADES"] and symbol not in self.open_trades:
            return True, "Max trades open"
        if csys > CONFIG["CSYS_DANGER"]:
            return True, f"System cancer {csys:.3f}"
        # Check stop loss and take profit on existing position
        if symbol in self.open_trades:
            t    = self.open_trades[symbol]
            pnl  = (price - t["entry"]) / t["entry"] if t["direction"] == "long" \
                   else (t["entry"] - price) / t["entry"]
            if pnl <= -CONFIG["HARD_STOP_LOSS"]:
                return True, f"Stop loss hit: {pnl:.2%}"
            if pnl >= CONFIG["TAKE_PROFIT"]:
                return True, f"Take profit hit: +{pnl:.2%}"
        return False, "Clear"

    def get_pnl(self, symbol, current_price):
        if symbol not in self.open_trades:
            return 0.0
        t = self.open_trades[symbol]
        return (current_price - t["entry"]) / t["entry"] if t["direction"] == "long" \
               else (t["entry"] - current_price) / t["entry"]

# ============================================================
# HUMAN FIELD MODEL
# ============================================================

def compute_human_field(df):
    if df is None or len(df) < 24:
        return 0.5, "N/A"
    close   = df["close"]
    delta   = close.diff()
    rsi     = 100 - (100 / (1 + delta.clip(lower=0).rolling(14).mean() /
                              (-delta.clip(upper=0).rolling(14).mean() + 1e-10)))
    vol_acc = df["volume"].iloc[-6:].mean() / (df["volume"].iloc[-12:-6].mean() + 1e-10)
    r       = rsi.iloc[-1]
    if   r > 70 and vol_acc > 1.5: return 0.85, "EUPHORIA"
    elif r < 30 and vol_acc > 1.3: return 0.80, "PANIC"
    elif vol_acc > 2.0:            return 0.75, "SURGE"
    elif vol_acc < 0.5:            return 0.25, "DORMANT"
    else:                          return 0.50, "NEUTRAL"

# ============================================================
# MISSING MONEY DETECTOR
# ============================================================

def detect_missing_money(ob):
    try:
        if not ob or "bids" not in ob:
            return False
        asks = [(float(p), float(q)) for p, q in ob["asks"]]
        bids = [(float(p), float(q)) for p, q in ob["bids"]]
        gaps = sum(1 for i in range(1, len(asks))
                   if (asks[i][0]-asks[i-1][0])/asks[i-1][0] > 0.003)
        gaps += sum(1 for i in range(1, len(bids))
                    if (bids[i-1][0]-bids[i][0])/bids[i-1][0] > CONFIG.get("MISSING_MONEY_GAP_RATIO", 0.003))
        return gaps > 2
    except:
        return False

CONFIG["MISSING_MONEY_GAP_RATIO"] = 0.003

# ============================================================
# TRADE ENGINE — FIXED LOT SIZE
# ============================================================

class TradeEngine:
    def __init__(self):
        self._client    = None
        self._lot_cache = {}   # cache lot sizes so we don't fetch every scan

    def _get_client(self):
        if self._client is None:
            from binance.client import Client
            self._client = Client(CONFIG["BINANCE_API_KEY"], CONFIG["BINANCE_API_SECRET"])
        return self._client

    def get_usdt_balance(self):
        try:
            account = self._get_client().get_account()
            for b in account["balances"]:
                if b["asset"] == "USDT":
                    return float(b["free"])
        except Exception as e:
            print(f"  ⚠️  Balance error: {e}")
        return 0.0

    def get_asset_balance(self, asset):
        try:
            account = self._get_client().get_account()
            for b in account["balances"]:
                if b["asset"] == asset:
                    return float(b["free"])
        except:
            pass
        return 0.0

    def _get_lot_size(self, symbol):
        if symbol not in self._lot_cache:
            self._lot_cache[symbol] = get_lot_size(symbol)
        return self._lot_cache[symbol]

    def buy(self, symbol, price, danger_edge):
        """Place a market BUY order with correct lot size."""
        try:
            usdt = self.get_usdt_balance()
            if usdt < 10:
                print(f"  ⚠️  Only ${usdt:.2f} USDT — need at least $10")
                return None

            trade_usdt       = max(usdt * CONFIG["MAX_PORTFOLIO_RISK"], 10.0)
            min_qty, step    = self._get_lot_size(symbol)
            raw_qty          = trade_usdt / price
            quantity         = round_quantity(raw_qty, step)

            if quantity < min_qty:
                print(f"  ⚠️  {symbol}: quantity {quantity} below minimum {min_qty}")
                return None

            actual_cost = quantity * price
            print(f"  🛒 Buying {quantity} {symbol} @ ~${price:.4f}  (${actual_cost:.2f})")

            order = self._get_client().create_order(
                symbol=symbol, side="BUY", type="MARKET", quantity=quantity
            )

            filled_price = float(order.get("fills", [{}])[0].get("price", price)) if order.get("fills") else price
            danger_edge.register(symbol, filled_price, "long", quantity)

            self._log({
                "timestamp": datetime.now().isoformat(), "action": "BUY",
                "symbol": symbol, "quantity": quantity,
                "price": filled_price, "cost_usdt": actual_cost,
                "order_id": order.get("orderId","?"),
            })

            print(f"  ✅ BOUGHT {quantity} {symbol} @ ${filled_price:.4f}")
            return order

        except Exception as e:
            print(f"  ❌ BUY failed {symbol}: {e}")
            return None

    def sell(self, symbol, danger_edge, reason="signal"):
        """Sell entire position in symbol."""
        try:
            asset    = symbol.replace("USDT","")
            quantity = self.get_asset_balance(asset)

            if quantity <= 0:
                print(f"  ⚠️  No {asset} to sell")
                danger_edge.close(symbol)
                return None

            min_qty, step = self._get_lot_size(symbol)
            quantity      = round_quantity(quantity, step)

            if quantity < min_qty:
                print(f"  ⚠️  {symbol}: sell quantity {quantity} too small")
                return None

            price = get_current_price(symbol)
            print(f"  💰 Selling {quantity} {symbol} @ ~${price:.4f}  reason: {reason}")

            order = self._get_client().create_order(
                symbol=symbol, side="SELL", type="MARKET", quantity=quantity
            )

            pos  = danger_edge.close(symbol)
            pnl  = ((price - pos["entry"]) / pos["entry"] * 100) if pos else 0

            self._log({
                "timestamp": datetime.now().isoformat(), "action": "SELL",
                "symbol": symbol, "quantity": quantity,
                "price": price, "pnl_pct": round(pnl, 3),
                "reason": reason, "order_id": order.get("orderId","?"),
            })

            print(f"  ✅ SOLD {quantity} {symbol} @ ${price:.4f}  PnL: {pnl:+.2f}%")
            return order

        except Exception as e:
            print(f"  ❌ SELL failed {symbol}: {e}")
            return None

    def _log(self, record):
        exists = os.path.exists(CONFIG["TRADE_LOG"])
        with open(CONFIG["TRADE_LOG"], "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=record.keys())
            if not exists: w.writeheader()
            w.writerow(record)

# ============================================================
# POSITION MONITOR — checks open trades every scan
# ============================================================

def monitor_positions(danger_edge, trade_engine, markov):
    """Check all open positions for stop loss / take profit / signal exit."""
    for symbol in list(danger_edge.open_trades.keys()):
        price = get_current_price(symbol)
        if not price:
            continue

        de_hit, reason = danger_edge.check(symbol, price, 0)
        pos            = danger_edge.open_trades[symbol]
        pnl            = danger_edge.get_pnl(symbol, price)

        print(f"  📊 {symbol}  entry=${pos['entry']:.4f}  now=${price:.4f}  PnL={pnl:+.2%}")

        if de_hit:
            trade_engine.sell(symbol, danger_edge, reason)
            markov.force_state(symbol, "MONITOR")

# ============================================================
# SCAN
# ============================================================

def scan_coins(coins, tier, markov, danger_edge, trade_engine, all_results):
    log = []
    for symbol in coins:
        try:
            # If we have an open position, monitor it first
            if danger_edge.has_position(symbol):
                price  = get_current_price(symbol)
                de_hit, reason = danger_edge.check(symbol, price, compute_system_cancer(all_results))
                if de_hit:
                    trade_engine.sell(symbol, danger_edge, reason)
                    markov.force_state(symbol, "MONITOR")
                continue

            df     = fetch_klines(symbol)
            result = compute_cancer_index(df)
            if not result:
                print(f"  {symbol:<16} — no data")
                continue

            ci    = result["Ci"]
            price = result["price"]
            all_results[symbol] = result
            Csys  = compute_system_cancer(all_results)

            # Only block new entry if max trades reached
            at_max    = danger_edge.count() >= CONFIG["MAX_OPEN_TRADES"]
            de_hit, _ = danger_edge.check(symbol, price, Csys)

            state, reason = markov.transition(symbol, ci, Csys, de_hit and at_max)
            hfm, _        = compute_human_field(df) if tier == 1 else (0.5, "N/A")
            mm_hit        = detect_missing_money(fetch_order_book(symbol)) if tier == 1 else False

            should_trade = (
                state == "STRIKE"
                and not at_max
                and not mm_hit
                and Csys < CONFIG["CSYS_DANGER"]
            )

            direction = None
            if should_trade:
                direction = ("short" if ci > CONFIG["CANCER_STRIKE_THRESHOLD"]
                             else "long" if ci < CONFIG["CANCER_HEALTHY_THRESHOLD"] else None)

            trade_result = None
            if should_trade and direction == "long":
                trade_result = trade_engine.buy(symbol, price, danger_edge)
                if trade_result:
                    markov.force_state(symbol, "STRIKE")

            ci_icon    = "🔴" if ci > 0.65 else ("🟡" if ci > 0.45 else "🟢")
            state_icon = {"STRIKE":"⚡","CONFIRMING":"🔄","CANCEL":"❌"}.get(state,"👁")
            trade_str  = f"  → {direction.upper()}" if trade_result else ""

            print(f"  T{tier} {symbol:<16} Ci={ci:.3f}{ci_icon}  "
                  f"{state:<12}{state_icon}  HFM={hfm:.2f}{trade_str}")

            log.append({
                "timestamp": datetime.now().isoformat(), "tier": tier,
                "symbol": symbol, "ci": round(ci,4), "csys": round(Csys,4),
                "state": state, "hfm": round(hfm,2),
                "mm": mm_hit, "traded": trade_result is not None,
                "direction": direction or "", "price": price,
            })
            time.sleep(0.25)

        except Exception as e:
            print(f"  {symbol:<16} — error: {e}")
    return log

def save_log(log):
    if not log: return
    exists = os.path.exists(CONFIG["LOG_FILE"])
    with open(CONFIG["LOG_FILE"], "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log[0].keys())
        if not exists: w.writeheader()
        w.writerows(log)

# ============================================================
# MAIN LOOP
# ============================================================

def run_bot():
    print("=" * 64)
    print("  NGCF TRADING BOT v5  —  LIVE MODE  —  FIXED")
    print(f"  {len(CONFIG['TIER1_COINS'])} major coins every 5 min")
    print(f"  {len(CONFIG['TIER2_COINS'])} mid-cap coins every 15 min")
    print("=" * 64)
    print("\n  ⚠️  LIVE TRADING STARTS IN 5 SECONDS — Ctrl+C to cancel\n")
    time.sleep(5)

    markov       = MarkovStateMachine()
    danger_edge  = DangerEdge()
    trade_engine = TradeEngine()
    all_results  = {}

    bal = trade_engine.get_usdt_balance()
    print(f"  Starting USDT balance: ${bal:.2f}")

    # ── Recover APT position from previous session ───────────
    apt_qty = trade_engine.get_asset_balance("APT")
    if apt_qty > 0:
        apt_price = get_current_price("APTUSDT")
        print(f"\n  🔄 Recovering APT position: {apt_qty} APT @ current ${apt_price:.4f}")
        danger_edge.register("APTUSDT", 0.94, "long", apt_qty)  # entry was $0.94
        markov.force_state("APTUSDT", "STRIKE")
        print(f"  APT PnL so far: {danger_edge.get_pnl('APTUSDT', apt_price):+.2%}")

    scan_count = 0
    last_tier2 = 0

    while True:
        try:
            scan_count += 1
            now = time.time()

            print(f"\n{'='*64}")
            print(f"  SCAN #{scan_count}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"{'='*64}")

            # Always check open positions first
            if danger_edge.count() > 0:
                print(f"\n  ── OPEN POSITIONS ──")
                monitor_positions(danger_edge, trade_engine, markov)

            print(f"\n  ── TIER 1 ──")
            log1 = scan_coins(CONFIG["TIER1_COINS"], 1,
                              markov, danger_edge, trade_engine, all_results)

            log2 = []
            if scan_count == 1 or (now - last_tier2) >= CONFIG["TIER2_INTERVAL_SECONDS"]:
                print(f"\n  ── TIER 2 ──")
                log2 = scan_coins(CONFIG["TIER2_COINS"], 2,
                                  markov, danger_edge, trade_engine, all_results)
                last_tier2 = now

            Csys      = compute_system_cancer(all_results)
            csys_flag = "🔴 DANGER" if Csys > 0.60 else ("🟡 ELEVATED" if Csys > 0.40 else "🟢 HEALTHY")
            bal       = trade_engine.get_usdt_balance()

            print(f"\n  Csys={Csys:.3f} {csys_flag}  |  "
                  f"Open positions: {danger_edge.count()}  |  "
                  f"USDT: ${bal:.2f}")

            save_log(log1 + log2)
            print(f"  Next scan in 5 min...")
            time.sleep(CONFIG["TIER1_INTERVAL_SECONDS"])

        except KeyboardInterrupt:
            bal = trade_engine.get_usdt_balance()
            print(f"\n  Bot stopped after {scan_count} scans")
            print(f"  Open positions: {list(danger_edge.open_trades.keys())}")
            print(f"  USDT balance: ${bal:.2f}")
            break
        except Exception as e:
            print(f"\n  ⚠️  Error: {e} — retrying in 60s")
            time.sleep(60)

# ============================================================
# START
# ============================================================

run_bot()
