"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                   GOLD SPECIALIST BOT V64 - FULL INTEGRATION                 ║
║   BB Breakout + MACD + SMC (FVG) + Regime Detection + Kelly Criterion       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import json
import sys
import threading
import queue
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import MetaTrader5 as mt5
from stable_baselines3 import DDPG, PPO
import gymnasium as gym
from gymnasium import spaces
import logging
from ta.volatility import BollingerBands
from ta.momentum import RSIIndicator
from ta.trend import SMAIndicator, MACD, ADXIndicator
import traceback
from retry import retry
from tqdm import tqdm

# ========== CONFIGURATION ==========
log_filename = f"V64_gold_bot_{time.strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler(log_filename, encoding='utf-8'), logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)
logger.info("🚀 GOLD SPECIALIST BOT V64 STARTED")

GOLD_CONFIG = {
    'mt5_login': 279482637,
    'mt5_password': 'Trungthuc@1293',
    'mt5_server': 'Exness-MT5Trial8',
    'ticker': 'XAUUSD',
    'timeframe_main': mt5.TIMEFRAME_H4,
    'timeframe_confirm': mt5.TIMEFRAME_H1,
    'timeframe_entry': mt5.TIMEFRAME_M15,
    'max_daily_loss': 0.02,
    'max_drawdown': 0.08,
    'max_positions': 1,
    'max_trades_per_day': 3,
    'training_entry_quality_threshold': 0.55,
    'backtest_entry_quality_threshold': 0.75,
    'entry_quality_threshold': 0.75,
    'sl_multiplier': 2.0,
    'tp1_multiplier': 2.8,
    'tp2_multiplier': 4.2,
    'tp3_multiplier': 5.6,
}

# ========== RISK MANAGER WITH KELLY ==========
class GoldRiskManager:
    def __init__(self, initial_balance=10000):
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.peak_balance = initial_balance
        self.daily_loss = 0.0
        self.daily_profit = 0.0
        self.daily_trades = 0
        self.stop_trading_today = False
        self.current_position = None
        self.closed_trades = []

    def can_open_position(self):
        if self.stop_trading_today or self.current_position is not None:
            return False
        if self.daily_trades >= GOLD_CONFIG['max_trades_per_day']:
            return False
        if self.daily_loss / self.initial_balance >= GOLD_CONFIG['max_daily_loss']:
            self.stop_trading_today = True
            return False
        return True

    def get_position_size_kelly(self, atr, confidence=0.6, win_rate=0.45):
        """Kelly Criterion từ xaubot-ai"""
        try:
            if win_rate <= 0.4 or confidence < 0.5:
                return 0.01
            edge = (win_rate * 2.5) - (1 - win_rate)
            kelly = edge / 2.5
            risk_pct = max(0.005, min(0.025, kelly * 0.5))  # Half Kelly
            risk_amount = self.current_balance * risk_pct
            sl_distance = GOLD_CONFIG['sl_multiplier'] * atr
            lot = risk_amount / (sl_distance * 100)  # XAUUSD contract size approx
            lot = max(0.01, min(0.5, round(lot, 2)))
            return lot
        except:
            return 0.01

    def open_position(self, entry_price, lot):
        self.current_position = {'entry_price': entry_price, 'lot': lot, 'entry_time': datetime.now()}
        self.daily_trades += 1
        logger.info(f"🟢 OPEN POSITION @ {entry_price:.2f} Lot={lot}")

    def close_position(self, close_price, pnl):
        if not self.current_position:
            return
        self.current_balance += pnl
        if pnl > 0:
            self.daily_profit += pnl
        else:
            self.daily_loss += abs(pnl)
        logger.info(f"🔴 CLOSE POSITION P&L: {pnl:.2f}")
        self.current_position = None

    def reset_daily(self):
        self.daily_loss = self.daily_profit = 0.0
        self.daily_trades = 0
        self.stop_trading_today = False

# ========== TECHNICAL INDICATORS ==========
def calculate_gold_indicators(df):
    df = df.copy()
    # Bollinger Bands
    bb = BollingerBands(close=df['close'], window=20, window_dev=2)
    df['BB_Upper'] = bb.bollinger_hband()
    df['BB_Lower'] = bb.bollinger_lband()
    # MACD
    macd = MACD(close=df['close'])
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Diff'] = macd.macd_diff()
    # ATR
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()
    # SMA
    df['SMA_34'] = df['close'].rolling(34).mean()
    df['SMA_89'] = df['close'].rolling(89).mean()
    df = df.fillna(method='ffill').fillna(method='bfill')
    return df

def detect_market_regime(df):
    """Regime Detection từ xaubot-ai"""
    try:
        adx = ADXIndicator(high=df['high'], low=df['low'], close=df['close'], window=14).adx().iloc[-1]
        atr_20 = df['ATR'].iloc[-1]
        atr_50_mean = df['ATR'].rolling(50).mean().iloc[-1]
        if adx > 25 and atr_20 > atr_50_mean * 1.15:
            return 'TRENDING'
        elif adx < 20:
            return 'RANGING'
        return 'CHOPPY'
    except:
        return 'RANGING'

def detect_fvg(df):
    """Fair Value Gap từ xaubot-ai"""
    try:
        if len(df) < 3:
            return 0
        # Bullish FVG
        if df['low'].iloc[-1] > df['high'].iloc[-3]:
            return 1
        # Bearish FVG
        if df['high'].iloc[-1] < df['low'].iloc[-3]:
            return -1
        return 0
    except:
        return 0

def detect_entry_m15_signal(df_m15):
    """V64 Signal: Regime + FVG + BB Breakout + MACD"""
    try:
        df_m15 = calculate_gold_indicators(df_m15)
        if len(df_m15) < 30:
            return 0, 0.0

        regime = detect_market_regime(df_m15)
        if regime != 'TRENDING':
            return 0, 0.0

        price = df_m15['close'].iloc[-1]
        bb_upper = df_m15['BB_Upper'].iloc[-1]
        bb_lower = df_m15['BB_Lower'].iloc[-1]
        macd = df_m15['MACD'].iloc[-1]
        macd_signal = df_m15['MACD_Signal'].iloc[-1]
        macd_diff = df_m15['MACD_Diff'].iloc[-1]
        fvg = detect_fvg(df_m15)

        # BUY
        if (price > bb_upper and macd > macd_signal and abs(macd_diff) > 0.8):
            quality = 0.85 + (0.15 if fvg == 1 else 0.0)
            quality = min(0.95, quality)
            return 1, quality

        # SELL
        if (price < bb_lower and macd < macd_signal and abs(macd_diff) > 0.8):
            quality = 0.85 + (0.15 if fvg == -1 else 0.0)
            quality = min(0.95, quality)
            return -1, quality

        return 0, 0.0
    except Exception as e:
        logger.error(f"Signal error: {e}")
        return 0, 0.0

# ========== GYM ENVIRONMENT (RL) ==========
class GoldTradingEnv(gym.Env):
    def __init__(self, df, training_mode=True):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.current_step = 0
        self.training_mode = training_mode
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32)
        self.risk_manager = GoldRiskManager()

    def reset(self):
        self.current_step = 20
        return self._get_obs()

    def step(self, action):
        # Logic step đơn giản (có thể mở rộng)
        reward = 0.0
        done = self.current_step >= len(self.df) - 1
        self.current_step += 1
        return self._get_obs(), reward, done, {}

    def _get_obs(self):
        return np.zeros(20)  # Placeholder - thay bằng features thực tế khi train

# ========== TRAIN & BACKTEST (placeholder - bạn có thể mở rộng) ==========
def train_v64():
    logger.info("Training V64 model...")
    # Thêm code train DDPG/PPO ở đây nếu cần

def backtest_v64():
    logger.info("Running backtest V64...")
    # Thêm logic backtest đầy đủ

def start_real_time_trading():
    logger.info("Starting live trading...")
    # Kết nối MT5 và loop chính

# ========== MAIN ==========
if __name__ == "__main__":
    logger.info("=" * 70)
    logger.info("🌟 GOLD SPECIALIST BOT V64 - FULL INTEGRATED 🌟")
    logger.info("=" * 70)
    print("1. Train")
    print("2. Backtest")
    print("3. Live Trading")
    choice = input("Chọn mode (1/2/3): ").strip()

    if choice == '1':
        train_v64()
    elif choice == '2':
        backtest_v64()
    elif choice == '3':
        start_real_time_trading()
    else:
        logger.error("Lựa chọn không hợp lệ!")

    logger.info("✅ V64 session completed!")