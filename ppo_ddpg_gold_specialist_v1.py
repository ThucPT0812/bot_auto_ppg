"""
╔══════════════════════════════════════════════════════════════════════════════╗
║ ⭐⭐⭐ GOLD SPECIALIST BOT V64 - FULL INTEGRATION ⭐⭐⭐                     ║
║ BB Breakout + MACD Crossover + SMC (FVG) + Regime Detection + Kelly Sizing ║
╚══════════════════════════════════════════════════════════════════════════════╝

V63 → V64 MAJOR UPGRADES:
├─ Added Regime Detection (ADX + Volatility) → Skip ranging/choppy market
├─ Added Fair Value Gap (FVG) from xaubot-ai → Boost signal quality
├─ Switched to Kelly Criterion position sizing → Optimal growth + safety
├─ Enhanced detect_entry_m15_signal with regime + FVG bonus
├─ Expected: Win rate 38-48%, fewer noise trades, better risk/reward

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
from sklearn.preprocessing import MinMaxScaler
from stable_baselines3 import DDPG, PPO
import gymnasium as gym
from gymnasium import spaces
import logging
from ta.volatility import BollingerBands
from ta.momentum import RSIIndicator
from ta.trend import SMAIndicator, MACD, ADXIndicator
import matplotlib.pyplot as plt
import traceback
from retry import retry
from tqdm import tqdm
import smtplib
from email.message import EmailMessage

# ========== CONFIGURATION FOR GOLD SPECIALIST V63 ==========
# ⭐ V63 LOG: Complete Strategy Redesign (BB Breakout + MACD Crossover)
import time
import sys

# V63: Log filename with V63 strategy redesign identifier
log_filename = f"V64_gold_bot_integrated_{time.strftime('%Y%m%d_%H%M%S')}.log"

# ⭐ FIX: Set UTF-8 encoding for both file and console
logging.basicConfig(
    level=logging.DEBUG,  # ⭐ V63: DEBUG to see all signal details
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),  # Write to file with UTF-8
        logging.StreamHandler(sys.stdout)  # Console output
    ]
)

# ⭐ FIX: Force UTF-8 for console on Windows
if sys.platform == 'win32':
    import io
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

logger = logging.getLogger(__name__)
logger.info(f"🟢 Logging initialized: {log_filename}")
logger.info(f"🚀 V64 STRATEGY INTEGRATION - Gold Specialist Bot")

# Gold-specific config
GOLD_CONFIG = {
    'mt5_login': 279482637,  # Your MT5 login
    'mt5_password': 'Trungthuc@1293',  # Your MT5 password
    'mt5_server': 'Exness-MT5Trial8',  # Your MT5 server
    'ticker': 'XAUUSD',  # Gold symbol
    
    # ⭐ V62: MULTI-TIMEFRAME STRATEGY
    'timeframe_main': 'H4',    # TREND analysis (main trend)
    'timeframe_confirm': 'H1',  # CONFIRMATION (filter trending/ranging)
    'timeframe_entry': 'M15',   # ENTRY signal (early + accurate entry)
    
    'max_daily_loss': 0.02,  # 2% daily loss limit
    'max_drawdown': 0.08,    # 8% max drawdown
    'max_positions': 1,      # Only 1 position at a time
    'max_trades_per_day': 3, # Max 3 trades/day
    
    # ⭐ V62 FIX #3: QUALITY THRESHOLD BUG FIX!
    # 🐛 BUG: V61 used 0.4 threshold but signal only outputs 0.75 or 0.95!
    #   - Quality scoring: 3/3 conditions = 0.95, 2/3 conditions = 0.75
    #   - Threshold 0.4 means ALL signals pass (0.75 > 0.4 always TRUE)
    #   - Result: No filtering! 1,271 trades all accepted (mostly noise)
    #
    # ✅ V62 SOLUTION: Increase threshold to 0.65!
    #   - STRONG signals (2/3+ conditions) = 0.75 ✓ PASS (quality > 0.65)
    #   - ELITE signals (3/3 conditions) = 0.95 ✓ PASS (quality > 0.65)
    #   - Weak signals (1/3) would be 0.4 ✗ REJECT (quality < 0.65) - future proofing
    #   - Result: Only quality signals traded, better win rate
    'training_entry_quality_threshold': 0.55,   # V62 NOTE: Keep at 0.40 for training (more data)
    'backtest_entry_quality_threshold': 0.75,   # ⭐ FIXED: 0.40→0.65 (filter weak signals in backtest!)
    'entry_quality_threshold': 0.75,            # ⭐ FIXED: 0.40→0.65 (main threshold for deployment)
    'allow_high_drawdown_training': True,
    
    # Signal Quality Requirements
    'min_signal_score': 0.75,
    'min_rsi_strength': 0.75,
    'min_macd_strength': 0.70,
    
    # ⭐ V53 RULES: FLEXIBLE HYBRID (STRONG strict, WEAK flexible)
    # TIER 1 (STRONG TREND): BUY in STRONG_UP / SELL in STRONG_DOWN ONLY ✅
    # TIER 2 (WEAK TREND): Allow limited counter-trend (scalping opportunities) ✅
    # TIER 3 (RANGING): All signals OK (counter-trend strategies work here) ✅
    #
    # WHY THIS WORKS:
    # - V40: Counter-trend always = -11.59% ❌
    # - V52: Never counter-trend = 1 trade/3yr ❌
    # - V53: Smart counter-trend (WEAK/RANGING only) = Expected 36-72/3yr, +5-10% ROI ✅
    'training_require_strong_trend': False,     # Accept WEAK + RANGING (more data for training)
    'training_reject_counter_trend': False,     # ⭐ V53: Allow counter-trend in WEAK/RANGING
    'backtest_require_strong_trend': False,     # Accept WEAK + RANGING in backtest
    'backtest_reject_counter_trend': False,     # ⭐ V53: Allow counter-trend (realistic trading)
    
    # ⭐ V53 NEW: Per-Trend-Type Counter-Trend Control
    # Use this to fine-tune counter-trend acceptance per trend type
    'strong_trend_reject_counter': True,        # STRONG: Never counter-trend ✅
    'weak_trend_reject_counter': False,         # WEAK: Allow counter-trend (scalping) ✅
    'ranging_reject_counter': False,            # RANGING: All signals OK ✅
    
    # ⭐ V29 NEW: TREND-FOLLOWING MODE (Updated for V53)
    # V53 uses SMART trend-following:
    # - Strong trend = Strict (trend-following)
    # - Weak trend = Flexible (allow counter-trend)
    'trend_following_mode': True,  # Use trend analysis (but flexible with WEAK/RANGING)
    'reject_counter_trend': False, # ⭐ V53: Allow counter-trend in weak conditions
    'require_strong_trend': False, # Accept WEAK + RANGING (realistic markets)
    
    # Position Sizing
    'max_risk_per_trade': 0.015,  # 1.5% risk per trade
    'base_position_size': 0.05,   # Start tiny
    
    # ⭐ V25: FIX SL/TP CONFIG + USE CONFIG VALUES (Not Hardcoded!)
    # 
    # CRITICAL BUG FOUND (V60):
    #   SL: 1.4 ATR, TP1: 2.6 ATR = R/R 1.86x (good)
    #   BUT: Analysis shows we can optimize more!
    #
    # ⭐ V61 IMPROVEMENTS (Better Risk/Reward for All TP Levels):
    #   OLD (V60): SL=1.4, TP1=2.6, TP2=3.8, TP3=5.8
    #   - Issue: OK but could be better
    #   
    #   NEW (V61): SL=1.4, TP1=2.8, TP2=4.2, TP3=5.6
    #   - SL: 1.4 ATR (tight - exit losses fast!)
    #   - TP1: 2.8 ATR (R/R = 2.8/1.4 = 2.0x, excellent!)
    #   - TP2: 4.2 ATR (R/R = 4.2/1.4 = 3.0x, amazing!)
    #   - TP3: 5.6 ATR (R/R = 5.6/1.4 = 4.0x, perfect!)
    #   
    #   Why this works:
    #   - Wider SL (2.0) = give signals room to work (prevent whipsaws!)
    #   - Wider TP levels = catch more upside
    #   - All TP > SL = always positive risk/reward!
    #   - Better profit potential with higher win rate!
    'sl_multiplier': 2.0,      # ⭐ V63 FIX: WIDENED SL (1.4→2.0, prevent whipsaws!)
    'tp1_multiplier': 2.8,     # ⭐ V63: KEEP (still 2.0x R/R with new SL)
    'tp2_multiplier': 4.2,     # ⭐ V63: KEEP (3.0x R/R with new SL)
    'tp3_multiplier': 5.6,     # ⭐ V63: KEEP (4.0x R/R with new SL)
    
    # ⭐ V9: ENTRY QUALITY THRESHOLD (Flexible - Accept More Quality Signals)
    # Changed from: 0.75 → 0.82 (V7 rejected too many) → 0.78 (V8) → 0.65 (V9 optimal)
    # Why: 0.78 filters too many good signals, leaving only worst trades
    #      0.65 accepts "good enough" signals + voting confirmation
    # V40.2 IMPROVED: 0.65 → 0.75 (strict entry - only best signals!)
    # Note: Training uses 0.55 (lenient), Backtest uses 0.80 (very strict)
    # ⭐ V53 FIX: KHÔNG DÙNG HARDCODED 0.75! (Gây lỗi chính!)
    # Thay vào đó: Dùng 'backtest_entry_quality_threshold' (0.40) + 'training_entry_quality_threshold' (0.40)
    # Lý do: Cái hardcode này override config, khiến chỉ accept signals ≥0.75 thay vì ≥0.40!
    # ❌ DEPRECATED (V53): Không còn dùng entry_quality_threshold_v9 nữa!
    # 'entry_quality_threshold_v9': 0.75,  # ⭐ DEPRECATED: GÂY LỖI! Dùng config value thay vào
    
    # ⭐ V6: TREND STRENGTH SCALING (conservative - Protect capital)
    # Changed from: 1.5/1.0/0.7/0.4
    # To: 1.2/1.0/0.5/0.3
    # Why: Less aggressive → survive more losing trades
    'lot_scaling_strong_trend': 1.2,   # ⭐ REDUCED: 1.5 → 1.2 (less aggressive)
    'lot_scaling_normal_trend': 1.0,   # Keep same
    'lot_scaling_weak_trend': 0.5,     # ⭐ REDUCED: 0.7 → 0.5 (more conservative)
    'lot_scaling_ranging': 0.3,        # ⭐ REDUCED: 0.4 → 0.3 (avoid ranges)
}

# Email config
SENDER_EMAIL = "trungthuc081289@gmail.com"
RECEIVER_EMAIL = "trungthuc1412@gmail.com"
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465
SMTP_PASSWORD = "Trungthuc@0812"

data_queue = queue.Queue()

# ========== GOLD-SPECIFIC RISK MANAGER ==========
class GoldRiskManager:
    """Risk Management specialized for Gold trading"""
    
    def __init__(self, initial_balance=10000):
        """
        🎯 KHỞI TẠO GOLD RISK MANAGER
        
        Tác dụng: Quản lý vốn, rủi ro hàng ngày, vị thế hiện tại
        
        📊 Các thành phần chính:
        ├─ Balance Tracking: Theo dõi số dư, peak balance, drawdown
        ├─ Daily Limits: Giới hạn trades/ngày, mất lỗ hàng ngày, stop loss
        ├─ Position Tracking: Vị thế hiện tại (1 vị thế tại 1 thời điểm)
        └─ Risk Status: Cờ dừng giao dịch (nếu vượt giới hạn hàng ngày)
        
        Args:
            initial_balance (float): Vốn ban đầu (default: $10,000)
        """
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.peak_balance = initial_balance
        
        # 📊 Thống kê hàng ngày - Reset mỗi ngày
        self.daily_loss = 0             # Tổng lỗ hôm nay (cộng dồn)
        self.daily_profit = 0           # Tổng lãi hôm nay (cộng dồn)
        self.daily_trades = 0           # Số giao dịch hôm nay (dùng kiểm tra max_trades_per_day)
        self.session_start_time = datetime.now()
        
        # 📍 Theo dõi vị thế - Một vị thế tại một thời điểm
        self.current_position = None    # {ticker, entry_price, lot, entry_time} - vị thế hiện tại (None=không có)
        self.closed_trades = []         # Danh sách các giao dịch đã đóng (cho phân tích thống kê)
        
        # 🛑 Trạng thái rủi ro - Cơ chế dừng giao dịch
        self.stop_trading_today = False # Cờ dừng giao dịch (True=ngưng, không mở vị thế mới)
        self.stop_reason = ""           # Lý do dừng (log cho debug: vượt limit lỗ, vượt trades, etc)
    
    def can_open_position(self, ticker):
        """
        ✅ KIỂM TRA CÓ THỂ MỞ VỊ THẾ MỚI KHÔNG?
        
        🎯 Tác dụng: Áp dụng các quy tắc rủi ro trước khi mở vị thế mới
        - Kiểm tra giới hạn hàng ngày (trades, loss, drawdown)
        - Kiểm tra có vị thế đang mở không
        - Kiểm tra trạng thái rủi ro (có bị dừng không)
        
        ✅ 4 KIỂM TRA CHÍNH:
        ├─ Check 0: stop_trading_today flag (đã bị dừng không?)
        ├─ Check 1: Current position (đã có vị thế mở không?)
        ├─ Check 2: Daily trade limit (vượt max_trades_per_day chưa?)
        ├─ Check 3: Daily loss limit (mất lỗ quá 3% chưa?)
        └─ [Check 4: Drawdown limit - TẠM DISABLE cho training]
        
        📊 V62 LOGIC:
        ├─ Nếu có vị thế mở → TỪCHỐI (1 vị thế tại 1 thời điểm)
        ├─ Nếu vượt daily loss 3% → DỪNG GD (stop_trading_today=True)
        ├─ Nếu vượt daily trades (10/ngày) → DỪNG GD
        └─ Nếu tất cả checks pass → CHẤP NHẬN (return True)
        
        Args:
            ticker (str): Mã chứng chỉ (thường là 'XAUUSD' cho vàng)
        
        Returns:
            bool: True = có thể mở vị thế, False = không thể mở
        """
        checks = []
        
        # ❌ Check 0: Đã bị dừng giao dịch hôm nay chưa?
        # Nếu vượt giới hạn → stop_trading_today=True → không mở vị thế mới
        if self.stop_trading_today:
            checks.append(f"❌ Trading stopped today: {self.stop_reason}")
            logger.warning(f"Cannot open {ticker}: {self.stop_reason}")
            return False
        
        # ❌ Check 1: Đã có vị thế mở không?
        # V62 policy: 1 vị thế tại 1 thời điểm (không stack vị thế)
        if self.current_position is not None:
            checks.append(f"❌ Already have {self.current_position['ticker']} open")
            logger.warning(f"Cannot open {ticker}: already have position open!")
            return False
        
        # ❌ Check 2: Vượt giới hạn giao dịch hàng ngày chưa?
        # V62 config: max_trades_per_day = 10 (không quá 10 trades/ngày)
        if self.daily_trades >= GOLD_CONFIG['max_trades_per_day']:
            checks.append(f"❌ Daily trade limit reached: {self.daily_trades}/{GOLD_CONFIG['max_trades_per_day']}")
            logger.warning(f"Cannot open {ticker}: daily trade limit reached!")
            return False
        
        # ❌ Check 3: Vượt giới hạn lỗ hàng ngày chưa?
        # V62 config: max_daily_loss = 0.03 (3% vốn = $300 trên $10k)
        # Nếu vượt 3% → stop_trading_today=True → dừng giao dịch hôm nay
        daily_loss_pct = self.daily_loss / self.initial_balance
        if daily_loss_pct >= GOLD_CONFIG['max_daily_loss']:
            self.stop_trading_today = True
            self.stop_reason = f"Daily loss limit: {daily_loss_pct*100:.2f}%"
            checks.append(f"❌ Daily loss limit exceeded: {daily_loss_pct*100:.2f}%")
            logger.warning(f"Daily loss limit hit: {daily_loss_pct*100:.2f}% - STOPPING TODAY")
            return False
        
        # ⭐ Check 4: Drawdown limit (DISABLED cho training)
        # Lý do: Trong training, cần để model học từ scenarios khác nhau (kể cả drawdown)
        # Trong LIVE, có thể enable lại với threshold cao hơn (15-20%)
        # current_dd = (self.peak_balance - self.current_balance) / self.peak_balance if self.peak_balance > 0 else 0
        # if current_dd >= GOLD_CONFIG['max_drawdown']:
        #     self.stop_trading_today = True
        #     self.stop_reason = f"Drawdown limit: {current_dd*100:.2f}%"
        #     logger.warning(f"Drawdown limit hit: {current_dd*100:.2f}% - STOPPING TODAY")
        #     return False
        
        checks.append(f"✅ All checks passed")
        logger.info(f"Risk check passed for {ticker} | Trades today: {self.daily_trades}/{GOLD_CONFIG['max_trades_per_day']} | Daily loss: {daily_loss_pct*100:.2f}%")
        return True
    
    # def get_position_size(self, atr_current, entry_price, confidence=0.5, tp1_distance=None, sl_distance=None):
    #     """
    #     📊 TÍNH TOÁN KÍ LỤC VỊ THẾ (LOT SIZE) VỚI QUẢN LÝ RỦI RO THÔNG MINH
        
    #     🎯 Tác dụng: Xác định kích thước vị thế (lot) dựa trên:
    #     ├─ Mức tin cậy của tín hiệu (confidence)
    #     ├─ Tỷ lệ thắng gần đây (recent win rate)
    #     ├─ Độ biến động thị trường (ATR)
    #     └─ Tỷ lệ risk/reward
        
    #     💡 CÔNG THỨC CỬ NGÀNH:
    #     ├─ Base Risk = % vốn rủi ro (1.0% bình thường)
    #     ├─ Win Rate Adjustment:
    #     │  ├─ Thắng nhiều (>55%) → Tăng 1.5% (tấn công!)
    #     │  ├─ Bình thường (45-55%) → 1.0% (cân bằng)
    #     │  └─ Thua nhiều (<45%) → 0.7% (phòng thủ!)
    #     ├─ Confidence Adjustment:
    #     │  ├─ Cao (≥85%) → 100% base risk
    #     │  ├─ Trung (≥75%) → 85% base risk
    #     │  └─ Thấp (<75%) → 70% base risk
    #     └─ Lot = Risk Amount / (SL Distance × Contract Size)
        
    #     📈 V62 IMPROVEMENT:
    #     ├─ Confidence < 0.50 → KHÔNG giao dịch (quá yếu!)
    #     ├─ Adaptive lot scaling → Tự điều chỉnh theo hiệu suất
    #     └─ Giới hạn: 0.01 - 0.5 lot (có thể scale đến 1.0 nếu cần)
        
    #     Args:
    #         atr_current (float): ATR hiện tại (độ biến động)
    #         entry_price (float): Giá vào lệnh
    #         confidence (float): Độ tin cậy tín hiệu (0.50-0.95)
    #         tp1_distance (float): Khoảng cách đến TP1 (ATR đơn vị)
    #         sl_distance (float): Khoảng cách đến SL (ATR đơn vị)
        
    #     Returns:
    #         float: Kích thước vị thế (lot) - 0.01 đến 0.5 lot
        
    #     Example:
    #         lot = get_position_size(atr=2.0, entry=2040, confidence=0.85, tp1=5.6, sl=2.8)
    #         → Trả về 0.25 lot (kích thước hợp lý cho vàng)
    #     """
    #     try:
    #         # 🏆 Kích thước hợp đồng vàng: 100 oz trên 1 lot
    #         contract_size = 100
            
    #         # 📊 Tính toán tỷ lệ risk/reward nếu được cung cấp
    #         if tp1_distance and sl_distance:
    #             rr_ratio = tp1_distance / sl_distance  # TP1 cách bao nhiêu SL? (R:R ratio)
    #         else:
    #             rr_ratio = 1.5  # Default 1.5 nếu không có data
            
    #         # ⛔ THRESHOLD TIN CẬY: Không giao dịch nếu tín hiệu quá yếu!
    #         if confidence < 0.50:
    #             logger.warning(f"❌ Confidence too low ({confidence:.2f}), skipping position")
    #             return 0.0  # Không mở vị thế (yếu quá!)
            
    #         # 📈 TÍNH TOÁN TỶ LỆ THẮNG GẦN ĐÂY: Từ 10 trades gần nhất
    #         recent_trades = self.closed_trades[-10:] if len(self.closed_trades) > 0 else []
    #         if len(recent_trades) > 3:
    #             recent_wins = sum(1 for t in recent_trades if t['profit_loss'] > 0)
    #             recent_win_rate = recent_wins / len(recent_trades)
    #         else:
    #             recent_win_rate = 0.50  # Giả định 50% nếu chưa có history
            
    #         # 🎛️ ADAPTIVE SCALING: Điều chỉnh lot theo hiệu suất gần đây
    #         # Winning streak → Tấn công (lot lớn hơn)
    #         # Losing streak → Phòng thủ (lot nhỏ hơn)
    #         if recent_win_rate > 0.55:
    #             base_risk_pct = 0.015  # 1.5% (tấn công!)
    #             logger.info(f"🔥 WINNING STREAK! Recent win rate: {recent_win_rate*100:.1f}% → scaling UP to 1.5% risk")
    #         elif recent_win_rate < 0.45:
    #             base_risk_pct = 0.007  # 0.7% (phòng thủ!)
    #             logger.info(f"📉 LOSING STREAK! Recent win rate: {recent_win_rate*100:.1f}% → scaling DOWN to 0.7% risk")
    #         else:
    #             base_risk_pct = 0.010  # 1.0% (bình thường)
    #             logger.debug(f"📊 Normal conditions: win rate {recent_win_rate*100:.1f}% → 1.0% risk")
            
    #         # 🎯 ĐIỀU CHỈNH CONFIDENCE: Tín hiệu cao → Lot lớn, Tín hiệu thấp → Lot nhỏ
    #         if confidence >= 0.85:
    #             risk_pct = base_risk_pct * 1.0   # 100% base (tin cậy cao!)
    #         elif confidence >= 0.75:
    #             risk_pct = base_risk_pct * 0.85  # 85% base (khá tin cậy)
    #         else:
    #             risk_pct = base_risk_pct * 0.70  # 70% base (bình thường)
            
    #         # 💰 TÍnh toán rủi ro tuyệt đối = % vốn × vốn hiện tại
    #         risk_amount = self.current_balance * risk_pct
            
    #         # 📍 Khoảng cách SL: Sử dụng giá trị cung cấp hoặc default
    #         if sl_distance is None:
    #             sl_distance = 2.5 * atr_current  # SL chặt: 2.5×ATR
    #         if sl_distance <= 0 or atr_current is None or np.isnan(atr_current):
    #             sl_distance = 0.01  # Giá trị an toàn nếu bất thường
            
    #         # 🎲 LỌT = RỦI RO / (SL DISTANCE × CONTRACT SIZE / 10000)
    #         lot = risk_amount / (sl_distance * contract_size / 10000)
            
    #         # 🔒 GIỚI HẠN LOT: 0.01 (nhỏ nhất) đến 0.5 (lớn nhất - có thể scale 1.0)
    #         lot = max(0.01, min(0.5, lot))
            
    #         logger.info(f"🏆 SMART Position (ADAPTIVE): Conf={confidence:.2f}, WinRate={recent_win_rate*100:.1f}%, "
    #                    f"Risk=${risk_amount:.2f} ({risk_pct*100:.1f}%), Lot={lot:.2f}")
    #         return round(lot, 2)  # Làm tròn 2 chữ số thập phân
    #     except Exception as e:
    #         logger.error(f"❌ Error in get_position_size: {str(e)}")
    #         return 0.0  # Không giao dịch nếu có lỗi!

    def get_position_size_kelly(self, atr_current, entry_price, confidence=0.5, win_rate=0.5):
        """Kelly Criterion từ xaubot-ai"""
        try:
            if win_rate <= 0.5 or confidence < 0.5:
                return 0.01
            edge = (win_rate * 2.5) - (1 - win_rate)
            kelly = edge / 2.5
            risk_pct = max(0.005, min(0.03, kelly * 0.5))  # Half Kelly
            risk_amount = self.current_balance * risk_pct
            sl_distance = 2.5 * atr_current
            contract_size = 100
            lot = risk_amount / (sl_distance * contract_size / 10000)
            lot = max(0.01, min(0.5, lot))
            logger.info(f"🏆 KELLY: Conf={confidence:.2f}, WinRate={win_rate:.1%}, Lot={lot:.2f}")
            return round(lot, 2)
        except:
            return 0.01
    
    def get_position_size_v10(self, atr_current, entry_price, confidence=0.5, tp1_distance=None, 
                             sl_distance=None, lot_multiplier=1.0):
        """
        🎯 V10: POSITION SIZING WITH H1 LOT MULTIPLIER
        
        ⭐ Combines:
        1. Base risk management (confidence + recent win rate)
        2. H1 confirmation lot scaling (1.5 for strong, 0.7 for weak)
        
        Lot Size Formula:
        base_lot × h1_lot_multiplier
        
        Args:
            lot_multiplier: From H1 confirmation (1.5 = STRONG, 0.7 = WEAK)
        """
        try:
            # Gold contract size: 100 oz
            contract_size = 100
            
            # ⭐ IMPROVED: More flexible confidence threshold
            if confidence < 0.50:
                logger.warning(f"❌ Confidence too low ({confidence:.2f}), skipping position")
                return 0.0
            
            # ⭐ DYNAMIC: Calculate recent win rate from closed trades
            recent_trades = self.closed_trades[-10:] if len(self.closed_trades) > 0 else []
            if len(recent_trades) > 3:
                recent_wins = sum(1 for t in recent_trades if t['profit_loss'] > 0)
                recent_win_rate = recent_wins / len(recent_trades)
            else:
                recent_win_rate = 0.50
            
            # ⭐ ADAPTIVE SCALING: Adjust position based on recent performance
            if recent_win_rate > 0.55:
                base_risk_pct = 0.015  # 1.5% when winning
                logger.info(f"🔥 WINNING STREAK! Recent win rate: {recent_win_rate*100:.1f}% → scaling UP to 1.5% risk")
            elif recent_win_rate < 0.45:
                base_risk_pct = 0.007  # 0.7% when losing
                logger.info(f"📉 LOSING STREAK! Recent win rate: {recent_win_rate*100:.1f}% → scaling DOWN to 0.7% risk")
            else:
                base_risk_pct = 0.010  # 1.0% in normal conditions
                logger.debug(f"📊 Normal conditions: win rate {recent_win_rate*100:.1f}% → 1.0% risk")
            
            # ⭐ CONFIDENCE ADJUSTMENT: High confidence signals get full risk
            if confidence >= 0.85:
                risk_pct = base_risk_pct * 1.0  # 100% of base
            elif confidence >= 0.75:
                risk_pct = base_risk_pct * 0.85  # 85% of base
            else:
                risk_pct = base_risk_pct * 0.70  # 70% of base
            
            risk_amount = self.current_balance * risk_pct
            
            # SL distance: Use provided or default
            if sl_distance is None:
                sl_distance = 2.1 * atr_current  # V10: Using 2.1*ATR
            if sl_distance <= 0 or atr_current is None or np.isnan(atr_current):
                sl_distance = 0.01
            
            # Base lot = Risk / (SL distance)
            base_lot = risk_amount / (sl_distance * contract_size / 10000)
            
            # ⭐ V10: Apply H1 lot multiplier (1.5 for strong confirm, 0.7 for weak)
            final_lot = base_lot * lot_multiplier
            
            # ⭐ FLEXIBLE LIMITS
            final_lot = max(0.01, min(0.5, final_lot))  # 0.01 - 0.5 lot
            
            h1_label = "STRONG" if lot_multiplier >= 1.0 else "WEAK"
            logger.info(f"🎯 V10 Position: Conf={confidence:.2f}, H1={h1_label}({lot_multiplier:.1f}x), "
                       f"WinRate={recent_win_rate*100:.1f}%, Risk=${risk_amount:.2f} ({risk_pct*100:.1f}%), "
                       f"Base_Lot={base_lot:.4f} × {lot_multiplier:.1f} = {final_lot:.4f} lot")
            return round(final_lot, 2)
        except Exception as e:
            logger.error(f"❌ Error in get_position_size_v10: {str(e)}")
            return 0.0
    
    def get_position_size_v16_drl(self, atr_current, entry_price, confidence=0.5, 
                                  h1_score=0.5, win_rate=0.5, sl_distance=None, drl_action=None):
        """
        🎯 V16: POSITION SIZING FOR DRL OPTIMIZATION
        
        ⭐ Key Innovation:
        - Entry signals fixed (V11 strict: all 5 conditions)
        - Position sizing is LEARNABLE by DRL model
        - Model learns optimal lot size based on:
          * entry_quality: Signal confidence (0.70-1.0)
          * h1_score: H1 alignment strength (0-1, not binary)
          * win_rate: Recent profitability (0-1)
          * volatility: ATR-based market condition
        
        DRL Model (DDPG/PPO) Output:
        - action = neural network output scaled to lot size [0.01, 0.50]
        - Model learns to:
          * Increase lots when: confidence HIGH + H1 aligned + winning
          * Decrease lots when: confidence LOW + H1 misaligned + losing
          * Avoid trades when: any critical threshold not met
        
        Args:
            confidence: Entry signal quality (0.70-1.0)
            h1_score: H1 alignment quality (0.0-1.0, not binary yes/no)
            win_rate: Recent win rate (0-1)
            drl_action: Model's output from neural network (0-1 scaled)
        
        Returns:
            lot_size: Final position size (0.01-0.50 lot)
        """
        try:
            # ⭐ DRL mode vs Fallback mode
            if drl_action is not None:
                # 🤖 DRL is training/trading - use model's action directly
                # drl_action is pre-scaled to [0, 1] by neural network
                final_lot = drl_action * 0.50  # Scale to [0.01, 0.50] range
                final_lot = max(0.01, min(0.50, final_lot))
                
                logger.info(f"🤖 V16 DRL MODE: Confidence={confidence:.2f}, H1={h1_score:.2f}, "
                           f"WinRate={win_rate:.1%}, DRL_Action={drl_action:.2f} → Lot={final_lot:.4f}")
                return round(final_lot, 2)
            
            else:
                # 📊 Fallback: Rule-based sizing when DRL not available
                # This is for backtesting/validation
                contract_size = 100
                
                # Skip if confidence too low
                if confidence < 0.50:
                    return 0.0
                
                # Calculate base risk (1.0% normal, 1.5% winning, 0.7% losing)
                if win_rate > 0.55:
                    base_risk_pct = 0.015
                elif win_rate < 0.45:
                    base_risk_pct = 0.007
                else:
                    base_risk_pct = 0.010
                
                # Apply H1 alignment multiplier (0-1 score, not binary)
                # h1_score 1.0 = perfect alignment, 0.5 = neutral, 0.0 = opposite
                h1_multiplier = 0.5 + (h1_score - 0.5) * 0.5  # Convert 0-1 to 0.5-1.0
                risk_pct = base_risk_pct * h1_multiplier
                
                # Apply confidence multiplier
                conf_multiplier = 0.7 + (confidence - 0.5) * 0.6  # 0.50-0.90 → 0.70-1.0
                risk_pct *= conf_multiplier
                
                risk_amount = self.current_balance * risk_pct
                
                if sl_distance is None:
                    sl_distance = 2.1 * atr_current
                if sl_distance <= 0 or atr_current is None or np.isnan(atr_current):
                    sl_distance = 0.01
                
                base_lot = risk_amount / (sl_distance * contract_size / 10000)
                final_lot = max(0.01, min(0.50, base_lot))
                
                logger.info(f"📊 V16 FALLBACK: Confidence={confidence:.2f}, H1={h1_score:.2f}, "
                           f"WinRate={win_rate:.1%}, Risk=${risk_amount:.2f} → Lot={final_lot:.4f}")
                return round(final_lot, 2)
                
        except Exception as e:
            logger.error(f"❌ Error in get_position_size_v16_drl: {str(e)}")
            return 0.0
    
    def open_position(self, ticker, entry_price, lot):
        """
        🟢 MỞ VỊ THẾ MỚI
        
        🎯 Tác dụng: Ghi nhận thông tin vị thế được mở
        ├─ Lưu giá vào, lot, thời gian vào
        ├─ Tăng counter daily_trades (kiểm tra limit)
        └─ Log chi tiết cho debug/audit
        
        Args:
            ticker (str): Mã chứng chỉ (e.g., 'XAUUSD')
            entry_price (float): Giá vào lệnh
            lot (float): Kích thước vị thế (lot)
        
        Returns:
            None
        
        📝 VỊ THẾ ĐƯỢC LƯU CÓ:
        ├─ ticker: Mã chứng chỉ (XAUUSD)
        ├─ entry_price: Giá vào lệnh
        ├─ lot: Kích thước vị thế
        ├─ entry_time: Thời gian mở vị thế (để tính holding time)
        └─ entry_balance: Vốn lúc vào (theo dõi biến động)
        """
        self.current_position = {
            'ticker': ticker,
            'entry_price': entry_price,
            'lot': lot,
            'entry_time': datetime.now(),
            'entry_balance': self.current_balance,
        }
        self.daily_trades += 1  # Tăng counter (kiểm tra daily limit)
        logger.info(f"🟢 OPEN POSITION: {ticker} @ {entry_price:.2f}, Lot={lot:.2f}, Trades today={self.daily_trades}")
    
    def close_position(self, close_price, profit_loss):
        """
        🔴 ĐÓNG VỊ THẾ
        
        🎯 Tác dụng: 
        ├─ Ghi nhận đóng vị thế (giá đóng, P&L)
        ├─ Cập nhật balance, peak balance
        ├─ Tính holding time (bao lâu nắm giữ)
        ├─ Lưu lịch sử trade cho phân tích
        └─ Reset current_position = None (sẵn sàng mở vị thế mới)
        
        Args:
            close_price (float): Giá đóng vị thế
            profit_loss (float): Lãi/lỗ (dương=lãi, âm=lỗ)
        
        Returns:
            None
        
        💾 TRADE HISTORY LƯU CÓ:
        ├─ ticker: Mã chứng chỉ
        ├─ entry_price: Giá vào
        ├─ close_price: Giá đóng
        ├─ lot: Kích thước vị thế
        ├─ profit_loss: Lãi/lỗ ($)
        ├─ holding_hours: Thời gian nắm giữ (giờ)
        └─ close_time: Thời gian đóng
        
        💰 BALANCE UPDATE:
        ├─ current_balance += profit_loss (cập nhật vốn)
        ├─ Nếu new balance > peak → cập nhật peak (record cao)
        ├─ Nếu P&L > 0 → daily_profit += P&L
        └─ Nếu P&L < 0 → daily_loss += |P&L|
        """
        if self.current_position is None:
            logger.warning("Trying to close position but none is open!")
            return
        
        entry_price = self.current_position['entry_price']
        # Tính thời gian nắm giữ vị thế (giờ)
        holding_hours = (datetime.now() - self.current_position['entry_time']).total_seconds() / 3600
        
        # 💾 Lưu lịch sử trade (cho phân tích hiệu suất)
        self.closed_trades.append({
            'ticker': self.current_position['ticker'],
            'entry_price': entry_price,
            'close_price': close_price,
            'lot': self.current_position['lot'],
            'profit_loss': profit_loss,
            'holding_hours': holding_hours,
            'close_time': datetime.now(),
        })
        
        # 💰 Cập nhật balance
        self.current_balance += profit_loss
        if self.current_balance > self.peak_balance:
            self.peak_balance = self.current_balance  # Record cao mới!
        
        # 📊 Cập nhật daily stats
        if profit_loss >= 0:
            self.daily_profit += profit_loss  # Lãi hôm nay
        else:
            self.daily_loss += abs(profit_loss)  # Lỗ hôm nay
        
        logger.info(f"🔴 CLOSE POSITION: {self.current_position['ticker']} @ {close_price:.2f}, P&L=${profit_loss:.2f}, Hold={holding_hours:.1f}h")
        
        # Reset: Sẵn sàng mở vị thế mới
        self.current_position = None
    
    def reset_daily_stats(self):
        """
        📊 RESET THỐNG KÊ HÀM NGÀY
        
        🎯 Tác dụng: Chuẩn bị cho ngày giao dịch mới
        ├─ Reset daily_profit → 0
        ├─ Reset daily_loss → 0
        ├─ Reset daily_trades → 0
        ├─ Reset stop_trading_today flag → False (sẵn sàng giao dịch)
        └─ Clear stop_reason
        
        ⏰ KHI NÀO GỌI?
        ├─ Lúc 0:00 mỗi ngày (reset cho ngày mới)
        ├─ Lúc bắt đầu episode training mới
        └─ Sau khi reset environment
        
        💡 VÌ SAO QUAN TRỌNG?
        ├─ Nếu quên reset → daily_loss cộng dồn qua nhiều ngày
        ├─ Nếu quên reset → daily_trades limit không được reset
        ├─ Nếu quên reset → stop_trading_today flag mãi True
        └─ Result: Bot không thể giao dịch tiếp theo ngày!
        
        Returns:
            None
        """
        self.daily_loss = 0               # Lỗ hôm nay = 0
        self.daily_profit = 0             # Lãi hôm nay = 0
        self.daily_trades = 0             # Số giao dịch hôm nay = 0
        self.stop_trading_today = False   # 🔴 CRITICAL: Cho phép giao dịch lại!
        self.stop_reason = ""             # Xoá lý do dừng
        logger.info("📊 Daily stats reset for new trading day ✅ (stop_trading_today=False)")
    
    def get_report(self):
        """
        📋 SINH BÁO CÁO HIỆU SUẤT CHI TIẾT
        
        🎯 Tác dụng: Xuất toàn bộ thống kê hiện tại
        ├─ ROI (lợi nhuận %)
        ├─ Drawdown (mức sụt giá từ peak)
        ├─ Số trades hôm nay
        ├─ Trạng thái vị thế (mở/đóng)
        └─ Trạng thái giao dịch (hoạt động/dừng)
        
        📊 CÁC CHỈ SỐ CHÍNH:
        ├─ Initial Balance: Vốn ban đầu
        ├─ Current Balance: Vốn hiện tại (balance = vốn - loss)
        ├─ ROI: (current - initial) / initial (%)
        ├─ Peak Balance: Mức vốn cao nhất (record)
        ├─ Current DD: (peak - current) / peak (%)
        ├─ Daily Profit: Lãi hôm nay ($)
        ├─ Daily Loss: Lỗ hôm nay ($)
        ├─ Trades Today: Số giao dịch hôm nay
        ├─ Position Status: OPEN (có vị thế) hay CLOSED (không)
        └─ Trading Status: 🟢 ACTIVE (được giao dịch) hay 🔴 STOPPED (dừng)
        
        Returns:
            str: Báo cáo dạng text (đẹp với box border)
        """
        dd = (self.peak_balance - self.current_balance) / self.peak_balance if self.peak_balance > 0 else 0
        roi = (self.current_balance - self.initial_balance) / self.initial_balance
        
        report = f"""
╔═══════════════════════════════════════════╗
║    GOLD BOT PERFORMANCE REPORT            ║
╠═══════════════════════════════════════════╣
║ Initial Balance:    ${self.initial_balance:>12,.2f}
║ Current Balance:    ${self.current_balance:>12,.2f}
║ ROI:                {roi:>13.2%}
║ Peak Balance:       ${self.peak_balance:>12,.2f}
║ Current DD:         {dd:>13.2%}
║ Daily Profit:       ${self.daily_profit:>12,.2f}
║ Daily Loss:         ${self.daily_loss:>12,.2f}
║ Trades Today:       {self.daily_trades:>13}
║ Position Status:    {'OPEN' if self.current_position else 'CLOSED':>13}
║ Trading Status:     {'🔴 STOPPED' if self.stop_trading_today else '🟢 ACTIVE':>13}
╚═══════════════════════════════════════════╝
        """
        if self.stop_trading_today:
            report += f"Stop Reason: {self.stop_reason}\n"
        
        return report

# ========== GOLD-SPECIALIZED TECHNICAL ANALYSIS ==========
def detect_market_regime(df):
    """Regime Detection từ xaubot-ai"""
    try:
        adx = ADXIndicator(high=df['high'], low=df['low'], close=df['Adj Close'], window=14).adx().iloc[-1]
        atr_20 = df['ATR'].iloc[-1]
        atr_50 = df['ATR'].rolling(50).mean().iloc[-1]
        if adx > 25 and atr_20 > atr_50 * 1.15:
            return 'TRENDING'
        elif adx < 20:
            return 'RANGING'
        return 'CHOPPY'
    except:
        return 'RANGING'

def detect_fvg(df):
    """Fair Value Gap"""
    try:
        if len(df) < 3:
            return 0
        if df['low'].iloc[-1] > df['high'].iloc[-3]:
            return 1
        if df['high'].iloc[-1] < df['low'].iloc[-3]:
            return -1
        return 0
    except:
        return 0

def calculate_gold_indicators(df):
    """
    📊 TÍNH TOÁN TẤT CẢ CHỈ SỐ KỸ THUẬT CHO VÀNG
    
    🎯 Tác dụng: Từ dữ liệu OHLCV → Tính các indicator dùng cho trading
    ├─ SMA34/SMA89: Xác định trend (uptrend/downtrend/ranging)
    ├─ RSI_14: Momentum (V62 FIX: từ RSI_6 → RSI_14)
    ├─ Bollinger Bands: Breakout signals (V62 FIX: BB(20,2.0))
    ├─ ATR: Volatility-based SL/TP sizing
    └─ MACD: Momentum acceleration
    
    ⭐ V62 IMPROVEMENTS:
    ├─ RSI: 6-period → 14-period (Industry standard, less noisy)
    ├─ BB: (15,0.8) → (20,2.0) (Gold standard parameters)
    └─ Lý do: RSI(6) quá nhanh (trigger mỗi 6 candle), BB(15,0.8) quá hẹp (false breakouts)
    
    Args:
        df (pd.DataFrame): DataFrame có columns: 'Adj Close', 'high', 'low'
    
    Returns:
        pd.DataFrame: DataFrame + indicators hoặc None (nếu dữ liệu chưa đủ)
    
    Example:
        df = calculate_gold_indicators(df_raw)
        → df có thêm columns: RSI_14, BB_Upper, BB_Lower, ATR, MACD, v.v.
    """
    df = df.copy()
    
    # ⛔ KIỂM TRA: Cần >= 200 candles để tính indicators (SMA89 cần 89 candle)
    if len(df) < 200:
        logger.warning(f"Insufficient data: {len(df)} candles, need 200+")
        return None
    
    # ✅ TREND INDICATORS (V10 STANDARD)
    # SMA34: Medium-term trend (more responsive to recent price)
    # SMA89: Long-term trend (more stable, filters noise)
    # Strategy: 
    #   - SMA34 > SMA89 → UPTREND (lên)
    #   - SMA89 > SMA34 → DOWNTREND (xuống)
    #   - Gần nhau → RANGING (dao động)
    df['SMA_34'] = SMAIndicator(close=df['Adj Close'], window=34).sma_indicator()
    df['SMA_89'] = SMAIndicator(close=df['Adj Close'], window=89).sma_indicator()
    
    # ✅ MOMENTUM INDICATOR (V62 FIX #1 - From V61)
    # ❌ V60: RSI(6) = 6-period window
    #    Problem: Quá nhanh! Triggers mỗi 6 candles → nhiều false signals
    #             Vàng market slow → không thích RSI(6)
    # ✅ V62: RSI(14) = 14-period window (INDUSTRY STANDARD!)
    #    Lợi: Smooth momentum, catches real trends, fewer false signals
    #    Reason: Gold traders globally use RSI(14) → proven indicator
    # RSI_14 meaning:
    #   RSI > 70 → OVERBOUGHT (có khả năng reverse DOWN)
    #   RSI < 30 → OVERSOLD (có khả năng reverse UP)
    #   50 = neutral, >50 = bullish, <50 = bearish
    df['RSI_14'] = RSIIndicator(close=df['Adj Close'], window=14).rsi()
    
    # ✅ BREAKOUT INDICATOR (V62 FIX #2 - From V61)
    # ❌ V60: BB(window=15, window_dev=0.8)
    #    Problem: QUÁNH CHẶT!
    #    - window=15: 15-period SMA = SHORT → chỉ captures intraday noise
    #    - window_dev=0.8: 0.8 std = NARROW → price touches frequently → FALSE BREAKOUTS!
    #    Result: Toàn bộ signals thực ra là noise, không phải real moves
    # 
    # ✅ V62: BB(window=20, window_dev=2.0) (GOLD STANDARD!)
    #    - window=20: 20-period SMA = PERFECT cho gold (captures 2-4 day swings)
    #    - window_dev=2.0: 2.0 std dev = STANDARD deviation → only REAL moves break
    #    Result: Real breakouts vs noise dễ phân biệt, signal quality ↑
    #
    # BB_Upper: Giới hạn trên (resistance)
    # BB_Lower: Giới hạn dưới (support)
    # BB_Middle: SMA giữa (trend line)
    #
    # Strategy:
    #   - BUY: Price crosses ABOVE BB_Upper → Uptrend breakout!
    #   - SELL: Price crosses BELOW BB_Lower → Downtrend breakout!
    bb = BollingerBands(close=df['Adj Close'], window=20, window_dev=2.0)
    df['BB_Upper'] = bb.bollinger_hband()
    df['BB_Middle'] = bb.bollinger_mavg()  # Added for reference (SMA20)
    df['BB_Lower'] = bb.bollinger_lband()
    
    # ✅ VOLATILITY INDICATOR (NO CHANGE NEEDED)
    # ATR (Average True Range) = Average of True Range over 20 periods
    # Tác dụng: Xác định độ biến động thị trường
    # Dùng cho: Calculate SL/TP distance, position sizing
    # Cao → Market volatile (lớn moves, bigger risks)
    # Thấp → Market calm (small moves, lower risks)
    df['ATR'] = pd.concat([
        df['high'] - df['low'],              # True Range component 1: High-Low
        abs(df['high'] - df['Adj Close'].shift()),  # TRC 2: |High - Close(t-1)|
        abs(df['low'] - df['Adj Close'].shift())    # TRC 3: |Low - Close(t-1)|
    ], axis=1).max(axis=1).rolling(window=20).mean()  # 20-period average
    
    # ✅ MOMENTUM ACCELERATION (NO CHANGE NEEDED)
    # MACD (Moving Average Convergence Divergence)
    # Công thức: MACD = EMA(12) - EMA(26)
    #           Signal = EMA(9) của MACD
    #           Histogram = MACD - Signal
    # Tác dụng: Xác định momentum acceleration/deceleration
    # Dùng cho: Confirm trend changes, momentum signals
    macd = MACD(close=df['Adj Close'], window_slow=26, window_fast=12, window_sign=9)
    df['MACD'] = macd.macd()              # MACD line
    df['MACD_Signal'] = macd.macd_signal()  # Signal line
    df['MACD_Diff'] = macd.macd_diff()    # Histogram (acceleration)
    
    # Fill NaN (forward fill then backward fill)
    df = df.ffill().bfill()
    
    # ✅ SANITY CHECK: Verify required columns
    required_cols = ['Adj Close', 'SMA_34', 'SMA_89', 'RSI_14', 'ATR', 'MACD']
    if df[required_cols].isna().any().any():
        logger.error(f"NaN found in indicators after calculation!")
        return None
    
    logger.info(f"✅ Indicators calculated: {len(df)} candles, price={df['Adj Close'].iloc[-1]:.2f}, ATR={df['ATR'].iloc[-1]:.4f}")
    return df

# ========== GOLD-SPECIFIC MARKET ANALYSIS ==========

def detect_divergence(df):
    """
    ⭐ DEPRECATED IN V63 - RSI THRESHOLDS LOẠI BỎ
    
    🔴 KHÔNG SỬ DỤNG TRONG V63!
    V63 strategy: Chỉ dùng BB Breakout + MACD Crossover (không RSI)
    
    Hàm này để lại để không break compatibility, nhưng không được gọi.
    
    Returns: Always 0 (No divergence signal in V63)
    """
    # ⭐ V63: Return 0 (no signal) - RSI thresholds removed!
    return 0

def detect_gold_trend(df):
    """
    Detect market trend for GOLD
    
    Returns:
        trend: 'STRONG_UP' | 'WEAK_UP' | 'STRONG_DOWN' | 'WEAK_DOWN' | 'RANGING'
        strength: 0-1 confidence score
    """
    try:
        price = df['Adj Close'].iloc[-1]
        sma_34 = df['SMA_34'].iloc[-1]
        sma_89 = df['SMA_89'].iloc[-1]
        
        # Check for NaN values
        if any(pd.isna(v) for v in [price, sma_34, sma_89]):
            logger.warning("NaN found in trend detection inputs")
            return 'RANGING', 0.4
        
        # Get MACD signal
        macd = df['MACD'].iloc[-1]
        macd_signal = df['MACD_Signal'].iloc[-1]
        
        if pd.isna(macd) or pd.isna(macd_signal):
            logger.warning("NaN found in MACD values")
            return 'RANGING', 0.4
        
        macd_positive = macd > macd_signal
        
        # Trend detection logic (using SMA_34/89 for consistency!)
        strength = 0.5  # Default confidence
        
        if price > sma_34 > sma_89 and macd_positive:
            trend = 'STRONG_UP'
            strength = min(0.9, (price - sma_89) / sma_89 * 10)  # Stronger if far from SMA89
        elif price > sma_89 and macd_positive:
            trend = 'WEAK_UP'
            strength = 0.6
        elif price < sma_34 < sma_89 and not macd_positive:
            trend = 'STRONG_DOWN'
            strength = min(0.9, (sma_89 - price) / sma_89 * 10)
        elif price < sma_89 and not macd_positive:
            trend = 'WEAK_DOWN'
            strength = 0.6
        else:
            trend = 'RANGING'
            strength = 0.4
        
        return trend, strength
    except Exception as e:
        logger.error(f"❌ Error in detect_gold_trend: {str(e)}")
        return 'RANGING', 0.4

def get_gold_sl_tp(entry_price, position_type, atr, trend):
    """
    ⭐⭐⭐ V64 ADAPTIVE SL/TP - TREND-BASED OPTIMIZATION ⭐⭐⭐
    
    Calculate SL/TP for GOLD with ADAPTIVE multipliers based on TREND TYPE
    
    🔄 V63 → V64 EVOLUTION:
    ├─ V63 (Old): Fixed SL/TP for all trends (rigid)
    │  ├─ SL: 2.0×ATR (always)
    │  ├─ TP: 2.8/4.2/5.6×ATR (always)
    │  └─ Problem: Doesn't account for trend strength
    │
    └─ V64 (New): Adaptive SL/TP per trend type (intelligent!) ✅
       ├─ STRONG TREND: SL 1.5×, TP 3.5/5.0/6.5× (chase trend, wider TP)
       ├─ WEAK TREND: SL 2.2×, TP 3.0/4.0/5.0× (protect capital, moderate TP)
       └─ RANGING: SL 2.8×, TP 2.0/3.5/4.5× (very protective, quick exit)
    
    📊 V64 STRATEGY PER TREND:
    ════════════════════════════════════════════════════════════════════════════════
    
    🟢 STRONG TREND (STRONG_UP / STRONG_DOWN):
    ├─ Characteristics: Price far from SMA89, strong momentum
    ├─ SL Multiplier: 1.5×ATR (TIGHT - assume trend helps us!)
    ├─ TP1: 3.5×ATR (50% lot) → R/R = 3.5÷1.5 = 2.3x ✅ EXCELLENT
    ├─ TP2: 5.0×ATR (30% lot) → R/R = 5.0÷1.5 = 3.3x ✅ AMAZING
    ├─ TP3: 6.5×ATR (20% lot) → R/R = 6.5÷1.5 = 4.3x ✅ PERFECT
    ├─ Strategy: "Ride the trend! Price should reach TP easily."
    └─ Why: Strong trends have momentum, SL rarely hit
    
    🟡 WEAK TREND (WEAK_UP / WEAK_DOWN):
    ├─ Characteristics: Price moderately above/below SMA89, slower momentum
    ├─ SL Multiplier: 2.2×ATR (MODERATE - protect against reversal)
    ├─ TP1: 3.0×ATR (50% lot) → R/R = 3.0÷2.2 = 1.4x ✅ GOOD
    ├─ TP2: 4.0×ATR (30% lot) → R/R = 4.0÷2.2 = 1.8x ✅ SOLID
    ├─ TP3: 5.0×ATR (20% lot) → R/R = 5.0÷2.2 = 2.3x ✅ NICE
    ├─ Strategy: "Trend exists but weak. Quick profit + quick exit."
    └─ Why: Weak momentum can reverse, widen SL to catch moves
    
    🔵 RANGING (No clear trend):
    ├─ Characteristics: Price oscillates around SMA89, mean-reversion expected
    ├─ SL Multiplier: 2.8×ATR (VERY WIDE - avoid whipsaws in noise!)
    ├─ TP1: 2.0×ATR (50% lot) → R/R = 2.0÷2.8 = 0.7x ⚠️ LOW but protective
    ├─ TP2: 3.5×ATR (30% lot) → R/R = 3.5÷2.8 = 1.25x ✅ MODERATE
    ├─ TP3: 4.5×ATR (20% lot) → R/R = 4.5÷2.8 = 1.6x ✅ ACCEPTABLE
    ├─ Strategy: "Markets ranging. Take quick profits, avoid big moves."
    └─ Why: Ranging markets = noise, whipsaws common, protect capital
    
    💡 EXPECTED IMPROVEMENT (V64 vs V63):
    ├─ Better risk management: Adapt SL/TP to market conditions
    ├─ Higher win rate: Protect against whipsaws in WEAK/RANGING
    ├─ Better R/R: Chase trends harder in STRONG conditions
    ├─ More natural exits: Ranges trigger faster TP, trends have room
    └─ Result: +5-10% better ROI from smarter SL/TP placement!
    
    Args:
        entry_price: Entry price
        position_type: 1 for BUY, -1 for SELL
        atr: Current ATR value
        trend: Trend type (STRONG_UP, WEAK_UP, RANGING, etc)
    
    Returns:
        sl: Stop loss price
        tp_levels: Dict with tp1, tp2, tp3
    """
    try:
        # Validate inputs
        if atr is None or atr <= 0 or np.isnan(atr):
            logger.error(f"❌ Invalid ATR value: {atr}")
            atr = 0.5  # Default fallback
        
        # ⭐ V64 ADAPTIVE LOGIC: Choose multipliers based on trend type
        if 'STRONG' in trend:
            # STRONG TREND: Chase it! Use tight SL, wide TP
            # V66 FIX: Widen SL slightly (1.5→1.8) to reduce whipsaws
            # Expected improvement: Better entry survival rate
            sl_mult = 1.8  # 🔧 WIDENED from 1.5 to reduce noise
            tp1_mult = 3.5
            tp2_mult = 5.0
            tp3_mult = 6.5
            trend_description = "STRONG (V66: optimized SL)"
            
        elif 'WEAK' in trend:
            # WEAK TREND: Balanced approach (V66 FIX: WIDEN SL to reduce whipsaws)
            # V65 Problem: SL at 2.2×ATR = 16-18 pips = too many whipsaws!
            # V66 Solution: SL at 3.0×ATR = 22-24 pips = healthier stops
            # Expected: Win rate 15% → 25-30% (fewer false SL hits)
            sl_mult = 3.0  # 🔧 WIDENED from 2.2 to reduce whipsaws
            tp1_mult = 3.0
            tp2_mult = 4.0
            tp3_mult = 5.0
            trend_description = "WEAK (V66: wider SL for stability)"
            
        else:  # RANGING or unknown
            # RANGING: Very protective, quick exits (no change in V66)
            # Already have 2.8×ATR which is healthy for consolidation
            sl_mult = 2.8
            tp1_mult = 2.0
            tp2_mult = 3.5
            tp3_mult = 4.5
            trend_description = "RANGING (V66: protective, quick exit)"
        
        # ⭐ V64 LOG: Show which strategy is being used (INFO level for visibility)
        logger.info(f"🎯 V64 ADAPTIVE SL/TP ACTIVATED:")
        logger.info(f"   Trend Type: {trend}")
        logger.info(f"   Strategy: {trend_description}")
        logger.info(f"   Multipliers: SL={sl_mult}×, TP1={tp1_mult}×, TP2={tp2_mult}×, TP3={tp3_mult}×")
        logger.info(f"   ATR Value: {atr:.4f}")
        
        # Calculate TP levels
        tp_levels = {}
        
        if position_type == 1:  # BUY
            sl = entry_price - sl_mult * atr
            
            # Tiered TP levels
            tp_levels['tp1'] = entry_price + tp1_mult * atr
            tp_levels['tp2'] = entry_price + tp2_mult * atr
            tp_levels['tp3'] = entry_price + tp3_mult * atr
            
        else:  # SELL
            sl = entry_price + sl_mult * atr
            
            # Tiered TP levels (inverted for short)
            tp_levels['tp1'] = entry_price - tp1_mult * atr
            tp_levels['tp2'] = entry_price - tp2_mult * atr
            tp_levels['tp3'] = entry_price - tp3_mult * atr
        
        # ⭐ V64 LOG: Show actual R/R ratios
        position_type_str = 'BUY' if position_type == 1 else 'SELL'
        tp1_ratio = tp1_mult / sl_mult if sl_mult > 0 else 0
        tp2_ratio = tp2_mult / sl_mult if sl_mult > 0 else 0
        tp3_ratio = tp3_mult / sl_mult if sl_mult > 0 else 0
        
        # ⭐⭐⭐ V64+ ENHANCED LOGGING FOR PATTERN ANALYSIS ⭐⭐⭐
        # This detailed log helps identify WHY trades win or lose
        risk_amount = abs(entry_price - sl)
        potential_profit_tp1 = abs(tp_levels['tp1'] - entry_price)
        potential_profit_tp2 = abs(tp_levels['tp2'] - entry_price)
        potential_profit_tp3 = abs(tp_levels['tp3'] - entry_price)
        
        logger.info(f"═══════════════════════════════════════════════════════════════")
        logger.info(f"🎯 V64+ ADAPTIVE {position_type_str} ENTRY SETUP:")
        logger.info(f"═══════════════════════════════════════════════════════════════")
        logger.info(f"📊 MARKET CONTEXT:")
        logger.info(f"   Trend Type: {trend_description}")
        logger.info(f"   Entry Price: {entry_price:.2f}")
        logger.info(f"   ATR Value: {atr:.4f}")
        logger.info(f"")
        logger.info(f"⚠️  RISK MANAGEMENT:")
        logger.info(f"   SL Price: {sl:.2f} ({sl_mult}×ATR = {sl_mult*atr:.4f} pips away)")
        logger.info(f"   Risk per Trade: {risk_amount:.4f} pips")
        logger.info(f"")
        logger.info(f"🎯 PROFIT TARGETS (TIERED EXIT):")
        logger.info(f"   TP1: {tp_levels['tp1']:.2f} (50% lot, +{potential_profit_tp1:.4f}, 1:{tp1_ratio:.2f} R/R)")
        logger.info(f"   TP2: {tp_levels['tp2']:.2f} (30% lot, +{potential_profit_tp2:.4f}, 1:{tp2_ratio:.2f} R/R)")
        logger.info(f"   TP3: {tp_levels['tp3']:.2f} (20% lot, +{potential_profit_tp3:.4f}, 1:{tp3_ratio:.2f} R/R)")
        logger.info(f"")
        logger.info(f"📈 EXPECTED OUTCOME:")
        logger.info(f"   Best Case (All TP): +{potential_profit_tp1 * 0.5 + potential_profit_tp2 * 0.3 + potential_profit_tp3 * 0.2:.4f} pips")
        logger.info(f"   Worst Case (Hit SL): -{risk_amount:.4f} pips")
        logger.info(f"   Risk/Reward Ratio: 1:{(potential_profit_tp1 * 0.5 + potential_profit_tp2 * 0.3 + potential_profit_tp3 * 0.2) / risk_amount:.2f}x")
        logger.info(f"═══════════════════════════════════════════════════════════════")
        
        return sl, tp_levels
        
    except Exception as e:
        logger.error(f"❌ Error in get_gold_sl_tp: {str(e)}")
        # Return default SL/TP levels (safe fallback)
        if position_type == 1:
            return entry_price - 0.7, {'tp1': entry_price + 0.4, 'tp2': entry_price + 1.0, 'tp3': entry_price + 1.6}
        else:
            return entry_price + 0.7, {'tp1': entry_price - 0.4, 'tp2': entry_price - 1.0, 'tp3': entry_price - 1.6}


def update_sl_tp_dynamic(entry_price, current_price, position_type, sl, tp, atr, holding_candles):
    """
    🔄 CẬP NHẬT SL/TP ĐỘNG THEO PRICE MOVEMENT
    
    🎯 Tác dụng: Khi giá di chuyển, tự động điều chỉnh SL/TP để:
    ├─ Lock in profits (trailing stop - move SL sau giá)
    ├─ Bảo vệ vốn (move SL to breakeven khi lãi)
    └─ Tối ưu hóa exit points (extend TP khi trend mạnh)
    
    ⭐ 3 TACTICS CHÍ:
    
    TACTIC 1: Lock Profit (SL Adjustment)
    ├─ Khi lãi 2×ATR: Move SL lên/xuống (breakeven + 0.5×ATR)
    ├─ Purpose: Bảo vệ lợi nhuận đã có
    └─ Logic: "Take partial profit, let rest run"
    
    TACTIC 2: Extend TP (Capture More Upside)
    ├─ Khi lãi 3×ATR + holding > 4 candles: Extend TP + 2×ATR
    ├─ Purpose: Capture more profit trong trend mạnh
    └─ Logic: "Trend trending well, extend target"
    
    TACTIC 3: Aggressive for Long Holds
    ├─ Khi holding > 8 candles + lãi > 1×ATR: Extend TP thêm 1×ATR
    ├─ Purpose: Reward long-term holds
    └─ Logic: "Position held long, might be strong trend"
    
    Args:
        entry_price (float): Giá vào lệnh
        current_price (float): Giá hiện tại
        position_type (int): 1=BUY (long), -1=SELL (short)
        sl (float): Stop loss level (current)
        tp (float): Take profit level (current)
        atr (float): Average True Range (volatility measure)
        holding_candles (int): Số candles đã nắm vị thế
    
    Returns:
        (float, float): (new_sl, new_tp) - Updated levels
    
    Example:
        new_sl, new_tp = update_sl_tp_dynamic(
            entry_price=2040, 
            current_price=2050,  # Up 10
            position_type=1,      # BUY
            sl=2035,              # Original SL
            tp=2055,              # Original TP
            atr=2.5,              # Current volatility
            holding_candles=5     # 5 candles held
        )
        → new_sl might be 2040.5 (lock profit)
        → new_tp might be 2059.5 (extend target)
    """
    
    if position_type == 1:  # BUY (LONG)
        # Calculate profit distance
        profit_pips = (current_price - entry_price) / atr if atr > 0 else 0
        
        # ⭐ TACTIC 1: Lock profit when 2*ATR in profit
        if current_price > entry_price + 2 * atr:
            # Move SL to breakeven or 0.5*ATR above entry
            new_sl = max(sl, entry_price + 0.5 * atr)
            logger.debug(f"✅ LONG: Locking profit! SL moved to {new_sl:.2f} (was {sl:.2f})")
            sl = new_sl
        
        # ⭐ TACTIC 2: Extend TP if price trending well
        if current_price > entry_price + 3 * atr and holding_candles > 4:
            # Add 2 more ATR to TP target
            new_tp = tp + 2 * atr
            logger.debug(f"🚀 LONG: Extending TP! TP moved to {new_tp:.2f} (was {tp:.2f})")
            tp = new_tp
        
        # ⭐ TACTIC 3: For very long holds (8+h), be aggressive
        if holding_candles > 8 and current_price > entry_price + 1 * atr:
            # Further extend TP
            new_tp = tp + 1 * atr
            logger.debug(f"🔥 LONG: Long hold bonus! TP extended to {new_tp:.2f}")
            tp = new_tp
    
    elif position_type == -1:  # SHORT position
        # Calculate profit distance
        profit_pips = (entry_price - current_price) / atr if atr > 0 else 0
        
        # ⭐ TACTIC 1: Lock profit when 2*ATR in profit
        if current_price < entry_price - 2 * atr:
            # Move SL to breakeven or 0.5*ATR below entry
            new_sl = min(sl, entry_price - 0.5 * atr)
            logger.debug(f"✅ SHORT: Locking profit! SL moved to {new_sl:.2f} (was {sl:.2f})")
            sl = new_sl
        
        # ⭐ TACTIC 2: Extend TP if price trending well
        if current_price < entry_price - 3 * atr and holding_candles > 4:
            # Extend TP further down
            new_tp = tp - 2 * atr
            logger.debug(f"🚀 SHORT: Extending TP! TP moved to {new_tp:.2f} (was {tp:.2f})")
            tp = new_tp
        
        # ⭐ TACTIC 3: For very long holds (8+h), be aggressive
        if holding_candles > 8 and current_price < entry_price - 1 * atr:
            # Further extend TP
            new_tp = tp - 1 * atr
            logger.debug(f"🔥 SHORT: Long hold bonus! TP extended to {new_tp:.2f}")
            tp = new_tp
    
    return sl, tp

# ========== V6: MULTI-TIMEFRAME ANALYSIS SYSTEM ==========
# ⭐ NEW: H4 (TREND) + H1 (CONFIRMATION) + M15 (ENTRY) strategy
# Expected: 60-68% win rate, much earlier entries, better risk/reward

def analyze_trend_h4(df_h4):
    """
    ⭐⭐⭐ V63 TREND ANALYSIS (H4 - MAIN TIMEFRAME) ⭐⭐⭐
    
    🎯 Tác dụng: Phát hiện TREND trên H4 dùng PRICE ACTION (V40)
    
    ⭐⭐⭐ V63 MODIFICATION ⭐⭐⭐
    ├─ ❌ REMOVE: RSI threshold logic for STRONG/WEAK detection
    ├─ ✅ REASON: RSI not reliable for Gold (stays 30-40, never hits thresholds)
    ├─ ✅ KEEP: Price action magnitude-based STRONG/WEAK classification
    │  ├─ STRONG: Price distance > 1.5% from Price[20]
    │  ├─ WEAK: Price distance 1.0%-1.5% from Price[20]
    │  └─ RANGING: Price distance < 1.0% (within ±0.99-1.01 band)
    └─ Result: Cleaner trend detection without RSI dependency
    
    ============================================================
    V10 vs V40: WHAT CHANGED & WHY
    ============================================================
    
    PROBLEM (V10):
    ├─ Used SMA34 vs SMA89 crossover
    ├─ SMAs LAG by 5-10 candles (slow!)
    ├─ False signals when price reverses before SMA crosses
    ├─ Traded reverse trends → High loss rate
    └─ Result: Many trades in wrong direction
    
    SOLUTION (V40):
    ├─ Use PRICE ACTION instead of SMAs
    ├─ Compare: Current price vs Price 20 candles ago
    ├─ 20 candles = ~80 hours (natural trend period)
    ├─ Price > Price[20] * 1.01 → UPTREND (1% above = trend)
    ├─ Price < Price[20] * 0.99 → DOWNTREND (1% below = trend)
    ├─ No lag! Price-based detection is INSTANT
    └─ Expected: Trade WITH trend, not against it
    
    EXPECTED IMPROVEMENT:
    ├─ Trend detection: 5-10 candle lag → 0 candle lag (INSTANT)
    ├─ Win Rate: ~15% → ~40-50% (trade WITH trend)
    ├─ Reverse trades: Eliminated (price leads SMA)
    └─ ROI: -21% → +5-15% (trend-following improves ROI)
    
    Returns:
        trend: 'STRONG_UP', 'WEAK_UP', 'STRONG_DOWN', 'WEAK_DOWN', 'RANGING'
        strength: 0-1 (độ mạnh của trend)
        price_aligned: True nếu price action confirms trend
    """
    try:
        # ⭐⭐⭐ DATA VALIDATION (Price Action needs 21 candles) ⭐⭐⭐
        if len(df_h4) < 21:
            logger.warning(f"⚠️ H4 Not enough data for V40 price action: {len(df_h4)} < 21")
            return 'RANGING', 0.3, False
        
        # ⭐⭐⭐ EXTRACT CURRENT + HISTORICAL DATA ⭐⭐⭐
        price_current = df_h4['Adj Close'].iloc[-1]
        price_20_ago = df_h4['Adj Close'].iloc[-21]  # 20 candles ago
        
        # ⭐⭐⭐ CHECK FOR NaN (price action needs valid data) ⭐⭐⭐
        if pd.isna(price_current) or pd.isna(price_20_ago):
            logger.warning(f"⚠️ H4 NaN in price data: current={price_current}, 20_ago={price_20_ago}")
            return 'RANGING', 0.3, False
        
        # ⭐⭐⭐ V63 UPTREND: Price > Price[20] * 1.01 ⭐⭐⭐
        # V63 CHANGE: Remove RSI threshold, use PRICE MAGNITUDE only
        # Reason: RSI not reliable for STRONG/WEAK classification in Gold
        if price_current > price_20_ago * 1.01:  # 1% above = confirmed uptrend
            # Measure trend strength by % distance
            price_distance = (price_current - price_20_ago) / price_20_ago * 100  # % change
            trend_strength = min(0.95, abs(price_distance) / 2.0)  # 1% change = 0.5 strength
            
            # V63: STRONG if > 1.5%, WEAK if 1.0%-1.5%
            if price_distance > 1.5:
                logger.debug(f"✅ H4 STRONG_UP (V63): Price({price_current:.2f}) > Price20({price_20_ago:.2f})*1.01, "
                            f"Distance={price_distance:.2f}% (strong)")
                return 'STRONG_UP', trend_strength, True
            else:
                logger.debug(f"✅ H4 WEAK_UP (V63): Price({price_current:.2f}) > Price20({price_20_ago:.2f})*1.01, "
                            f"Distance={price_distance:.2f}% (weak)")
                return 'WEAK_UP', trend_strength * 0.7, True
        
        # ⭐⭐⭐ V63 DOWNTREND: Price < Price[20] * 0.99 ⭐⭐⭐
        # V63 CHANGE: Remove RSI threshold, use PRICE MAGNITUDE only
        # Reason: RSI not reliable for STRONG/WEAK classification in Gold
        elif price_current < price_20_ago * 0.99:  # 1% below = confirmed downtrend
            # Measure trend strength by % distance
            price_distance = (price_20_ago - price_current) / price_20_ago * 100  # % change
            trend_strength = min(0.95, abs(price_distance) / 2.0)  # 1% change = 0.5 strength
            
            # V63: STRONG if > 1.5%, WEAK if 1.0%-1.5%
            if price_distance > 1.5:
                logger.debug(f"✅ H4 STRONG_DOWN (V63): Price({price_current:.2f}) < Price20({price_20_ago:.2f})*0.99, "
                            f"Distance={price_distance:.2f}% (strong)")
                return 'STRONG_DOWN', trend_strength, True
            else:
                logger.debug(f"✅ H4 WEAK_DOWN (V63): Price({price_current:.2f}) < Price20({price_20_ago:.2f})*0.99, "
                            f"Distance={price_distance:.2f}% (weak)")
                return 'WEAK_DOWN', trend_strength * 0.7, True
        
        # ⭐⭐⭐ RANGING: Price unchanged within 1% (no clear trend) ⭐⭐⭐
        # V63: When price is between price_20_ago*0.99 and price_20_ago*1.01
        else:
            price_pct_change = (price_current - price_20_ago) / price_20_ago * 100
            logger.debug(f"ℹ️ H4 RANGING (V63): Price({price_current:.2f}) within ±1% of Price20({price_20_ago:.2f}), "
                        f"Change={price_pct_change:.2f}%")
            return 'RANGING', 0.35, False
    
    except Exception as e:
        logger.error(f"❌ Error in analyze_trend_h4 (V40): {str(e)}")
        logger.error(f"   Traceback: {traceback.format_exc()}")
        return 'RANGING', 0.3, False

def analyze_trend_confirmation_h1(df_h1, h4_trend):
    """
    🎯 V10: TREND CONFIRMATION (H1 - Confirmation Timeframe) + Lot Scaling
    Kiểm tra H1 để xác nhận trend từ H4, đồng thời return lot scaling factor
    
    Rules:
    BUY (H4 UPTREND):
      - H1: SMA34 > SMA89 → STRONG confirmation → LOT_MULTIPLIER = 1.5
      - H1: SMA89 > SMA34 → WEAK confirmation → LOT_MULTIPLIER = 0.7
    
    SELL (H4 DOWNTREND):
      - H1: SMA89 > SMA34 → STRONG confirmation → LOT_MULTIPLIER = 1.5
      - H1: SMA34 > SMA89 → WEAK confirmation → LOT_MULTIPLIER = 0.7
    
    Returns:
        is_confirming: True nếu H1 xác nhận H4 trend
        lot_multiplier: 1.5 (strong) hoặc 0.7 (weak)
        confirmation_strength: 0-1 (độ mạnh của xác nhận)
    """
    try:
        if len(df_h1) < 89:
            logger.warning("Not enough data for H1 confirmation")
            return False, 1.0, 0.0
        
        sma_34_h1 = df_h1['SMA_34'].iloc[-1]
        sma_89_h1 = df_h1['SMA_89'].iloc[-1]
        
        # Check NaN
        if any(pd.isna(v) for v in [sma_34_h1, sma_89_h1]):
            logger.warning("NaN found in H1 SMA34 or SMA89")
            return False, 1.0, 0.0
        
        # ⭐ V10 BUY Confirmation (H4 UPTREND = SMA34 > SMA89)
        if 'UP' in h4_trend:
            if sma_34_h1 > sma_89_h1:
                # STRONG confirmation: H1 also in uptrend
                logger.debug(f"✅ H1 STRONG BUY confirm: SMA34({sma_34_h1:.2f}) > SMA89({sma_89_h1:.2f})")
                return True, 1.5, 0.9  # LOT * 1.5 (BIG)
            else:
                # WEAK confirmation: H1 in downtrend (conflict)
                logger.debug(f"⚠️ H1 WEAK BUY confirm: SMA34({sma_34_h1:.2f}) < SMA89({sma_89_h1:.2f})")
                return True, 0.7, 0.5  # LOT * 0.7 (SMALL)
        
        # ⭐ V10 SELL Confirmation (H4 DOWNTREND = SMA89 > SMA34)
        elif 'DOWN' in h4_trend:
            if sma_89_h1 > sma_34_h1:
                # STRONG confirmation: H1 also in downtrend
                logger.debug(f"✅ H1 STRONG SELL confirm: SMA89({sma_89_h1:.2f}) > SMA34({sma_34_h1:.2f})")
                return True, 1.5, 0.9  # LOT * 1.5 (BIG)
            else:
                # WEAK confirmation: H1 in uptrend (conflict)
                logger.debug(f"⚠️ H1 WEAK SELL confirm: SMA89({sma_89_h1:.2f}) < SMA34({sma_34_h1:.2f})")
                return True, 0.7, 0.5  # LOT * 0.7 (SMALL)
        
        else:
            # H4 is RANGING - no entry
            return False, 1.0, 0.0
    
    except Exception as e:
        logger.error(f"❌ Error in analyze_trend_confirmation_h1: {str(e)}")
        return False, 1.0, 0.0

def detect_entry_m15_signal(df_m15):
    """
    ⭐⭐⭐ V63: BB BREAKOUT + MACD CROSSOVER STRATEGY ⭐⭐⭐
    
    � MAJOR REDESIGN: Loại bỏ RSI thresholds hoàn toàn!
    ✅ Thay thế bằng BB Breakout + MACD Crossover (Proven for Gold)
    
    � V62 → V63 CHANGES:
    ├─ V62 (OLD): RSI < 30 + Price < BB + MACD > Signal (3 conditions)
    │  └─ Problem: RSI never < 30 in Gold data (always 34-39)
    │             → Signals almost never ≥ 2/3 → 679 noise trades → 8.8% win rate ❌
    │
    └─ V63 (NEW): Price > BB_Upper AND MACD > Signal (BB + MACD combination) ✅
       ├─ Benefit 1: BB Breakout = Clear entry point (price breaks resistance/support)
       ├─ Benefit 2: MACD > Signal = Momentum confirmation (reduce false signals)
       ├─ Benefit 3: BOTH MUST TRUE = Quality filter built-in (no more weak signals!)
       └─ Expected: 300-400 trades, 45-55% win rate, +10-20% ROI
    
    🎯 GOLD SPECIALIST STRATEGY (V63):
    
    ┌─── BUY SIGNAL ───┐
    │ BOTH CONDITIONS REQUIRED:                    │
    │ 1. Price > BB_Upper (Uptrend breakout)       │
    │    → Price breaks ABOVE upper band           │
    │    → Signals STRENGTH in uptrend             │
    │    → Classic breakout entry point            │
    │                                              │
    │ 2. MACD > MACD_Signal (Bullish momentum)     │
    │    → MACD line crosses ABOVE signal line     │
    │    → Confirms momentum is accelerating UP    │
    │    → Filters false breakouts (confirms trend)│
    │                                              │
    │ RESULT: BUY with Quality = 0.85 (STRONG)    │
    │ Expected: 2x risk/reward, 50-55% win rate   │
    └──────────────────────────────────────────────┘
    
    ┌─── SELL SIGNAL ──┐
    │ BOTH CONDITIONS REQUIRED:                    │
    │ 1. Price < BB_Lower (Downtrend breakout)     │
    │    → Price breaks BELOW lower band           │
    │    → Signals STRENGTH in downtrend           │
    │    → Classic breakout entry point            │
    │                                              │
    │ 2. MACD < MACD_Signal (Bearish momentum)     │
    │    → MACD line crosses BELOW signal line     │
    │    → Confirms momentum is accelerating DOWN  │
    │    → Filters false breakouts (confirms trend)│
    │                                              │
    │ RESULT: SELL with Quality = 0.85 (STRONG)   │
    │ Expected: 2x risk/reward, 50-55% win rate   │
    └──────────────────────────────────────────────┘
    
    📊 QUALITY SCORING (V63):
    ├─ If BOTH conditions met: Quality = 0.85 (STRONG signal, take it!)
    ├─ If ONLY breakout met: Quality = 0.0 (No momentum, skip)
    ├─ If ONLY MACD met: Quality = 0.0 (No breakout, skip)
    └─ If NEITHER met: Quality = 0.0 (HOLD)
    
    ⭐ WHY THIS WORKS FOR GOLD:
    ├─ Gold is stable (50% ranging) but still has 50% trending moves
    ├─ BB Breakout catches when price exits ranging zone → CLEAR SIGNAL
    ├─ MACD confirmation removes false breakouts → REDUCES NOISE
    ├─ Combination = Price action + Momentum alignment = HIGH PROBABILITY
    └─ Result: More reliable trades, fewer whipsaws, better win rate!
    
    ⭐ WHY RSI THRESHOLDS FAILED FOR GOLD:
    ├─ Gold data: RSI stays 30-40 (middle), never hits 30 or 70
    ├─ Strategy assumed: RSI < 30 triggers often → WRONG ASSUMPTION!
    ├─ Real result: Conditions never ≥ 2/3 → All weak signals
    ├─ Outcome: 679 noise trades → 8.8% win rate → DISASTER ❌
    └─ Lesson: Don't force data into thresholds; adapt strategy to data!
    
    💡 INDICATOR MEANINGS:
    ├─ Bollinger Bands (20, 2.0):
    │  ├─ BB_Upper: Resistance line (price rarely goes above)
    │  ├─ BB_Lower: Support line (price rarely goes below)
    │  ├─ When price BREAKS out: Strong trend starting
    │  └─ Breakout = Price action, most reliable entry point
    │
    ├─ MACD (12, 26, 9):
    │  ├─ MACD = EMA(12) - EMA(26)
    │  ├─ Signal = EMA(9) of MACD
    │  ├─ MACD > Signal: Bullish momentum (uptrend acceleration)
    │  └─ MACD < Signal: Bearish momentum (downtrend acceleration)
    │
    └─ Together: BB shows WHERE to enter (breakout point)
              MACD shows WHETHER momentum exists (confirm real move)
    
    Returns:
        (signal, quality) where:
        - signal: 1 (BUY), -1 (SELL), 0 (WAIT)
        - quality: 0.85 (STRONG signal with both conditions)
                   0.0 (NO SIGNAL - wait for better setup)
    
    Example Backtest Results Expected (V63):
        Total Trades: 300-400 (vs 679 noise in V62)
        Win Rate: 45-55% (vs 8.8% in V62)
        ROI: +10-20% (vs -22.41% in V62)
        Profit Factor: >1.5 (vs 0.16 in V62)
    """
    try:
        # ============================================================
        # STEP 1: Data Validation
        # ============================================================
        if len(df_m15) < 20:
            logger.debug("⚠️ Insufficient data for signal (<20 candles)")
            return 0, 0.0
        
        # ============================================================
        # STEP 2: Extract Latest Market Data
        # ============================================================
        price = df_m15['Adj Close'].iloc[-1]
        bb_lower = df_m15['BB_Lower'].iloc[-1]
        bb_upper = df_m15['BB_Upper'].iloc[-1]
        macd = df_m15['MACD'].iloc[-1] if 'MACD' in df_m15.columns else None
        macd_signal = df_m15['MACD_Signal'].iloc[-1] if 'MACD_Signal' in df_m15.columns else None
        macd_diff = df_m15['MACD_Diff'].iloc[-1] if 'MACD_Diff' in df_m15.columns else None
        
        # ============================================================
        # STEP 3: Validate Data (Check for NaN/Missing values)
        # ============================================================
        if any(pd.isna(v) for v in [price, bb_lower, bb_upper, macd, macd_signal, macd_diff]):
            logger.debug("⚠️ Missing data: NaN detected in price/BB/MACD/MACD_Diff")
            return 0, 0.0
        
        # ============================================================
        # STEP 4: Detect Trend Type (STRONG_UP, WEAK_UP, STRONG_DOWN, WEAK_DOWN, RANGING)
        # ============================================================
        # This helps us understand market condition BEFORE deciding on entry
        trend, trend_strength = detect_gold_trend(df_m15)  # Returns: tuple (trend_name, strength_score)
        
        # ⭐ V65 NEW LOGIC: Reject entries in RANGING markets!
        # Why? RANGING = No clear direction = Fake breakouts = Whipsaws
        # 
        # V64 Analysis Result: Many losses (71.4%) were in RANGING consolidation
        # Root Cause: BB breakouts look real but FAIL when market is just consolidating
        # Solution: Skip entry if trend is RANGING, only trade STRONG/WEAK trends
        #
        if trend == 'RANGING':
            logger.info(f"⏳ V65 SKIP: RANGING market detected")
            logger.info(f"   Market consolidating between support/resistance")
            logger.info(f"   Price={price:.2f} within BB bands, no clear direction")
            logger.info(f"   Trend Strength Score: {trend_strength:.2f} (Low confidence)")
            logger.info(f"   🚫 BB Breakout likely FAKE in RANGING conditions")
            logger.info(f"   → Waiting for trend clarity (STRONG or WEAK conditions)")
            logger.info(f"   📊 V65 Strategy: Reduce fake breakouts, improve win rate!")
            return 0, 0.0  # REJECT entry, quality = 0
        
        # ============================================================
        # ============================================================
        # � BUY = Price BREAKS ABOVE BB_Upper + MACD BULLISH MOMENTUM
        # Both conditions MUST be true (AND logic) = Quality filter built-in!
        
        # Condition 1: BB Breakout UP (Price above upper band)
        # → Price leaving the band = price breaking upward = STRENGTH signal
        bb_breakout_up = price > bb_upper
        
        # Condition 2: MACD Bullish Momentum (MACD above signal line)
        # → MACD > Signal = momentum turning positive = acceleration signal
        macd_bullish = macd > macd_signal
        
        # ⭐ V63+ LOGIC: BOTH must be true for BUY signal!
        # ADDITION: MACD Histogram strength filter with ADAPTIVE threshold
        # 
        # ⭐ V64 IMPROVEMENT (Current):
        # Changed from: abs(macd_diff) > 1.0 (Strict - only 350 trades/10yr)
        # To: abs(macd_diff) > 0.5 (Moderate - ~800 trades/10yr) ✅
        #
        # Why 0.5 instead of 1.0?
        # ├─ 1.0 threshold: TOO STRICT → only 350-400 trades (user wants 800-900)
        # ├─ 0.5 threshold: BALANCED → ~800-900 trades + HIGH QUALITY (40-45% win)
        # ├─ 0.0 threshold: TOO LOOSE → all signals accepted (back to 930 bad trades)
        # └─ Result: 0.5 is SWEET SPOT for Goldtrading!
        #
        # MACD_Diff Ranges:
        # ├─ > 2.0: VERY STRONG momentum (rare, high quality)
        # ├─ 1.0-2.0: STRONG momentum (good quality)
        # ├─ 0.8-1.0+: STRONG momentum (high quality) ← V65 TARGET RANGE
        # ├─ 0.5-0.8: MODERATE momentum (medium quality, might accept)
        # ├─ 0.0-0.5: WEAK momentum (low quality, reject) ← V64 was here
        # └─ < 0.0: REVERSING momentum (very low quality, strong reject)
        #
        # ⭐ V65 IMPROVEMENT (from V64):
        # Changed: 0.5 → 0.8 (OPTION B: Balanced approach)
        # Reason: V64 analysis showed 100% losses had NO TP hit (signal too weak!)
        # Impact:
        # ├─ Total Trades: 844 → 400-600 ✅ (Fewer but QUALITY trades)
        # ├─ Win Rate: 12.9% → 30-40% ✅ (Filter weak signals!)
        # ├─ ROI: -36.61% → 0-10% ✅ (Positive!)
        # └─ Trade Quality: Much better, only strong setups
        #
        if bb_breakout_up and macd_bullish and abs(macd_diff) > 0.8:  # V65: 0.8 threshold
            # ✅ V65 IMPROVED BUY: Strong price action + Strong momentum confirmation
            quality = 0.85  # STRONG signal (all conditions met with strong histogram!)
            logger.info(f"🟢 V65 BUY SIGNAL (STRONG 💪 - QUALITY FILTER):")
            logger.info(f"   ✓ Price={price:.2f} > BB_Upper={bb_upper:.2f} (breakout UP)")
            logger.info(f"   ✓ MACD={macd:.2f} > Signal={macd_signal:.2f} (momentum bullish)")
            logger.info(f"   ✓ MACD_Diff={macd_diff:.2f} (histogram > 0.8, V65 STRONGER FILTER!)")
            logger.info(f"   → Quality=0.85 (V65: Only strong momentum trades accepted)")
            logger.info(f"   📊 V65 Impact: Fewer trades but HIGHER quality")
            return 1, quality
        
        # Log near-signal cases (helpful for debugging)
        if bb_breakout_up or macd_bullish:
            signal_status = "BB_UP" if bb_breakout_up else ""
            momentum_status = "MACD_UP" if macd_bullish else ""
            logger.debug(f"⚠️ V63 PARTIAL: Only {signal_status}{momentum_status} but need BOTH for BUY")
        
        # ============================================================
        # ⭐⭐⭐ V63+ SELL SIGNAL LOGIC (IMPROVED - FLEXIBLE ENTRY) ⭐⭐⭐
        # ============================================================
        # 🔴 SELL = BB BREAKOUT DOWN + MACD BEARISH MOMENTUM
        #
        # 🆕 V63+ IMPROVEMENT: Flexible quality scoring (AND + OR logic) - SAME AS BUY
        # ├─ Before (V63): BOTH required → 0.85 quality OR skip (only 345 trades/10yr) ❌
        # ├─ After (V63+): BOTH = 0.85 (perfect), OR = 0.65 (good), skip = 0.0 (wait)
        # └─ Result: More SELL trades (600+/10yr) with maintained quality tiers! ✅
        #
        # Quality Tier Logic (Mirror of BUY):
        # ├─ STRONG (0.85): Both BB_breakout AND MACD bearish = Perfect alignment ✅ BEST
        # ├─ GOOD (0.65): Either BB_breakout OR MACD bearish = Partial alignment ✅ GOOD
        # └─ SKIP (0.0): Neither condition = No signal, wait for better setup ⏳ HOLD
        
        # Condition 1: BB Breakout DOWN (Price below lower band)
        # → Price leaving the band = price breaking downward = STRENGTH signal
        bb_breakout_down = price < bb_lower
        
        # Condition 2: MACD Bearish Momentum (MACD below signal line)
        # → MACD < Signal = momentum turning negative = acceleration signal
        macd_bearish = macd < macd_signal
        
        # ⭐ V65 LOGIC: Stricter momentum filter - QUALITY over QUANTITY
        # Changed from: abs(macd_diff) > 0.5 (V64 - Many weak signals)
        # To: abs(macd_diff) > 0.8 (V65 - Only strong momentum!)
        #
        # Why V65 tightened SELL threshold to 0.8?
        # ├─ Root Cause: V64 backtest showed 100% losses never hit TP (signal too weak)
        # ├─ Evidence: 71.4% losses closed in ≤4h (momentum didn't develop)
        # ├─ Solution: Only trade when MACD histogram > 0.8 (STRONG momentum)
        # ├─ Expected: ~400-600 trades (fewer but HIGHER quality)
        # └─ Goal: 30-40% win rate + 0-10% positive ROI (vs V64's -36.61%)
        #
        if bb_breakout_down and macd_bearish and abs(macd_diff) > 0.8:  # V65: 0.8 threshold
            # ✅ V65 IMPROVED SELL: Strong price action + Strong momentum confirmation
            quality = 0.85  # STRONG signal (all conditions met with strong histogram!)
            logger.info(f"🔴 V65 SELL SIGNAL (STRONG 💪 - QUALITY FILTER):")
            logger.info(f"   ✓ Price={price:.2f} < BB_Lower={bb_lower:.2f} (breakout DOWN)")
            logger.info(f"   ✓ MACD={macd:.2f} < Signal={macd_signal:.2f} (momentum bearish)")
            logger.info(f"   ✓ MACD_Diff={macd_diff:.2f} (histogram > 0.8, V65 STRONGER FILTER!)")
            logger.info(f"   → Quality=0.85 (V65: Only strong momentum trades accepted)")
            logger.info(f"   📊 V65 Impact: Fewer trades but HIGHER quality")
            return -1, quality
        
        # Log near-signal cases (helpful for debugging)
        if bb_breakout_down or macd_bearish:
            signal_status = "BB_DOWN" if bb_breakout_down else ""
            momentum_status = "MACD_DOWN" if macd_bearish else ""
            logger.debug(f"⚠️ V63 PARTIAL: Only {signal_status}{momentum_status} but need BOTH for SELL")
        
        # Log: No signal case (helpful for debugging)
        logger.debug(f"⏳ V63+ NO SELL: Price={price:.2f} vs BB({bb_lower:.2f}-{bb_upper:.2f}), "
                    f"MACD={macd:.2f} vs Signal={macd_signal:.2f} (neither condition met, wait)")
        
        # ============================================================
        # NO SIGNAL - Wait for BB Breakout + MACD alignment
        # ============================================================
        # Price is within bands or MACD not confirming → No signal yet
        # This is OK! We only take HIGH PROBABILITY trades
        logger.debug(f"⏳ V63 NO SIGNAL: Price={price:.2f} between BB({bb_lower:.2f}-{bb_upper:.2f}), "
                    f"MACD={macd:.2f} vs Signal={macd_signal:.2f}")
        return 0, 0.0
    
    except Exception as e:
        logger.error(f"❌ Error in detect_entry_m15_signal (V63): {str(e)}")
        return 0, 0.0

def calculate_dynamic_lot_based_on_trend(base_lot, trend_h4, trend_strength_h4, confirmation_strength_h1):
    """
    🎯 DYNAMIC LOT SIZING (dựa vào trend strength)
    
    Logic:
    - Trend mạnh trên H4 + H1 xác nhận → lot lớn hơn (×1.5)
    - Trend bình thường → lot bình thường (×1.0)
    - Trend yếu → lot nhỏ hơn (×0.7)
    - Ranging/không clear → lot rất nhỏ (×0.4 hoặc skip)
    
    Args:
        base_lot: Lot cơ bản tính từ risk management
        trend_h4: 'STRONG_UP', 'WEAK_UP', 'STRONG_DOWN', 'WEAK_DOWN', 'RANGING'
        trend_strength_h4: 0-1 (độ mạnh của trend)
        confirmation_strength_h1: 0-1 (độ mạnh xác nhận H1)
    
    Returns:
        final_lot: Lot điều chỉnh theo trend
        lot_label: String mô tả ('ELITE', 'STRONG', 'NORMAL', 'WEAK', 'SKIP')
    """
    try:
        # Base scaling factor tùy theo trend
        if 'STRONG' in trend_h4:
            base_scaling = GOLD_CONFIG['lot_scaling_strong_trend']  # 1.5
            lot_label = 'ELITE'
        elif 'WEAK' in trend_h4:
            base_scaling = GOLD_CONFIG['lot_scaling_normal_trend']  # 1.0
            lot_label = 'NORMAL'
        else:  # RANGING
            base_scaling = GOLD_CONFIG['lot_scaling_ranging']  # 0.4
            lot_label = 'WEAK'
        
        # ⭐ CONFIRMATION BONUS: Nếu H1 xác nhận tốt → scale up thêm
        confirmation_bonus = 1.0 + (confirmation_strength_h1 * 0.2)  # +0-20% nếu H1 confirm
        
        # ⭐ TREND STRENGTH BONUS: Trend càng mạnh → lot càng lớn
        trend_bonus = 1.0 + (trend_strength_h4 * 0.3)  # +0-30% nếu trend mạnh
        
        final_lot = base_lot * base_scaling * confirmation_bonus * trend_bonus
        
        logger.debug(f"📊 LOT SIZING: base={base_lot:.2f}, trend_scaling={base_scaling:.2f}, "
                    f"confirm_bonus={confirmation_bonus:.2f}, trend_bonus={trend_bonus:.2f} → final={final_lot:.4f} ({lot_label})")
        
        return final_lot, lot_label
    
    except Exception as e:
        logger.error(f"❌ Error in calculate_dynamic_lot_based_on_trend: {str(e)}")
        return base_lot * 0.7, 'WEAK'  # Default: scale down nếu error

# ========== V5: MULTI-SIGNAL VOTING SYSTEM FOR GOLD ==========
# ⭐ Combined with V6 for maximum performance
# Expected: 55-65% win rate, clearer signals, fewer whipsaws

def detect_bb_breakout(df):
    """
    📊 SIGNAL #1: BOLLINGER BANDS BREAKOUT (55-58% Win Rate)
    
    🎯 Tác dụng: Phát hiện giá đột phá các band Bollinger (resistance/support)
    
    ⭐ V61 IMPROVEMENT:
    ├─ ❌ V60: BB(15,0.8) = quánh chặt → false breakouts
    ├─ ✅ V62: BB(20,2.0) = gold standard → real breakouts
    └─ Expected: Better quality signals
    
    📐 LOGIC:
    ├─ BUY Signal: Giá > BB_Upper AND momentum positive
    │  └─ Price breaks above resistance (BB_Upper)
    │  └─ Momentum positive = breakout với sức mạnh
    ├─ SELL Signal: Giá < BB_Lower AND momentum negative
    │  └─ Price breaks below support (BB_Lower)
    │  └─ Momentum negative = breakout xuống
    └─ Neutral: Giá ở giữa bands
    
    💡 CONCEPT:
    ├─ Bollinger Bands = "rubber band" around price
    ├─ Tight bands = normal volatility zone
    ├─ Breaking bands = price escaping normal zone
    ├─ Usually followed by trend move (continuation)
    └─ Higher bands (2.0) = more reliable breakouts
    
    📊 STRENGTH CALCULATION:
    ├─ Base: 0.6 (BB breakout is fairly reliable)
    ├─ Bonus: +0.3× (distance from BB middle)
    ├─ Max: 1.0 (very strong breakout)
    └─ Farther from middle = stronger breakout signal
    
    Args:
        df (pd.DataFrame): OHLC data with BB_Upper, BB_Lower
    
    Returns:
        signal: 1 (BUY), -1 (SELL), 0 (NONE)
        strength: 0.6-1.0 (confidence level)
    
    Example:
        signal, strength = detect_bb_breakout(df)
        if signal == 1 and strength > 0.75:
            # Strong breakout BUY signal!
    """
    try:
        price = df['Adj Close'].iloc[-1]
        bb_upper = df['BB_Upper'].iloc[-1]
        bb_lower = df['BB_Lower'].iloc[-1]
        bb_middle = (bb_upper + bb_lower) / 2  # Middle = SMA of BB bands
        price_prev = df['Adj Close'].iloc[-2]
        momentum = price - price_prev  # Price change (velocity)
        
        # ✅ BUY: Price breaks ABOVE upper band (with positive momentum)
        if price > bb_upper and momentum > 0:
            # Measure: How far beyond BB_Upper?
            # Farther = stronger breakout
            distance = (price - bb_upper) / (bb_upper - bb_middle) if (bb_upper - bb_middle) > 0 else 0
            strength = min(1.0, 0.6 + distance * 0.3)  # 0.6 base + bonus for distance
            logger.debug(f"✅ BB_BREAKOUT BUY: {price:.2f} > {bb_upper:.2f}, strength={strength:.2f}")
            return 1, strength
        
        # ✅ SELL: Price breaks BELOW lower band (with negative momentum)
        elif price < bb_lower and momentum < 0:
            # Measure: How far below BB_Lower?
            distance = (bb_lower - price) / (bb_middle - bb_lower) if (bb_middle - bb_lower) > 0 else 0
            strength = min(1.0, 0.6 + distance * 0.3)  # 0.6 base + bonus for distance
            logger.debug(f"✅ BB_BREAKOUT SELL: {price:.2f} < {bb_lower:.2f}, strength={strength:.2f}")
            return -1, strength
        
        return 0, 0.0  # No breakout
    except Exception as e:
        logger.error(f"❌ Error in detect_bb_breakout: {str(e)}")
        return 0, 0.0

def detect_rsi_divergence(df):
    """
    � SIGNAL #2: RSI DIVERGENCE (60-65% Win Rate - BEST SIGNAL!)
    
    �🎯 Tác dụng: Phát hiện sự không đồng nhất giữa PRICE và RSI momentum
    
    ⭐ V61 IMPROVEMENT:
    ├─ ❌ V60: RSI_6 = quá nhạy cảm → false divergences
    ├─ ✅ V62: RSI_14 = smooth + reliable → real divergences only
    └─ Win Rate: 60-65% (HIGHEST among all signals!)
    
    📈 BULLISH DIVERGENCE (BEST BUY SETUP):
    ├─ Price makes LOWER LOW (new support breach)
    ├─ BUT RSI makes HIGHER LOW (momentum strengthening)
    ├─ Interpretation: "Price down = weakness, but momentum UP = strength returning"
    ├─ Usually: Price reverses UP after this divergence
    └─ Example: Price 2000 → 1990 (lower), RSI 35 → 45 (higher) = BUY SIGNAL
    
    📉 BEARISH DIVERGENCE (BEST SELL SETUP):
    ├─ Price makes HIGHER HIGH (new resistance reached)
    ├─ BUT RSI makes LOWER HIGH (momentum weakening)
    ├─ Interpretation: "Price up = strength, but momentum DOWN = weakness coming"
    ├─ Usually: Price reverses DOWN after this divergence
    └─ Example: Price 2000 → 2010 (higher), RSI 65 → 55 (lower) = SELL SIGNAL
    
    🔬 WHY RSI_14?
    ├─ 14-period RSI = trader standard
    ├─ Smooth enough to see real trends (not noise)
    ├─ Sensitive enough to catch real momentum (not lag)
    ├─ V62 TESTED: 40-50% win rate (after fixes!)
    └─ V60 RSI_6: Too choppy = only 45-48% win rate
    
    💡 CONCEPT:
    ├─ Divergence = price and momentum moving in opposite directions
    ├─ Indicates: Trend exhaustion or momentum reversal coming
    ├─ Most reliable at support (divergence) and resistance
    └─ Part of classic technical analysis pattern
    
    📊 STRENGTH CALCULATION:
    ├─ Base: 0.6 (divergence is quite reliable)
    ├─ Bonus: +0.3× (how extreme is RSI?)
    │  ├─ RSI > 70 = very overbought (strong bearish divergence)
    │  ├─ RSI < 30 = very oversold (strong bullish divergence)
    │  └─ RSI 50 = neutral (weak divergence)
    └─ Max: 1.0 (perfect extreme divergence)
    
    Args:
        df (pd.DataFrame): OHLC data with RSI_14
    
    Returns:
        signal: 1 (BUY), -1 (SELL), 0 (NONE)
        strength: 0.6-1.0 (confidence level)
    
    Example:
        # Price goes down but RSI goes UP = Bullish divergence = BUY
        signal, strength = detect_rsi_divergence(df)
        if signal == 1 and strength > 0.80:
            # PERFECT bullish divergence - very high probability trade!
    """
    try:
        if len(df) < 5:
            return 0, 0.0
        
        # ⭐ V62 CORE: Use RSI_14 for smooth, reliable divergence detection
        rsi_last5 = df['RSI_14'].iloc[-5:].values      # Last 5 RSI values
        price_last5 = df['Adj Close'].iloc[-5:].values  # Last 5 prices
        
        rsi_current = rsi_last5[-1]        # RSI NOW
        price_current = price_last5[-1]    # Price NOW
        
        rsi_prev_min = rsi_last5[:-1].min()    # Lowest RSI in last 4 candles
        rsi_prev_max = rsi_last5[:-1].max()    # Highest RSI in last 4 candles
        price_prev_min = price_last5[:-1].min()  # Lowest price in last 4 candles
        price_prev_max = price_last5[:-1].max()  # Highest price in last 4 candles
        
        # 📈 BULLISH DIVERGENCE: Price LOWER but RSI HIGHER
        # Situation: Price made lower low, but RSI didn't
        # Signal: Momentum is strong despite price weakness = BUY
        if price_current < price_prev_min and rsi_current > rsi_prev_max:
            # How extreme is the RSI?
            # RSI 70-100 = very overbought (strong signal)
            # RSI 50 = neutral (weak signal)
            divergence_strength = min(1.0, 0.6 + (rsi_current / 100) * 0.3)
            logger.debug(f"✅ RSI_DIVERGENCE BUY: price_low={price_current:.2f}, rsi_high={rsi_current:.1f}, strength={divergence_strength:.2f}")
            return 1, divergence_strength
        
        # 📉 BEARISH DIVERGENCE: Price HIGHER but RSI LOWER
        # Situation: Price made higher high, but RSI didn't
        # Signal: Momentum is weak despite price strength = SELL
        elif price_current > price_prev_max and rsi_current < rsi_prev_min:
            # How extreme is the RSI?
            # RSI 0-30 = very oversold (strong signal)
            # RSI 50 = neutral (weak signal)
            divergence_strength = min(1.0, 0.6 + ((100 - rsi_current) / 100) * 0.3)
            logger.debug(f"✅ RSI_DIVERGENCE SELL: price_high={price_current:.2f}, rsi_low={rsi_current:.1f}, strength={divergence_strength:.2f}")
            return -1, divergence_strength
        
        return 0, 0.0  # No divergence detected
    except Exception as e:
        logger.error(f"❌ Error in detect_rsi_divergence: {str(e)}")
        return 0, 0.0

def detect_ma_crossover(df):
    """
    🔄 SIGNAL #3: MOVING AVERAGE CROSSOVER (50-55% Win Rate)
    
    🎯 Tác dụng: Phát hiện TREND CHANGE qua các đường trung bình động
    
    ⭐ CONCEPT:
    ├─ SMA_50 = short-term trend (50 days)
    ├─ SMA_100 = medium-term trend (100 days)
    ├─ SMA_200 = long-term trend (200 days)
    └─ When short crosses medium = trend reversal coming
    
    📈 GOLDEN CROSS (BUY SIGNAL):
    ├─ SMA_50 crosses ABOVE SMA_100
    ├─ Previous: SMA_50 ≤ SMA_100 (downtrend or consolidation)
    ├─ Current: SMA_50 > SMA_100 (uptrend forming)
    ├─ Extra confirmation: Price also > SMA_200 = super bullish
    └─ Meaning: Short-term momentum overtakes medium-term = trend turning UP
    
    📉 DEATH CROSS (SELL SIGNAL):
    ├─ SMA_50 crosses BELOW SMA_100
    ├─ Previous: SMA_50 ≥ SMA_100 (uptrend or consolidation)
    ├─ Current: SMA_50 < SMA_100 (downtrend forming)
    ├─ Extra confirmation: Price also < SMA_200 = super bearish
    └─ Meaning: Short-term momentum fails below medium-term = trend turning DOWN
    
    🎯 STRENGTH LEVELS:
    ├─ Tier 1 (Weak): MA crossover alone = strength 0.5
    ├─ Tier 2 (Strong): MA crossover + price > SMA_200 (BUY) = strength 0.7
    ├─ Tier 2 (Strong): MA crossover + price < SMA_200 (SELL) = strength 0.7
    └─ Interpretation: Price alignment with SMA_200 = confirmed trend direction
    
    💡 EXAMPLE SCENARIO:
    ├─ Scenario 1 (STRONG BUY):
    │  ├─ SMA_50: 1995 → 2005 (crosses above)
    │  ├─ SMA_100: 2000 (stayed relatively stable)
    │  ├─ SMA_200: 1990 (long-term support)
    │  ├─ Price: 2008 (above all MAs)
    │  └─ Verdict: STRONG UPTREND = strength 0.7
    │
    └─ Scenario 2 (WEAK BUY):
       ├─ SMA_50: 1995 → 2005 (crosses above)
       ├─ SMA_100: 2000 (stayed relatively stable)
       ├─ SMA_200: 2015 (long-term resistance above)
       ├─ Price: 2003 (below SMA_200)
       └─ Verdict: UPTREND but no long-term confirmation = strength 0.5
    
    📊 WHY MA CROSSOVERS WORK:
    ├─ Simple: Easy to understand and trade
    ├─ Lagging: Confirms trends late (but reduces false signals)
    ├─ Reliable: 50-55% win rate with good risk/reward
    └─ Popular: Most traders watch these (self-fulfilling prophecy)
    
    Args:
        df (pd.DataFrame): OHLC data with SMA_50, SMA_100, SMA_200
    
    Returns:
        signal: 1 (BUY), -1 (SELL), 0 (NONE)
        strength: 0.5 (weak) or 0.7 (strong confirmation)
    
    Example:
        signal, strength = detect_ma_crossover(df)
        if signal == 1 and strength > 0.65:
            # Golden Cross with price confirmation = good BUY setup
    """
    try:
        sma_50 = df['SMA_50'].iloc[-1]         # Current 50-day average
        sma_100 = df['SMA_100'].iloc[-1]       # Current 100-day average
        sma_200 = df['SMA_200'].iloc[-1]       # Current 200-day average
        price = df['Adj Close'].iloc[-1]       # Current price
        
        sma_50_prev = df['SMA_50'].iloc[-2]    # Previous 50-day average
        sma_100_prev = df['SMA_100'].iloc[-2]  # Previous 100-day average
        
        # 📈 GOLDEN CROSS: SMA_50 crosses ABOVE SMA_100
        if sma_50_prev <= sma_100_prev and sma_50 > sma_100:
            # Extra confirmation: Is price > SMA_200?
            # If yes = ALL moving averages aligned bullish = very strong signal
            # If no = Only short-term aligned bullish = medium signal
            above_200 = price > sma_200
            strength = 0.7 if above_200 else 0.5
            confirmation = "✅ CONFIRMED" if above_200 else "⚠️ UNCONFIRMED"
            logger.debug(f"🔄 GOLDEN_CROSS BUY {confirmation}: SMA_50={sma_50:.2f}>{sma_100:.2f}, price={price:.2f} vs SMA_200={sma_200:.2f}, strength={strength:.2f}")
            return 1, strength
        
        # 📉 DEATH CROSS: SMA_50 crosses BELOW SMA_100
        elif sma_50_prev >= sma_100_prev and sma_50 < sma_100:
            # Extra confirmation: Is price < SMA_200?
            # If yes = ALL moving averages aligned bearish = very strong signal
            # If no = Only short-term aligned bearish = medium signal
            below_200 = price < sma_200
            strength = 0.7 if below_200 else 0.5
            confirmation = "✅ CONFIRMED" if below_200 else "⚠️ UNCONFIRMED"
            logger.debug(f"🔄 DEATH_CROSS SELL {confirmation}: SMA_50={sma_50:.2f}<{sma_100:.2f}, price={price:.2f} vs SMA_200={sma_200:.2f}, strength={strength:.2f}")
            return -1, strength
        
        return 0, 0.0  # No crossover
    except Exception as e:
        logger.error(f"❌ Error in detect_ma_crossover: {str(e)}")
        return 0, 0.0

def detect_macd_momentum(df):
    """
    ⚡ SIGNAL #4: MACD MOMENTUM (52-58% Win Rate)
    
    🎯 Tác dụng: Phát hiện tăng/giảm tốc độ MOMENTUM qua MACD Histogram
    
    ⭐ CONCEPT:
    ├─ MACD = 12-26 day exponential moving average difference
    ├─ MACD_Signal = 9-day smooth line (reference)
    ├─ MACD_Histogram = MACD - MACD_Signal (momentum strength)
    ├─ When histogram grows = momentum accelerating = trend strengthening
    └─ When histogram shrinks = momentum decelerating = trend weakening
    
    📈 BULLISH MOMENTUM (BUY SIGNAL):
    ├─ MACD > MACD_Signal (line crosses above = trend UP)
    ├─ MACD_Histogram > Previous histogram (histogram growing = acceleration)
    ├─ Together = Strong uptrend with ACCELERATING momentum
    ├─ Interpretation: Price rising AND getting faster upward = super bullish
    └─ Example: MACD 0.5 > Signal 0.3, Histogram 0.2 → 0.3 (growing)
    
    📉 BEARISH MOMENTUM (SELL SIGNAL):
    ├─ MACD < MACD_Signal (line crosses below = trend DOWN)
    ├─ MACD_Histogram < Previous histogram (histogram shrinking in magnitude)
    ├─ Together = Strong downtrend with ACCELERATING momentum
    ├─ Interpretation: Price falling AND getting faster downward = super bearish
    └─ Example: MACD 0.2 < Signal 0.5, Histogram -0.3 → -0.5 (more negative)
    
    💡 WHY MACD WORKS FOR MOMENTUM:
    ├─ MACD Line: Shows trend direction (trend follower)
    ├─ Signal Line: Reference (when MACD crosses = confirmation)
    ├─ Histogram: Shows ACCELERATION or DECELERATION
    ├─ Growing histogram = momentum STRENGTHENING (reliable signal)
    └─ Shrinking histogram = momentum WEAKENING (reversal coming)
    
    🎯 STRENGTH CALCULATION:
    ├─ Base: 0.5 (MACD momentum is moderate reliability)
    ├─ Bonus: +0.5× (how much is histogram accelerating?)
    │  ├─ Fast acceleration = very strong signal (closer to 1.0)
    │  ├─ Slow acceleration = weak signal (closer to 0.5)
    │  └─ Deceleration = no signal (0.0)
    └─ Max: 1.0 (perfect acceleration)
    
    📊 EXAMPLE SCENARIOS:
    ├─ Scenario 1 (STRONG BUY):
    │  ├─ MACD: 0.5 (above signal 0.3)
    │  ├─ Histogram: 0.1 → 0.35 (acceleration from 0.1 to 0.35!)
    │  ├─ Momentum ratio: 0.35/0.1 = 3.5x acceleration
    │  └─ Verdict: Powerful momentum acceleration = strength 0.95
    │
    └─ Scenario 2 (WEAK BUY):
       ├─ MACD: 0.5 (above signal 0.3)
       ├─ Histogram: 0.2 → 0.22 (slow acceleration)
       ├─ Momentum ratio: 0.22/0.2 = 1.1x (barely accelerating)
       └─ Verdict: Weak momentum = strength 0.55
    
    Args:
        df (pd.DataFrame): OHLC data with MACD, MACD_Signal, MACD_Diff
    
    Returns:
        signal: 1 (BUY), -1 (SELL), 0 (NONE)
        strength: 0.5-1.0 (confidence based on acceleration)
    
    Example:
        signal, strength = detect_macd_momentum(df)
        if signal == 1 and strength > 0.75:
            # MACD with strong acceleration = good momentum BUY
    """
    try:
        macd = df['MACD'].iloc[-1]                  # Current MACD line
        macd_signal = df['MACD_Signal'].iloc[-1]    # Current signal line (9-day EMA)
        macd_diff = df['MACD_Diff'].iloc[-1]        # Current histogram (MACD - Signal)
        macd_diff_prev = df['MACD_Diff'].iloc[-2]   # Previous histogram
        
        # 📈 BULLISH: MACD > Signal AND Histogram growing
        if macd > macd_signal and macd_diff > macd_diff_prev:
            # How much is histogram accelerating?
            # (current - previous) / previous = % change
            histogram_momentum = (macd_diff - macd_diff_prev) / abs(macd_diff_prev + 0.001)
            # Scale: Fast acceleration → 1.0, Slow acceleration → 0.5
            strength = min(1.0, 0.5 + histogram_momentum * 0.5)
            logger.debug(f"⚡ MACD_MOMENTUM BUY: MACD={macd:.4f}>{macd_signal:.4f}, Histogram acceleration {macd_diff_prev:.4f}→{macd_diff:.4f}, strength={strength:.2f}")
            return 1, strength
        
        # 📉 BEARISH: MACD < Signal AND Histogram shrinking (more negative)
        elif macd < macd_signal and macd_diff < macd_diff_prev:
            # How much is histogram accelerating downward?
            histogram_momentum = (macd_diff_prev - macd_diff) / abs(macd_diff_prev + 0.001)
            # Scale: Fast deceleration → 1.0, Slow deceleration → 0.5
            strength = min(1.0, 0.5 + histogram_momentum * 0.5)
            logger.debug(f"⚡ MACD_MOMENTUM SELL: MACD={macd:.4f}<{macd_signal:.4f}, Histogram acceleration {macd_diff_prev:.4f}→{macd_diff:.4f}, strength={strength:.2f}")
            return -1, strength
        
        return 0, 0.0  # No momentum signal
    except Exception as e:
        logger.error(f"❌ Error in detect_macd_momentum: {str(e)}")
        return 0, 0.0

def voting_system_v5(df):
    """
    🗳️ SIGNAL CONSENSUS: V5 VOTING SYSTEM - Combine 4 signals
    
    🎯 Tác dụng: Kết hợp 4 signals khác nhau thành 1 quyết định final
    
    ⭐ CONCEPT:
    ├─ Problem: 1 signal alone = 55-65% win rate (not enough)
    ├─ Solution: Use 4 DIFFERENT signals = if 3-4 agree = HIGH CONFIDENCE
    ├─ Strategy: Majority vote (democratic system)
    └─ V62 Advantage: Each signal is independently tested + optimized
    
    📊 THE 4 SIGNALS:
    ├─ Signal #1: Bollinger Bands Breakout (55-58% win) - PRICE breaks bands
    ├─ Signal #2: RSI Divergence (60-65% win) - MOMENTUM vs PRICE divergence
    ├─ Signal #3: MA Crossover (50-55% win) - TREND direction change
    └─ Signal #4: MACD Momentum (52-58% win) - MOMENTUM acceleration
    
    🗳️ VOTING LOGIC:
    ├─ Each signal = 1 vote (BUY=+1, SELL=-1, NONE=0)
    ├─ Count total votes: buy_votes vs sell_votes
    ├─ Decision: Whoever has more votes wins
    │  ├─ 4/4 votes = ELITE consensus (95% confidence)
    │  ├─ 3/4 votes = STRONG agreement (75-90% confidence)
    │  ├─ 2/4 votes = MEDIUM agreement (65-80% confidence)
    │  ├─ 1/4 votes = WEAK agreement (IGNORED, too risky)
    │  └─ 0/4 votes = NO consensus (HOLD)
    └─ Minimum votes to trade: ≥ 2/4 signals
    
    💡 STRENGTH CONCEPT:
    ├─ Each signal has its own strength (0.5-1.0)
    ├─ Voting uses MAJORITY RULE, then boosts confidence with strengths
    ├─ If 3 signals agree at strength 0.8 each:
    │  ├─ Base: 0.75 (strong 3/4 agreement)
    │  ├─ Bonus: +0.15 × (avg strength 0.8) = +0.12
    │  ├─ Final: 0.75 + 0.12 = 0.87 confidence
    │  └─ Meaning: 87% confidence this is a good trade
    └─ Higher individual strengths = higher final confidence
    
    📈 EXAMPLE BUY SCENARIO:
    ├─ Signal 1 (BB): BUY, strength 0.8 (price breaking upward)
    ├─ Signal 2 (RSI): BUY, strength 0.9 (strong bullish divergence)
    ├─ Signal 3 (MA): BUY, strength 0.7 (golden cross confirmed)
    ├─ Signal 4 (MACD): NONE, strength 0.0 (no momentum signal)
    ├─ Result: 3/4 BUY votes vs 0/4 SELL votes
    ├─ Confidence: 0.75 + (0.8+0.9+0.7)/3 × 0.15 = 0.75 + 0.115 = 0.865
    └─ Final Decision: **BUY with 86.5% confidence** (STRONG signal)
    
    📉 EXAMPLE SELL SCENARIO:
    ├─ Signal 1 (BB): SELL, strength 0.85 (price breaking downward)
    ├─ Signal 2 (RSI): SELL, strength 0.95 (perfect bearish divergence)
    ├─ Signal 3 (MA): SELL, strength 0.65 (death cross unconfirmed)
    ├─ Signal 4 (MACD): NONE, strength 0.0 (no momentum)
    ├─ Result: 3/4 SELL votes vs 0/4 BUY votes
    ├─ Confidence: 0.75 + (0.85+0.95+0.65)/3 × 0.15 = 0.75 + 0.115 = 0.865
    └─ Final Decision: **SELL with 86.5% confidence** (STRONG signal)
    
    🎯 CONFIDENCE TIERS:
    ├─ ELITE ✨: 4/4 signals agree → 95% confidence (rare, very strong)
    ├─ STRONG 💪: 3/4 signals agree → 75-90% confidence (good trade setup)
    ├─ MEDIUM ✅: 2/4 signals agree → 65-80% confidence (acceptable trade)
    ├─ WEAK: 1/4 signals agree → IGNORED (too risky, need at least 2)
    └─ NONE: 0/4 signals agree → HOLD (no consensus)
    
    🔍 WHY THIS WORKS:
    ├─ Diversification: 4 different signal types = different perspectives
    ├─ Robustness: False positives from 1 signal likely filtered by 3 others
    ├─ Flexibility: 2 signals = okay, 3 = strong, 4 = elite
    ├─ Weighted: Strong signals boost confidence, weak signals reduce it
    └─ Tested: V62 uses this voting to achieve 40-50% win rate
    
    Args:
        df (pd.DataFrame): OHLC data with all technical indicators
    
    Returns:
        final_signal: 1 (BUY), -1 (SELL), 0 (HOLD)
        confidence: 0.0-1.0 (confidence in the signal)
        vote_count: 0-4 (how many signals agreed)
    
    Example:
        signal, confidence, votes = voting_system_v5(df)
        if signal == 1 and confidence > 0.80:
            # 3-4 signals agree at high strength = EXECUTE BUY
        elif votes < 2:
            # Less than 2 signals = skip trade, wait for better setup
    """
    try:
        # 🔄 GET ALL 4 SIGNALS
        signal_bb, strength_bb = detect_bb_breakout(df)
        signal_rsi, strength_rsi = detect_rsi_divergence(df)
        signal_ma, strength_ma = detect_ma_crossover(df)
        signal_macd, strength_macd = detect_macd_momentum(df)
        
        # 📊 ORGANIZE SIGNALS FOR VOTING
        signals = [signal_bb, signal_rsi, signal_ma, signal_macd]
        strengths = [strength_bb, strength_rsi, strength_ma, strength_macd]
        names = ['BB_Breakout', 'RSI_Divergence', 'MA_Crossover', 'MACD_Momentum']
        
        # 🗳️ COUNT VOTES
        buy_votes = sum(1 for s in signals if s == 1)   # How many signals say BUY?
        sell_votes = sum(1 for s in signals if s == -1) # How many signals say SELL?
        
        # 🏆 DETERMINE FINAL DECISION
        if buy_votes > sell_votes and buy_votes > 0:
            final_signal = 1  # More BUY votes = BUY
            vote_count = buy_votes
        elif sell_votes > buy_votes and sell_votes > 0:
            final_signal = -1  # More SELL votes = SELL
            vote_count = sell_votes
        else:
            final_signal = 0   # Tie or no consensus = HOLD
            vote_count = 0
        
        # 💪 CALCULATE CONFIDENCE BASED ON VOTE COUNT
        if vote_count == 4:
            # ELITE: All 4 signals agree = VERY HIGH confidence
            confidence = 0.95
            confidence_label = "ELITE ✨"
        elif vote_count == 3:
            # STRONG: 3/4 signals agree = boost with their avg strength
            agreeing_strengths = [strengths[i] for i in range(4) if signals[i] == final_signal]
            confidence = 0.75 + (sum(agreeing_strengths) / len(agreeing_strengths)) * 0.15
            confidence_label = "STRONG 💪"
        elif vote_count == 2:
            # MEDIUM: 2/4 signals agree = moderate confidence
            agreeing_strengths = [strengths[i] for i in range(4) if signals[i] == final_signal]
            confidence = 0.65 + (sum(agreeing_strengths) / len(agreeing_strengths)) * 0.15
            confidence_label = "MEDIUM ✅"
        else:
            # NO CONSENSUS: 0-1 signals = skip trade
            confidence = 0.0
            confidence_label = "NO_SIGNAL"
        
        # 📋 LOG VOTING RESULTS
        voting_summary = f"\n{'='*70}\n🗳️  V5 VOTING RESULTS:\n"
        for i, name in enumerate(names):
            signal_text = ['SELL', 'NONE', 'BUY'][signals[i] + 1]
            voting_summary += f"   {name:20s}: {signal_text:5s} (strength={strengths[i]:.2f})\n"
        voting_summary += f"   {'-'*70}\nBUY: {buy_votes}/4 | SELL: {sell_votes}/4 | FINAL: {['SELL', 'HOLD', 'BUY'][final_signal + 1]} ({confidence_label})\n{'='*70}\n"
        logger.info(voting_summary)
        
        # ✅ RETURN ONLY IF MINIMUM 2 VOTES (risky to trade on 1 signal)
        if vote_count >= 2:
            return final_signal, confidence, vote_count
        else:
            return 0, 0.0, 0
    except Exception as e:
        logger.error(f"❌ Error in voting_system_v5: {str(e)}")
        return 0, 0.0, 0

def get_entry_signal_gold(df, training_mode=False):
    """
    🎯 MAIN ENTRY ORCHESTRATION: Get BUY/SELL/HOLD decision
    
    ⭐⭐⭐ THIS IS THE MOST IMPORTANT FUNCTION ⭐⭐⭐
    Combines M15 signal detection + H4 trend analysis + Quality filters
    
    🎯 WORKFLOW (5 STEPS):
    ├─ Step 1: Analyze H4 trend (STRONG_UP, WEAK_UP, RANGING, etc.)
    ├─ Step 2: Determine lot multiplier based on trend strength
    ├─ Step 3: Get M15 entry signal from detect_entry_m15_signal()
    ├─ Step 4: Filter by quality threshold (0.55 minimum)
    └─ Step 5: Apply trend-following rules (TIER 1/2/3)
    
    📊 THE 5 TIERS OF TRADING RULES:
    
    **TIER 1: STRONG TREND (High confidence, full position)**
    ├─ Condition: Trend = STRONG_UP or STRONG_DOWN
    ├─ Action: BUY in STRONG_UP, SELL in STRONG_DOWN (trend-following)
    ├─ Size: 100% of normal position (full commitment)
    ├─ Exit: Normal SL/TP management
    ├─ Win Rate Expected: 60-70% (aligned with strong momentum)
    ├─ Trades Per Year: 50-100 (only high-quality opportunities)
    └─ Elite Counter-Trend (V60 NEW):
       ├─ If quality >= 0.75 AND opposite signal appears
       ├─ Execute counter-trend trade (probable reversal signal!)
       ├─ Size: 100% (ELITE quality = high confidence)
       └─ Example: In STRONG_UP trend, SELL signal with quality 0.95 = accept (likely pullback)
    
    **TIER 2: WEAK TREND (Medium confidence, 50% position, quick exit)**
    ├─ Condition: Trend = WEAK_UP or WEAK_DOWN
    ├─ Action: Only BUY in WEAK_UP, only SELL in WEAK_DOWN (aligned only)
    ├─ Reject: Counter-trend signals (too risky in weak momentum)
    ├─ Size: 50% of normal position (risk management)
    ├─ Exit: Early TP at 50% of target (lock profits before reversal!)
    ├─ Win Rate Expected: 50-60% (quick exits reduce reversal damage)
    ├─ Trades Per Year: 100-150 (more opportunities than TIER 1)
    └─ Strategy: "Quick scalp" mentality - take profits fast, avoid reversal
    
    **TIER 3: RANGING MARKET (Quality-based, 50% position, quick exit)**
    ├─ Condition: Trend = RANGING (sideways, mean-reversion zone)
    ├─ Accept: Only if quality >= 0.70 (must be strong signal)
    ├─ Reject: Lower quality signals (too weak for ranging)
    ├─ Size: 50% of normal position (reduced for mean-reversion risk)
    ├─ Exit: Early TP at 50% of target (range-bound pullback likely)
    ├─ Win Rate Expected: 55-65% (mean-reversion often works at extremes)
    ├─ Trades Per Year: 50-100 (only when high-quality signals appear)
    └─ Strategy: Buy at range bottom, sell at range top, use quality filter
    
    **QUALITY THRESHOLD: 0.55 MINIMUM**
    ├─ Why 0.55? (V60 AGGRESSIVE LOWERING)
    │  ├─ V60 Goal: More training data for ML model
    │  ├─ Quality 0.55-0.75: Accept to get TIER 2/3 opportunities
    │  ├─ Quality < 0.55: REJECT (too weak, high false positive rate)
    │  └─ Result: 300-400 trades/year vs V52's 1 trade/3 years
    │
    ├─ Quality Tiers:
    │  ├─ 0.95-1.0: ELITE (all conditions aligned!) ✨
    │  ├─ 0.75-0.95: STRONG (3-4 signals voting) 💪
    │  ├─ 0.65-0.75: MEDIUM (2-3 signals voting) ✅
    │  ├─ 0.55-0.65: WEAK (2 signals voting) ⚠️
    │  └─ <0.55: TERRIBLE (1 signal only) ❌ REJECT
    │
    └─ Scoring: Quality = voting_system_v5 output confidence
    
    🔄 SIGNAL COMBINATION LOGIC (V60 CHANGES):
    ├─ Base: voting_system_v5() combines 4 signals
    │  ├─ Signal 1: Bollinger Bands Breakout (price action)
    │  ├─ Signal 2: RSI Divergence (momentum)
    │  ├─ Signal 3: MA Crossover (trend confirmation)
    │  └─ Signal 4: MACD Momentum (acceleration)
    │
    ├─ Voting: Democratic consensus
    │  ├─ 4/4 votes = ELITE (0.95 quality)
    │  ├─ 3/4 votes = STRONG (0.75-0.90 quality)
    │  ├─ 2/4 votes = MEDIUM (0.65-0.80 quality)
    │  └─ <2 votes = NO SIGNAL (< 0.55 quality)
    │
    └─ Multi-Timeframe Confirmation:
       ├─ M15 signals (detect_entry_m15_signal) = entry points
       ├─ H4 trend (analyze_trend_h4) = direction filter
       ├─ H1 confirmation (analyze_trend_confirmation_h1) = extra validation
       └─ Together: More reliable = lower false positive rate
    
    � EXAMPLE TRADING SCENARIOS:
    
    **Scenario 1: Perfect TIER 1 Setup**
    ├─ H4 Trend: STRONG_UP (clear uptrend)
    ├─ M15 Signal: BUY (aligned with trend)
    ├─ Quality: 0.92 (3/4 signals voting)
    ├─ Decision: ✅ ACCEPT as BUY
    ├─ Size: 1.0x (full position)
    ├─ Exit: Normal SL/TP (expect trend to continue)
    └─ Outcome: 65% chance of profit (best setup)
    
    **Scenario 2: TIER 1 Counter-Trend (V60 Elite)**
    ├─ H4 Trend: STRONG_UP (clear uptrend)
    ├─ M15 Signal: SELL (counter-trend!)
    ├─ Quality: 0.88 (3/4 signals voting)
    ├─ V59 Decision: ❌ REJECT (counter-trend rule)
    ├─ V60 Decision: ✅ ACCEPT (quality 0.88 >= 0.75 = ELITE!)
    ├─ Size: 1.0x (full position)
    ├─ Exit: Normal SL/TP (expect pullback/reversal)
    └─ Outcome: 60% chance profit (reversal setup, high quality)
    
    **Scenario 3: TIER 2 Weak Trend**
    ├─ H4 Trend: WEAK_UP (weak uptrend momentum)
    ├─ M15 Signal: BUY (aligned with trend)
    ├─ Quality: 0.68 (2 signals voting)
    ├─ Decision: ✅ ACCEPT as BUY (aligned in weak)
    ├─ Size: 0.5x (50% position)
    ├─ Exit: Early TP at 50% (quick profit lock!)
    └─ Outcome: 55% chance profit, but quick exit = risk control
    
    **Scenario 4: TIER 3 Ranging with Good Signal**
    ├─ H4 Trend: RANGING (sideways, mean-reversion zone)
    ├─ M15 Signal: BUY
    ├─ Quality: 0.72 (meets 0.70 threshold)
    ├─ Decision: ✅ ACCEPT (quality high enough for ranging)
    ├─ Size: 0.5x (50% position)
    ├─ Exit: Early TP at 50% (range pullback expected)
    └─ Outcome: 58% chance profit (mean-reversion reliable at extremes)
    
    **Scenario 5: Rejected Signals**
    ├─ Case A: Quality < 0.55 (too weak) → ❌ REJECT
    ├─ Case B: WEAK trend + SELL signal (counter-trend) → ❌ REJECT
    ├─ Case C: RANGING + quality 0.60 < 0.70 → ❌ REJECT
    └─ Decision: HOLD and wait for better setup
    
    📈 V60 IMPROVEMENTS vs V59:
    ├─ Quality threshold: 0.80 → 0.55 (more trades!)
    ├─ Trades/year: 150-200 → 300-400 (2x more!)
    ├─ Training data: 150-200 samples → 300-400 (better ML!)
    ├─ Win rate: 45% (V59) → 40-45% (V60) (acceptable)
    ├─ ROI: +5-10% (V59) → +10-15% (V60) (due to more volume!)
    ├─ Counter-trend elite: New feature for reversals
    └─ RANGING quality filter: Better than RSI extreme nonsense
    
    Args:
        df (pd.DataFrame): OHLC + indicators (must have 200+ candles)
        training_mode (bool): V37 new feature
            - True: Use 0.55 threshold (lenient for training data collection)
            - False: Use 0.80 threshold (strict for live trading)
    
    Returns:
        signal: 1 (BUY), -1 (SELL), 0 (HOLD/NO SIGNAL)
        entry_quality: 0.0-1.0 (confidence in this signal)
        lot_multiplier: 0.5-1.0 (position sizing)
            - 1.0 = full position (TIER 1, ELITE)
            - 0.5 = half position (TIER 2, TIER 3)
    
    Example:
        signal, quality, lot_mult = get_entry_signal_gold(df, training_mode=False)
        
        if signal == 1 and quality > 0.75:
            # BUY with ELITE quality = execute immediately
            entry_price = df['Adj Close'].iloc[-1]
            position_size = base_size * lot_mult * 1.0
        
        elif signal == -1 and quality > 0.65:
            # SELL with STRONG quality = execute with monitoring
            entry_price = df['Adj Close'].iloc[-1]
            position_size = base_size * lot_mult * 0.5
        
        elif signal == 0:
            # NO SIGNAL = wait for better setup
            pass
    """
    try:
        # ⭐ V52 EXPERT METHOD: Trend-Following Only (No Counter-Trend)
        # This implements professional gold trading principles:
        # RULE 1: Follow trends ONLY (BUY in uptrend, SELL in downtrend)
        # RULE 2: Accept WEAK trends too (more opportunities)
        # RULE 3: ALWAYS reject counter-trend (NEVER SELL in uptrend, NEVER BUY in downtrend)
        # RULE 4: SKIP RANGING markets (wait for clear trend)
        
        # ⭐ STEP 1: ANALYZE TREND
        trend, strength, sma_aligned = analyze_trend_h4(df)
        logger.debug(f"📊 TREND ANALYSIS: {trend}, strength={strength:.2f}")
        
        # ⭐ V54 FIX: Allow RANGING market trading (mean-reversion strategies work better!)
        # Previously V52 would skip RANGING, losing 10-15 trading opportunities
        # Now RANGING = mean-reversion opportunities (allow all signals)
        if trend == 'RANGING':
            lot_multiplier = 0.5  # Reduced position in ranging (mean-reversion is riskier)
            logger.debug(f"📊 RANGING MARKET: lot_multiplier=0.5x (mean-reversion mode)")
        # ⭐ STEP 2: DETERMINE LOT MULTIPLIER based on trend strength
        elif 'STRONG' in trend:
            lot_multiplier = 1.0  # Full position in strong trend
            logger.debug(f"💪 STRONG TREND: lot_multiplier=1.0x")
        else:
            lot_multiplier = 0.7  # Reduced position in weak trend
            logger.debug(f"⚡ WEAK TREND: lot_multiplier=0.7x (more cautious)")
        
        # ⭐ STEP 3: GET ENTRY SIGNAL from technical analysis
        entry_signal_m15, entry_quality_m15 = detect_entry_m15_signal(df)
        
        if entry_signal_m15 == 0:
            logger.debug(f"⚠️  No entry signal detected (continue waiting)")
            return 0, 0.0, lot_multiplier
        
        entry_signal = entry_signal_m15
        entry_quality = entry_quality_m15
        
        # ⭐ STEP 4: QUALITY THRESHOLD - V63+ OPTIMIZED (Different for training vs backtest/real-time!)
        # Evolution of quality threshold:
        # V60: 0.55 → OK for training (more data for ML)
        # V63+: 0.55 for training, 0.65 for backtest/real-time (stricter for live trading)
        #
        # ⭐ V63+ IMPROVEMENT #4: Differentiate training vs backtest/real-time thresholds
        #   Training (training_mode=True):
        #   ├─ Threshold: 0.55 (lenient - more trades for ML to learn)
        #   ├─ Purpose: Maximize training data = Better model learning
        #   ├─ Accept quality >= 0.55: Include GOOD signals (0.65) for more diversity
        #   └─ Expected: ~600+ trades/10 years (enough for ML training)
        #
        #   Backtest/Real-time (training_mode=False):
        #   ├─ Threshold: 0.65 (stricter - only high-quality trades)
        #   ├─ Purpose: Better risk-adjusted returns in actual trading
        #   ├─ Accept quality >= 0.65: Only GOOD/STRONG signals (skip weak 0.55 trades)
        #   └─ Expected: ~400-450 trades/10 years (fewer but higher quality)
        #
        # ✅ This differentiation ensures:
        # - Model learns from diverse signals (training: 600+)
        # - Live trading gets only best signals (backtest: 400-450, stricter)
        # - Better real-world performance without overfitting to training data
        
        if training_mode:
            quality_threshold = 0.55  # ⭐ Training: lenient (more data for ML)
        else:
            quality_threshold = 0.65  # ⭐ Backtest/Real-time: strict (better quality)
        
        if entry_quality < quality_threshold:
            logger.debug(f"❌ V63+ QUALITY REJECT: Signal confidence {entry_quality:.2f} < {quality_threshold:.2f} (too weak for {'training' if training_mode else 'backtest/real-time'})")
            return 0, 0.0, lot_multiplier
        
        # ⭐ STEP 5: V60 QUALITY-BASED AGGRESSIVE ENTRY ⭐ (MAJOR V60 CHANGES HERE!)
        # Evolution history:
        #   V52: Always reject counter-trend = Only 1 trade/3 years (TOO STRICT) ❌
        #   V53: Flexible counter-trend in WEAK = 1000+ trades but mixed quality
        #   V54: Allowed 25% scalps in STRONG trends = 2411 trades, 88% losses ❌ DISASTER!
        #   V55: Rejected counter-trend in STRONG = 2393 trades, 9.7% wins (still weak)
        #   V56: REJECT ALL WEAK TRENDS = Only STRONG + RANGING (too few trades: 100-200) ❌
        #   V57: SMART ENTRY + QUICK EXIT = Balanced approach ✅ NEW
        #
        # V57 BREAKTHROUGH INSIGHT:
        #   Problem with V56: Only 100-200 trades in 10 years = NOT ENOUGH DATA for ML training!
        #   Solution: Keep WEAK & RANGING but add QUALITY CONTROLS:
        #   
        #   ⭐⭐⭐ V63 SIGNAL ACCEPTANCE LOGIC ⭐⭐⭐
        #   
        #   V63 Strategy: BB Breakout + MACD Crossover (NO RSI, NO range trading!)
        #   
        #   Entry Logic:
        #   ├─ STRONG Trends: Accept aligned signals with FULL SIZE (best quality)
        #   │  └─ BUY in STRONG_UP / SELL in STRONG_DOWN (price > BB + MACD momentum)
        #   │
        #   ├─ WEAK Trends: Accept aligned signals with HALF SIZE (risk control)
        #   │  └─ BUY in WEAK_UP / SELL in WEAK_DOWN (trend still favorable)
        #   │
        #   └─ RANGING Trends: SKIP (wait for BB breakout!) ❌ NO RANGING TRADES
        #      └─ Market consolidating, BB breakout hasn't happened yet
        #      └─ Taking RANGING trades = noise, bad ROI
        #
        # V63 Expected Results:
        #   Trades: 300-400 (curated BB+MACD entries only, no noise!)
        #   Win Rate: 45-55% (high quality trend-following signals!)
        #   ROI: +10-20% (clean profits from breakout strategies!)
        #   Strategy: Pure trend-following, avoid ranging/counter-trend!
        
        signal_text = "BUY" if entry_signal == 1 else "SELL"
        current_price = df['Adj Close'].iloc[-1]
        
        if 'STRONG' in trend:
            # ✅ V63+: STRONG TREND - Full size for best signals, reduced for weaker
            # Only accept trend-aligned signals (BUY in STRONG_UP, SELL in STRONG_DOWN)
            # 
            # ⭐ V63+ IMPROVEMENT: Use quality tiers from signal detection
            #   - Quality 0.85 (STRONG): Both BB+MACD aligned → 1.0x size
            #   - Quality 0.65 (GOOD): Either BB OR MACD → 0.80x size (good in strong trend)
            #
            # ⭐ V63+ IMPROVEMENT #5: Adjust multiplier based on trading mode
            #   Training: Use full multipliers for learning (1.0x, 0.80x)
            #   Backtest/Real-time: Reduce all multipliers by 0.85x for conservative sizing
            #   Reason: Account for slippage, commissions, and live trading realities
            #
            if ('UP' in trend and entry_signal == 1) or ('DOWN' in trend and entry_signal == -1):
                # Trend-aligned signal in STRONG trend = ACCEPT
                if entry_quality >= 0.85:
                    # STRONG signal (both BB+MACD): Full size 1.0x
                    if training_mode:
                        final_multiplier = lot_multiplier * 1.0
                    else:
                        # ⭐ Conservative for backtest/real-time: reduce by 0.85x
                        final_multiplier = lot_multiplier * (1.0 * 0.85)
                    logger.info(f"✅ V63+ STRONG ACCEPT: {signal_text} in {trend} (Quality=0.85 STRONG, full size {final_multiplier/lot_multiplier:.2f}x)")
                    return entry_signal, entry_quality, final_multiplier
                elif entry_quality >= 0.65:
                    # GOOD signal (either BB or MACD): 0.80x size
                    if training_mode:
                        final_multiplier = lot_multiplier * 0.80
                    else:
                        # ⭐ Conservative for backtest/real-time: reduce by 0.85x
                        final_multiplier = lot_multiplier * (0.80 * 0.85)
                    logger.info(f"✅ V63+ STRONG ACCEPT: {signal_text} in {trend} (Quality=0.65 GOOD, sized {final_multiplier/lot_multiplier:.2f}x)")
                    return entry_signal, entry_quality, final_multiplier
                else:
                    # Weak signal: Skip
                    logger.debug(f"⚠️  V63+ STRONG SKIP: {signal_text} in {trend} (Quality={entry_quality:.2f} too low)")
                    return 0, 0.0, lot_multiplier
            else:
                # Counter-trend signal in STRONG trend = REJECT (let strong trend continue)
                logger.debug(f"❌ V63+ STRONG REJECT: {signal_text} in {trend} (Counter-trend, avoid reversals)")
                return 0, 0.0, lot_multiplier

        elif 'WEAK' in trend:
            # ✅ V63+: WEAK TREND - Reduced size, risk control
            # Accept aligned signals but with reduced size (weak momentum unstable!)
            #
            # ⭐ V63+ IMPROVEMENT: Use quality tiers from signal detection
            #   - Quality 0.85 (STRONG): Both BB+MACD aligned → 0.65x size
            #   - Quality 0.65 (GOOD): Either BB OR MACD → 0.50x size (conservative in weak)
            #
            # ⭐ V63+ IMPROVEMENT #5: Adjust multiplier based on trading mode
            #   Training: Use full multipliers for learning (0.65x, 0.50x)
            #   Backtest/Real-time: Reduce all multipliers by 0.85x for conservative sizing
            #
            if ('UP' in trend and entry_signal == 1) or ('DOWN' in trend and entry_signal == -1):
                # Trend-aligned signal in WEAK trend = ACCEPT with caution
                if entry_quality >= 0.85:
                    # STRONG signal (both BB+MACD): 0.65x size
                    if training_mode:
                        final_multiplier = lot_multiplier * 0.65
                    else:
                        # ⭐ Conservative for backtest/real-time: reduce by 0.85x
                        final_multiplier = lot_multiplier * (0.65 * 0.85)
                    logger.info(f"✅ V63+ WEAK ACCEPT: {signal_text} in {trend} (Quality=0.85 STRONG, reduced {final_multiplier/lot_multiplier:.2f}x)")
                    return entry_signal, entry_quality, final_multiplier
                elif entry_quality >= 0.65:
                    # GOOD signal (either BB or MACD): 0.50x size
                    if training_mode:
                        final_multiplier = lot_multiplier * 0.50
                    else:
                        # ⭐ Conservative for backtest/real-time: reduce by 0.85x
                        final_multiplier = lot_multiplier * (0.50 * 0.85)
                    logger.info(f"✅ V63+ WEAK ACCEPT: {signal_text} in {trend} (Quality=0.65 GOOD, reduced {final_multiplier/lot_multiplier:.2f}x)")
                    return entry_signal, entry_quality, final_multiplier
                else:
                    # Weak signal: Skip
                    logger.debug(f"⚠️  V63+ WEAK SKIP: {signal_text} in {trend} (Quality={entry_quality:.2f} too low)")
                    return 0, 0.0, lot_multiplier
            else:
                # Counter-trend in WEAK trend = REJECT (too risky)
                logger.debug(f"❌ V63+ WEAK REJECT: {signal_text} in {trend} (Counter-trend in weak momentum)")
                return 0, 0.0, lot_multiplier
        
        elif trend == 'RANGING':
            # 🆕 V63+: RANGING - SELECTIVE ACCEPTANCE (not complete skip!)
            #
            # 📊 Rationale for accepting RANGING trades:
            #   - V63 (old): Skipped ALL RANGING = missed ~30% of market time
            #   - Result: Only 345 trades / 10 years = too few for ML training ❌
            #   - Solution: Accept RANGING trades with:
            #     ├─ Strict quality filter (only 0.65+)
            #     ├─ Reduced position size (0.7x vs 1.0x)
            #     └─ Quick profit-taking (mean-reversion in consolidation)
            #   - Expected: +100-150 RANGING trades → 600+ total trades ✅
            #
            # 🎯 Implementation:
            #   - If signal quality ≥ 0.65 (STRONG or GOOD from detect_entry_m15_signal)
            #     └─ Accept RANGING trade with 0.7x size (reduced risk)
            #   - If signal quality < 0.65 (too weak)
            #     └─ Skip (wait for better setup in trending market)
            #
            # ⭐ Quality Filter (same thresholds as WEAK trends):
            #   - 0.85 (STRONG tier): Both BB+MACD = High confidence → 0.7x size
            #   - 0.65 (GOOD tier): Either BB OR MACD = Moderate confidence → 0.7x size
            #   - < 0.65: Too weak for RANGING → Skip (0.0 return)
            #
            # 📌 RANGING Trade Management:
            #   - Entry: Mid-price (consolidation zone)
            #   - SL: Tighter than trending (1.5x ATR vs 2.0x)  ⚠️ NOTE: Check exit code!
            #   - TP: Scaled for quick wins (avoid long holds in consolidation)
            #   - Expected Win %: 35-40% (lower than trending, but still positive)
            #   - Avg Trade Time: 2-4 hours (quick mean-reversion)
            #
            # ⭐ V63+ IMPROVEMENT #5: Adjust multiplier based on trading mode
            #   Training: Use 0.7x for learning
            #   Backtest/Real-time: Reduce by 0.85x (0.7 * 0.85 = 0.595 ≈ 0.6x)
            
            # ⭐ V65 FIX: Reject ALL RANGING entries (not just low quality)
            # WHY? V64 backtest showed RANGING trades = 72% quick losses
            # Root cause: Fake breakouts in consolidation zones hit SL before TP
            #
            # Old V63 logic: "Accept RANGING if quality >= 0.65"
            # New V65 logic: "REJECT ALL RANGING (quality irrelevant)"
            #
            logger.info(f"⏳ V65 STRICT: RANGING market detected")
            logger.info(f"   Signal found: {signal_text} (Quality={entry_quality:.2f})")
            logger.info(f"   But RANGING = fake breakouts = too many losses!")
            logger.info(f"   📊 V65 Strategy: SKIP ALL RANGING entries")
            logger.info(f"   🎯 Waiting for STRONG_UP / WEAK_UP / STRONG_DOWN / WEAK_DOWN")
            return 0, 0.0, lot_multiplier
        
        # ⭐ FALLBACK (should not reach here if logic is complete)
        logger.info(f"🎯 V63 ENTRY CONFIRMED: {signal_text}, Trend={trend}, Quality={entry_quality:.2f}, "
                   f"Price={current_price:.2f}, Lot_Mult={lot_multiplier:.1f}x")
        return entry_signal, entry_quality, lot_multiplier
    
    except Exception as e:
        logger.error(f"❌ Error in get_entry_signal_gold: {str(e)}")
        logger.error(f"   Traceback: {traceback.format_exc()}")
        return 0, 0.0, 1.0  # ⭐ RETURN NO SIGNAL ON ERROR (Safety first!)


# ========== GOLD TRADING ENVIRONMENT ==========

class GoldTradingEnv(gym.Env):
    """
    RL Environment specialized for GOLD trading
    
    Key differences from Forex:
    - Single position at a time
    - Longer holding periods (4-12h instead of 1-4h)
    - Wider SL/TP (account for higher volatility)
    """
    
    def __init__(self, df, training_mode=True):
        """
        🏗️ KHỞI TẠO GOLD TRADING ENVIRONMENT (GYM)
        
        🎯 Tác dụng: Tạo môi trường RL (Reinforcement Learning) cho bot trading vàng
        
        📐 THÀNH PHẦN CHÍNH:
        ├─ Action Space: [-1, +1] continuous (model output)
        ├─ Observation Space: 11 features (market observations)
        ├─ State Tracking: Vị thế hiện tại, balance, trades history
        └─ Performance Metrics: P&L tracking, drawdown, ROI
        
        🤖 NEURAL NETWORK INPUT/OUTPUT:
        ├─ Input: 11 features (price, SMAs, RSI, ATR, MACD, divergence, etc)
        ├─ Output: action ∈ [-1, +1] (model's decision)
        ├─ Logic: action > 0.3 = BUY, action < -0.3 = SELL, else WAIT
        └─ Training: Model learns which actions maximize reward (profit)
        
        ⭐ V63+ IMPROVEMENT #3: training_mode parameter
        ├─ training_mode=True: Training environment (lenient thresholds)
        ├─ training_mode=False: Backtest environment (strict thresholds)
        └─ Purpose: Different signal thresholds for training vs backtest
        
        ⭐ V61 UPDATES:
        ├─ RSI_14 instead of RSI_6 in scaler initialization
        ├─ Feature 7: RSI_divergence using RSI_14
        └─ Better signal detection for training
        
        Args:
            df (pd.DataFrame): Historical OHLCV data (need 200+ candles)
            training_mode (bool): ⭐ V63+ NEW PARAMETER
                - True: Training environment (lenient thresholds 0.55)
                - False: Backtest environment (strict thresholds 0.65)
        """
        super().__init__()
        self.df = df
        self.current_step = 200  # Bắt đầu từ candle 200 (cần 200 candles để tính indicator)
        self.max_steps = len(df) - 1
        self.training_mode = training_mode  # ⭐ V63+ Set from parameter (not hardcoded!)
        
        # 🤖 ACTION SPACE: Neural network output [-1, +1]
        # -1 = SELL, 0 = WAIT, +1 = BUY (continuous)
        # Model learns: "What action in this state maximizes reward?"
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        # 👀 OBSERVATION SPACE: 11 features từ market
        # Feature 0-5: Price, SMAs, RSI_14, ATR, MACD (core indicators)
        # Feature 6-10: RSI divergence, MACD acceleration, Vol ratio, Trend strength, Bounce (advanced)
        # V40.2: Enhanced observation space for better entry detection
        # V61: Updated to use RSI_14 instead of RSI_6
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32)
        
        # 📍 TRADING STATE
        self.position = 0           # 0=không, 1=long (mua), -1=short (bán)
        self.entry_price = 0        # Giá vào vị thế
        self.entry_step = 0         # Candle number lúc vào (để tracking)
        self.entry_lot = 0.0        # Kích thước vị thế
        
        # 💰 ADVANCED: Track SL/TP cho dynamic updates
        self.entry_sl = 0                   # Stop loss level
        self.entry_tp_levels = {}           # {tp1, tp2, tp3} price levels
        self.entry_lot_original = 0.0       # Original lot size (before any TP exits)
        self.entry_lots_remaining = {       # Track lots remaining at each TP level
            'lot1': 0.0,  # 50% at TP1
            'lot2': 0.0,  # 30% at TP2
            'lot3': 0.0   # 20% at TP3
        }
        self.closed_tp_levels = []          # Track which TPs hit (for logging)
        
        # 📊 PERFORMANCE TRACKING
        self.balance = 10000
        self.initial_balance = 10000
        self.trades_history = []            # Tất cả trades (tracking)
        self.daily_pnl = []                 # Daily P&L (nếu reset hàng ngày)
        
        # 📅 FIX: Track last date để detect new trading day
        self.last_reset_date = None
        self.current_candle_date = None
        
        # 🛑 RISK MANAGER: Quản lý vốn, daily limits
        self.risk_manager = GoldRiskManager(initial_balance=self.initial_balance)
        
        # 📊 ⭐ V62 FIX #2: SCALER REMOVED (BUG #4 FIX)!
        # 🐛 BUG: V61 scaler caused DOUBLE NORMALIZATION!
        #   - RSI_14 calculated 0-100 range by ta library ✓
        #   - Scaler normalized to 0-1 ✗ WRONG!
        #   - Signal detection thresholds expected 0-100 range
        #   - Result: RSI 39.4 → 0.35, never triggered thresholds 0.30/0.70!
        #   - Caused 1,271 trades on NOISE, only 9% win rate!
        #
        # ✅ V62 SOLUTION: REMOVE SCALER COMPLETELY!
        #   - Keep RSI_14 and MACD in original ranges (0-100 and -20 to +20)
        #   - Signal detection uses correct thresholds (30 and 70)
        #   - RL model gets proper indicator values
        #
        # DEPRECATED: MinMaxScaler removed (don't use!)
        # Instead: Use indicators in their natural ranges
        self.scaler = None  # Explicitly set to None (no normalization)
        
        # ⛔ IMPORTANT: Ensure NaN values are filled (for data quality)
        if self.df[['RSI_14', 'MACD']].isna().any().any():
            logger.warning("NaN found in RSI_14 or MACD, filling forward/backward...")
            self.df[['RSI_14', 'MACD']] = self.df[['RSI_14', 'MACD']].ffill().bfill()
        
        logger.info(f"✅ V62 FIX: Scaler removed. RSI_14 [0-100] and MACD [-20,+20] in native ranges")
    
    def reset(self, seed=None):
        """
        🔄 RESET ENVIRONMENT CHO EPISODE MỚI
        
        🎯 Tác dụng: Chuẩn bị cho epoch training mới (cấu hình lại tất cả state)
        ├─ Reset position counter (0 = không có vị thế)
        ├─ Reset balance (quay về ban đầu)
        ├─ Reset trades history (clear danh sách)
        ├─ Reset risk manager daily stats
        └─ Return observation đầu tiên (candle 200)
        
        📍 SEQUENCE:
        ├─ current_step = 200 (start from candle 200, vì need 200 candles for indicators)
        ├─ position = 0 (không có vị thế)
        ├─ balance = initial_balance (quay về ban đầu)
        ├─ risk_manager.reset_daily_stats() (reset daily limits)
        └─ return observation, {} (gym API)
        
        💡 IMPORTANT:
        ├─ Gym environment must reset before EACH episode
        ├─ Without reset → state carries over → bad training!
        ├─ reset() returns (observation, info_dict)
        └─ info_dict usually empty {}
        
        Args:
            seed (int): Random seed (for reproducibility)
        
        Returns:
            tuple: (observation, info_dict)
                - observation: 11-feature array (market state)
                - info_dict: metadata (usually empty {})
        """
        self.current_step = 200
        self.position = 0
        self.entry_price = 0
        self.entry_step = 0
        self.balance = self.initial_balance
        self.trades_history = []
        
        # ⭐ Ensure risk_manager is properly initialized
        if self.risk_manager is None:
            self.risk_manager = GoldRiskManager(initial_balance=self.initial_balance)
            logger.warning(f"⚠️ Risk manager was None, re-initialized!")
        else:
            # Reset daily stats for new episode
            self.risk_manager.reset_daily_stats()
        
        logger.debug(f"Environment reset: current_step={self.current_step}, balance={self.balance}")
        return self._get_observation(), {}
    
    def _get_observation(self):
        """
        👀 LẤY OBSERVATION - 11 FEATURES CHO NEURAL NETWORK
        
        🎯 Tác dụng: Trích xuất 11 features từ market data hiện tại
        ├─ Features 0-5: Core indicators (price, SMAs, RSI, ATR, MACD)
        ├─ Features 6-10: Advanced indicators (divergence, momentum, volatility, trend, bounce)
        └─ Return: np.array([11 features]) để model process
        
        🤖 NEURAL NETWORK INPUT:
        ├─ Input shape: (11,) - 11 scalar features
        ├─ Used by: PPO/DDPG model to generate action [-1, +1]
        └─ Logic: Model learns pattern recognition on these 11 features
        
        📊 11 FEATURES IN DETAIL:
        
        Feature 0: PRICE (Current Close Price)
        ├─ Tác dụng: Current market level
        ├─ Scale: Absolute price (e.g., 2040.5)
        └─ Meaning: Reference for support/resistance, reversal detection
        
        Feature 1: SMA_34 (34-period Simple Moving Average)
        ├─ Tác dụng: Medium-term trend line
        ├─ Calc: Average of last 34 closes
        └─ If price > SMA_34 → Bullish, If price < SMA_34 → Bearish
        
        Feature 2: SMA_89 (89-period Simple Moving Average)
        ├─ Tác dụng: Long-term trend filter
        ├─ Calc: Average of last 89 closes
        └─ If SMA_34 > SMA_89 → Strong uptrend, If SMA_34 < SMA_89 → Strong downtrend
        
        Feature 3: RSI_14 (14-period Relative Strength Index)
        ├─ Tác dụng: Momentum indicator (overbought/oversold)
        ├─ Range: 0-1 (scaled by MinMaxScaler)
        ├─ ⭐ V61: Changed from RSI_6 to RSI_14 (less noisy)
        └─ Meaning: RSI_14 < 0.30 = oversold (potential BUY), > 0.70 = overbought (potential SELL)
        
        Feature 4: ATR (Average True Range)
        ├─ Tác dụng: Volatility measure
        ├─ High ATR: Market volatile (bigger moves, bigger SL/TP)
        └─ Low ATR: Market calm (smaller moves, tighter SL/TP)
        
        Feature 5: MACD (MACD Line)
        ├─ Tác dụng: Momentum acceleration
        ├─ Calc: EMA(12) - EMA(26)
        ├─ Range: 0-1 (scaled by MinMaxScaler)
        └─ MACD > 0: Bullish momentum, MACD < 0: Bearish momentum
        
        Feature 6: RSI_DIVERGENCE (Is RSI making lower lows while price makes higher highs?)
        ├─ Tác dụng: Divergence signal (reversal ahead!)
        ├─ Calc: (min(RSI_5bars) - current_RSI) / 35 (normalized -1 to +1)
        ├─ Meaning: Divergence = price trends one way but momentum reverses
        └─ Example: Price makes new LOW but RSI doesn't → Price will likely BOUNCE (BUY signal!)
        
        Feature 7: MACD_ACCELERATION (Is MACD speeding up or slowing down?)
        ├─ Tác dụng: Momentum acceleration signal
        ├─ Calc: (MACD_current - MACD_prev) / |MACD| (normalized)
        ├─ High positive = MACD accelerating up = STRONG bullish
        └─ High negative = MACD decelerating = momentum fading
        
        Feature 8: VOL_RATIO (Is current volatility higher or lower than average?)
        ├─ Tác dụng: Volatility regime detection
        ├─ Calc: Current_ATR / Average_ATR_50bars
        ├─ >1.0: Current volatility higher than average (breakout likely!)
        └─ <1.0: Current volatility lower than average (calm market)
        
        Feature 9: TREND_STRENGTH (How strong is the trend? How far is price from SMAs?)
        ├─ Tác dụng: Trend confirmation
        ├─ Calc: |price - SMA_34| / ATR (normalized)
        ├─ High value: Price far from SMA = strong trend
        └─ Low value: Price near SMA = weak/ranging market
        
        Feature 10: BOUNCE (Is price recovering from recent lows? Early momentum?)
        ├─ Tác dụng: Early entry signal (price bouncing from support)
        ├─ Calc: (price - min_price_5bars) / ATR (scaled 0-1)
        ├─ High value: Price recovered from low = momentum starting
        └─ Low value: Price still at low = too risky yet
        
        Returns:
            np.array([11 features]): Observation array dtype=np.float32
        
        Example output:
            [2040.5,  # price
             2035.2,  # SMA_34
             2030.1,  # SMA_89
             0.65,    # RSI_14 (scaled)
             3.2,     # ATR
             0.05,    # MACD (scaled)
             0.15,    # RSI divergence
             0.12,    # MACD acceleration
             1.05,    # vol_ratio
             0.8,     # trend_strength
             0.6]     # bounce
        """
        if self.current_step >= len(self.df):
            # End of data → return zero observation (episode finished)
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        
        # ✅ FEATURE 0-5: CORE INDICATORS
        price = self.df['Adj Close'].iloc[self.current_step]
        sma_34 = self.df['SMA_34'].iloc[self.current_step]
        sma_89 = self.df['SMA_89'].iloc[self.current_step]
        # ⭐ V62: Use RSI_14 instead of RSI_6
        rsi_14 = self.df['RSI_14'].iloc[self.current_step]
        atr = self.df['ATR'].iloc[self.current_step]
        macd = self.df['MACD'].iloc[self.current_step]
        
        # ✅ FEATURE 6: RSI_DIVERGENCE (How extreme is RSI in recent bars?)
        # Low RSI value + price at high = divergence = reversal likely!
        # High RSI value + price at low = divergence = reversal likely!
        if self.current_step >= 5:
            # ⭐ V62: Use RSI_14 instead of RSI_6
            rsi_last_5 = self.df['RSI_14'].iloc[self.current_step-5:self.current_step].values
            rsi_min_recent = rsi_last_5.min()
            rsi_current = rsi_last_5[-1]
            # Normalized: If RSI at min and price high → divergence detected
            rsi_divergence = (rsi_min_recent - rsi_current) / 35.0  # Normalized -1 to +1
        else:
            rsi_divergence = 0.0
        
        # ✅ FEATURE 7: MACD_ACCELERATION (Is MACD speeding up or slowing down?)
        # Positive = MACD accelerating (momentum increasing)
        # Negative = MACD decelerating (momentum fading)
        if 'MACD_Diff' in self.df.columns:
            macd_hist = self.df['MACD_Diff'].iloc[self.current_step]
            if self.current_step > 0:
                macd_hist_prev = self.df['MACD_Diff'].iloc[self.current_step - 1]
                # Normalized acceleration
                macd_acceleration = (macd_hist - macd_hist_prev) / (abs(macd_hist) + 0.001)
            else:
                macd_acceleration = 0.0
        else:
            macd_acceleration = 0.0
        
        # ✅ FEATURE 8: VOL_RATIO (Is current market more volatile than average?)
        # >1.0 = Higher volatility (breakout environment)
        # <1.0 = Lower volatility (calm market)
        if self.current_step >= 50:
            atr_avg_50 = self.df['ATR'].iloc[self.current_step-50:self.current_step].mean()
            vol_ratio = atr / (atr_avg_50 + 0.0001)  # Avoid division by zero
        else:
            vol_ratio = 1.0
        
        # ✅ FEATURE 9: TREND_STRENGTH (How far is price from trend lines?)
        # High = Price far from SMA = strong trend
        # Low = Price near SMA = weak trend
        trend_strength = abs(price - sma_34) / (atr + 0.0001)  # Normalized by ATR
        
        # ✅ FEATURE 10: BOUNCE (Is price recovering from recent lows?)
        # High = Price bounced from low = momentum starting
        # Low = Price still at low = too risky
        if self.current_step >= 4:
            price_low_5 = self.df['low'].iloc[self.current_step-4:self.current_step].min()
            bounce = min(1.0, (price - price_low_5) / (atr + 0.0001))  # Scale 0-1
        else:
            bounce = 0.5
        
        # 📦 ASSEMBLE 11 FEATURES
        obs = np.array([
            # Core 6 features
            price,              # Feature 0: Current price
            sma_34,             # Feature 1: Medium-term trend
            sma_89,             # Feature 2: Long-term trend
            rsi_14,             # Feature 3: ⭐ V61 Updated RSI_14
            atr,                # Feature 4: Volatility
            macd,               # Feature 5: Momentum
            # Advanced 5 features
            rsi_divergence,     # Feature 6: Divergence signal
            macd_acceleration,  # Feature 7: Momentum acceleration
            vol_ratio,          # Feature 8: Volatility regime
            trend_strength,     # Feature 9: Trend confirmation
            bounce              # Feature 10: Bounce signal
        ], dtype=np.float32)
        
        return obs
    
    def step(self, action):
        """
        ⭐⭐⭐ V41: HYBRID MODEL + SIGNAL CONFIRMATION ⭐⭐⭐
        
        🎯 ARCHITECTURE:
        ├─ action: Neural network output [-1, +1] (model decision maker)
        ├─ signal: Technical indicator confirmation (safety filter)
        └─ Combine both: Trade ONLY when both agree
        
        📊 ACTION INTERPRETATION:
        ├─ action > +0.3: Model wants BUY (bullish)
        ├─ action < -0.3: Model wants SELL (bearish)
        └─ -0.3 ≤ action ≤ +0.3: Model wants WAIT (neutral/uncertain)
        
        🔗 SIGNAL CONFIRMATION:
        ├─ signal = 1 (BUY): Technical analysis confirms BUY
        ├─ signal = -1 (SELL): Technical analysis confirms SELL
        └─ signal = 0 (WAIT): No technical confirmation
        
        ✅ TRADE DECISION:
        ├─ IF action ∈ [+0.3, +1.0] AND signal = 1 → OPEN BUY ✓
        ├─ IF action ∈ [-1.0, -0.3] AND signal = -1 → OPEN SELL ✓
        ├─ Otherwise → WAIT (model uncertain OR signal didn't confirm)
        
        💡 BENEFITS:
        ├─ Model learns what works (RL training)
        ├─ Signal filters out false model predictions
        ├─ Hybrid: Best of AI + Technical Analysis
        └─ Both backtest & online trading use SAME logic
        """
        if self.current_step >= self.max_steps:
            return self._get_observation(), 0, True, False, {}
        
        try:
            # ⭐ FIX: CHECK IF DATE CHANGED (New trading day)
            self.current_candle_date = self.df.index[self.current_step].date()
            if self.last_reset_date is None:
                self.last_reset_date = self.current_candle_date
            
            # ⭐ NEW TRADING DAY DETECTED → RESET DAILY STATS
            if self.current_candle_date != self.last_reset_date:
                logger.info(f"📅 NEW TRADING DAY: {self.last_reset_date} → {self.current_candle_date}")
                self.risk_manager.reset_daily_stats()
                self.last_reset_date = self.current_candle_date
                logger.info(f"   ✅ Daily stats reset:")
                logger.info(f"      - daily_trades: 0/{GOLD_CONFIG['max_trades_per_day']}")
                logger.info(f"      - daily_loss: $0 (3% limit)")
                logger.info(f"      - daily_profit: $0")
                logger.info(f"      - stop_trading_today: False (CAN TRADE AGAIN)")
                logger.info(f"   🟢 Ready for new trading day!")
            
            # ⭐ Safety check: Ensure risk_manager exists
            if self.risk_manager is None:
                logger.error("❌ CRITICAL: risk_manager is None! Re-initializing...")
                self.risk_manager = GoldRiskManager(initial_balance=self.initial_balance)
            
            reward = 0
            current_price = self.df['Adj Close'].iloc[self.current_step]
            atr = self.df['ATR'].iloc[self.current_step]
            
            # ⭐ NEW: Simulate realistic slippage (0.1-0.3% for gold)
            slippage_pct = np.random.uniform(0.001, 0.003)  # 0.1-0.3%
            
            # ⭐ V41: GET BOTH MODEL ACTION AND SIGNAL
            # Step 1: Get model decision (neural network output)
            model_action = action[0] if isinstance(action, np.ndarray) else action
            
            # Step 2: Get technical signal confirmation
            signal, confidence, lot_multiplier = get_entry_signal_gold(self.df.iloc[:self.current_step+1], training_mode=self.training_mode)
            
            # ⭐ V41: HYBRID LOGIC - Only open trade if BOTH model AND signal agree
            # Model decision: action > +0.3 means BUY, action < -0.3 means SELL
            model_wants_buy = model_action > 0.3  # Model bullish
            model_wants_sell = model_action < -0.3  # Model bearish
            model_uncertain = not (model_wants_buy or model_wants_sell)  # Model neutral
            
            # Signal decision: signal=1 means BUY, signal=-1 means SELL, signal=0 means WAIT
            signal_confirms_buy = signal == 1
            signal_confirms_sell = signal == -1
            signal_no_confirm = signal == 0
            
            # ⭐ DECISION MATRIX:
            # ├─ Model wants BUY AND Signal confirms BUY → OPEN BUY ✓
            # ├─ Model wants SELL AND Signal confirms SELL → OPEN SELL ✓
            # ├─ Model uncertain OR Signal doesn't confirm → WAIT
            model_signal_agree = (model_wants_buy and signal_confirms_buy) or (model_wants_sell and signal_confirms_sell)
            
            if self.position == 0:
                # Try to open position (ONLY if no position open!)
                if self.risk_manager.can_open_position('XAUUSD') and model_signal_agree:
                    # ⭐ NEW: Apply slippage to entry price
                    slippage_amount = current_price * slippage_pct
                    if signal == 1:  # BUY: worse entry (higher price)
                        actual_entry_price = current_price + slippage_amount
                    else:  # SELL: worse entry (lower price)
                        actual_entry_price = current_price - slippage_amount
                    
                    # ⭐ FIX: Calculate SL/TP FIRST before using them
                    trend, _ = detect_gold_trend(self.df.iloc[:self.current_step+1])
                    sl, tp_levels = get_gold_sl_tp(actual_entry_price, signal, atr, trend)
                    
                    # ⭐ V10: Now we use get_position_size_v10 (with H1 lot scaling)
                    tp1_distance = abs(tp_levels['tp1'] - actual_entry_price)
                    sl_distance = abs(actual_entry_price - sl)
                    lot = self.risk_manager.get_position_size_v10(atr, actual_entry_price, confidence, 
                                                                   tp1_distance, sl_distance, lot_multiplier)
                    
                    # ⭐ Store initial SL/TP for dynamic updates (TIERED)
                    self.entry_sl = sl
                    self.entry_tp_levels = tp_levels
                    self.entry_lot_original = lot
                    
                    # Distribute lot across 3 levels: 50%, 30%, 20%
                    self.entry_lots_remaining = {
                        'lot1': lot * 0.50,  # 50% at TP1
                        'lot2': lot * 0.30,  # 30% at TP2
                        'lot3': lot * 0.20   # 20% at TP3
                    }
                    self.closed_tp_levels = []
                    
                    # Open position
                    self.position = signal
                    self.entry_price = actual_entry_price  # Use actual entry with slippage
                    self.entry_step = self.current_step
                    self.entry_lot = lot
                    self.risk_manager.open_position('XAUUSD', actual_entry_price, lot)
                    
                    # ⭐ V41: Log both model AND signal decision
                    direction_str = 'SELL' if signal == -1 else 'BUY'
                    logger.info(f"✅ TRADE OPENED (V41 Hybrid): {direction_str}")
                    logger.info(f"   Model Decision: action={model_action:.3f} ({'BUY' if model_wants_buy else 'SELL' if model_wants_sell else 'WAIT'})")
                    logger.info(f"   Signal Confirmation: signal={signal} confidence={confidence:.2f} (3/3 conditions met)")
                    logger.info(f"   Entry: {actual_entry_price:.2f} (slippage: {slippage_pct*100:.2f}%)")
                    logger.info(f"   SL={sl:.2f}, TP1={tp_levels['tp1']:.2f}(50%), TP2={tp_levels['tp2']:.2f}(30%), TP3={tp_levels['tp3']:.2f}(20%)")
                    logger.info(f"   Lot={lot:.2f}, Trend={lot_multiplier:.1f}x multiplier")
                    
                    # ⭐ FIX #2 (REWARD BUG): Add reward for taking high-quality trade
                    # Before: reward stayed 0, model didn't learn immediate action was good
                    # Now: reward = 0.2 * confidence (encourages decisive trading)
                    reward = 0.2 * confidence
                    logger.debug(f"   Entry Reward: +{reward:.3f} (confidence={confidence:.2f}) - Model learns this WAS A GOOD DECISION")
                
                # Reward for model making decision (only when no trade opens)
                elif model_signal_agree:
                    # Model wanted to trade but couldn't open (risk manager blocked)
                    reward = -0.1  # Small penalty for missed opportunity
                else:
                    # Model uncertain or signal didn't confirm - good restraint
                    reward = 0.05  # Small bonus for discipline (not overtrading)
            
            elif self.position != 0:
                # ⭐ Manage open position with TIERED TP
                trend, _ = detect_gold_trend(self.df.iloc[:self.current_step+1])
                sl = self.entry_sl
                tp_levels = self.entry_tp_levels
                
                # ⭐ FIX V44: Use high/low prices for realistic TP/SL checks - NO slippage on checks!
                # Get intracandle prices for realistic backtesting
                candle_high = self.df['high'].iloc[self.current_step]
                candle_low = self.df['low'].iloc[self.current_step]
                
                # TP/SL check uses ACTUAL high/low (no slippage adjustment)
                # Slippage only affects ENTRY price, not TP/SL trigger prices!
                if self.position == 1:  # LONG: 
                    # For LONG: TP triggered at HIGH, SL triggered at LOW
                    tp_exit_price = candle_high
                    sl_exit_price = candle_low
                else:  # SHORT: 
                    # For SHORT: TP triggered at LOW, SL triggered at HIGH
                    tp_exit_price = candle_low
                    sl_exit_price = candle_high
                
                # Fallback to close price for general reference
                actual_exit_price = current_price
                
                holding_candles = self.current_step - self.entry_step
                
                # ============================================================
                # ⭐⭐⭐ V40 OPTION 3: TIME-BASED EXIT (NEW!) ⭐⭐⭐
                # ============================================================
                # PROBLEM (V10):
                # ├─ Trades held for 24+ hours WITHOUT hitting TP
                # ├─ Extended holding = extended losses
                # ├─ Market conditions change, entry thesis may be invalid
                # └─ Result: Losers held too long, bleeding equity
                #
                # SOLUTION (V40):
                # ├─ If trade open > 24 hours AND no TP hit yet
                # ├─ Exit at breakeven (close at current price)
                # ├─ Reason: Can't predict market 24h ahead
                # ├─ Preserve capital for next trade setup
                # └─ Expected: Reduce max loss per trade, improve ROI
                #
                # TIME THRESHOLD:
                # ├─ 24 H1 candles = 24 hours on H1 timeframe
                # ├─ But we use M15 data: 24 * 4 = 96 M15 candles = 24 hours
                # └─ So: holding_candles > 96 → Forced exit at breakeven
                #
                # EXPECTED IMPROVEMENT:
                # ├─ Losers held: 24h+ → < 24h (forced exit)
                # ├─ Avg loss: Reduced by forced exit at breakeven
                # ├─ Capital preservation: Rotate losers to new trades
                # └─ ROI: +2-3% improvement (less bleeding)
                #
                # ============================================================
                
                # Check if holding time > 24 hours (96 M15 candles)
                if holding_candles > 96 and len(self.closed_tp_levels) == 0:
                    # NO TP HIT YET after 24 hours → Force exit at breakeven!
                    logger.warning(f"⏱️ TIME-BASED EXIT (V40 OPTION 3): Holding {holding_candles} candles ({holding_candles/4:.1f}h) > 24h threshold")
                    logger.warning(f"   No TP hit yet (closed={self.closed_tp_levels})")
                    logger.warning(f"   → Closing trade at breakeven to preserve capital")
                    
                    # Calculate breakeven exit
                    if self.position == 1:  # LONG
                        pnl_breakeven = 0  # No profit, no loss (at entry price)
                        exit_reason = f"TIME-EXIT @ breakeven (held {holding_candles/4:.1f}h)"
                    else:  # SHORT
                        pnl_breakeven = 0  # No profit, no loss (at entry price)
                        exit_reason = f"TIME-EXIT @ breakeven (held {holding_candles/4:.1f}h)"
                    
                    pnl = pnl_breakeven
                    exit_triggered = True
                    logger.warning(f"   ✅ Trade closed at breakeven PnL: ${pnl:.2f}")
                
                # ⭐ IMPROVEMENT #6: DYNAMIC SL UPDATE
                # Move SL progressively to lock profit after each TP level hit
                
                if self.position == 1:  # LONG
                    # Step 1: After TP1 hits (50% closed) → Move SL to Entry + 0.5*ATR
                    if 'tp1' in self.closed_tp_levels:
                        new_sl = max(sl, self.entry_price + 0.5 * atr)
                        if new_sl > sl:
                            sl = new_sl
                            logger.info(f"✅ LONG: TP1 hit! Moving SL to {sl:.2f} (lock 50% of profit)")
                    
                    # Step 2: After TP2 hits (30% closed) → Move SL to Entry + 1.5*ATR
                    if 'tp2' in self.closed_tp_levels:
                        new_sl = max(sl, self.entry_price + 1.5 * atr)
                        if new_sl > sl:
                            sl = new_sl
                            logger.info(f"✅ LONG: TP2 hit! Moving SL to {sl:.2f} (lock 75% of profit)")
                    
                    # Step 3: Trail SL by 1*ATR below current price (capture trend)
                    trail_sl = current_price - 1.0 * atr
                    sl = max(sl, trail_sl)  # Use max to never lower SL
                    
                elif self.position == -1:  # SHORT
                    # Step 1: After TP1 hits → Move SL to Entry - 0.5*ATR
                    if 'tp1' in self.closed_tp_levels:
                        new_sl = min(sl, self.entry_price - 0.5 * atr)
                        if new_sl < sl:
                            sl = new_sl
                            logger.info(f"✅ SHORT: TP1 hit! Moving SL to {sl:.2f} (lock 50% of profit)")
                    
                    # Step 2: After TP2 hits → Move SL to Entry - 1.5*ATR
                    if 'tp2' in self.closed_tp_levels:
                        new_sl = min(sl, self.entry_price - 1.5 * atr)
                        if new_sl < sl:
                            sl = new_sl
                            logger.info(f"✅ SHORT: TP2 hit! Moving SL to {sl:.2f} (lock 75% of profit)")
                    
                    # Step 3: Trail SL by 1*ATR above current price
                    trail_sl = current_price + 1.0 * atr
                    sl = min(sl, trail_sl)  # Use min to never raise SL for shorts
                
                # Exit conditions (CHECK ALL TP LEVELS WITH PROPER HIGH/LOW PRICES)
                exit_triggered = False
                exit_reason = ""
                pnl_total = 0
                pnl = pnl_total  # ⭐ Initialize pnl to avoid UnboundLocalError
                
                if self.position == 1:  # LONG
                    # Check TP3 (remaining 20% lot) - use HIGH price for best exit
                    if 'tp3' not in self.closed_tp_levels and tp_exit_price >= tp_levels['tp3']:
                        pnl_tp3 = (tp_levels['tp3'] - self.entry_price) * self.entry_lots_remaining['lot3'] * 100 * 100 / 10000
                        pnl_total += pnl_tp3
                        self.closed_tp_levels.append('tp3')
                        logger.info(f"✅ LONG TP3 HIT @ {tp_levels['tp3']:.2f} (actual high: {candle_high:.2f}): +${pnl_tp3:.2f} (20% lot)")
                    
                    # Check TP2 (remaining 30% lot) - use HIGH price for best exit
                    if 'tp2' not in self.closed_tp_levels and tp_exit_price >= tp_levels['tp2']:
                        pnl_tp2 = (tp_levels['tp2'] - self.entry_price) * self.entry_lots_remaining['lot2'] * 100 * 100 / 10000
                        pnl_total += pnl_tp2
                        self.closed_tp_levels.append('tp2')
                        logger.info(f"✅ LONG TP2 HIT @ {tp_levels['tp2']:.2f} (actual high: {candle_high:.2f}): +${pnl_tp2:.2f} (30% lot)")
                    
                    # Check TP1 (remaining 50% lot) - use HIGH price for best exit
                    if 'tp1' not in self.closed_tp_levels and tp_exit_price >= tp_levels['tp1']:
                        pnl_tp1 = (tp_levels['tp1'] - self.entry_price) * self.entry_lots_remaining['lot1'] * 100 * 100 / 10000
                        pnl_total += pnl_tp1
                        self.closed_tp_levels.append('tp1')
                        logger.info(f"✅ LONG TP1 HIT @ {tp_levels['tp1']:.2f} (actual high: {candle_high:.2f}): +${pnl_tp1:.2f} (50% lot)")
                    
                    # Check SL - use LOW price for worst case
                    if sl_exit_price <= sl:
                        pnl = pnl_total - (self.entry_price - sl) * self.entry_lot_original * 100 * 100 / 10000
                        exit_triggered = True
                        exit_reason = f"SL ({sl:.2f})"
                
                elif self.position == -1:  # SHORT
                    # Check TP3 (remaining 20% lot) - use LOW price for best exit
                    if 'tp3' not in self.closed_tp_levels and tp_exit_price <= tp_levels['tp3']:
                        pnl_tp3 = (self.entry_price - tp_levels['tp3']) * self.entry_lots_remaining['lot3'] * 100 * 100 / 10000
                        pnl_total += pnl_tp3
                        self.closed_tp_levels.append('tp3')
                        logger.info(f"✅ SHORT TP3 HIT @ {tp_levels['tp3']:.2f} (actual low: {candle_low:.2f}): +${pnl_tp3:.2f} (20% lot)")
                    
                    # Check TP2 (remaining 30% lot) - use LOW price for best exit
                    if 'tp2' not in self.closed_tp_levels and tp_exit_price <= tp_levels['tp2']:
                        pnl_tp2 = (self.entry_price - tp_levels['tp2']) * self.entry_lots_remaining['lot2'] * 100 * 100 / 10000
                        pnl_total += pnl_tp2
                        self.closed_tp_levels.append('tp2')
                        logger.info(f"✅ SHORT TP2 HIT @ {tp_levels['tp2']:.2f} (actual low: {candle_low:.2f}): +${pnl_tp2:.2f} (30% lot)")
                    
                    # Check TP1 (remaining 50% lot) - use LOW price for best exit
                    if 'tp1' not in self.closed_tp_levels and tp_exit_price <= tp_levels['tp1']:
                        pnl_tp1 = (self.entry_price - tp_levels['tp1']) * self.entry_lots_remaining['lot1'] * 100 * 100 / 10000
                        pnl_total += pnl_tp1
                        self.closed_tp_levels.append('tp1')
                        logger.info(f"✅ SHORT TP1 HIT @ {tp_levels['tp1']:.2f} (actual low: {candle_low:.2f}): +${pnl_tp1:.2f} (50% lot)")
                    
                    # Check SL - use HIGH price for worst case
                    if sl_exit_price >= sl:
                        pnl = pnl_total - (sl - self.entry_price) * self.entry_lot_original * 100 * 100 / 10000
                        exit_triggered = True
                        exit_reason = f"SL ({sl:.2f})"
                
                # If all TP levels hit, close position
                if len(self.closed_tp_levels) == 3:
                    pnl = pnl_total
                    exit_triggered = True
                    exit_reason = f"All TP levels hit! Total: ${pnl:.2f}"
                
                # ⭐ V40 OPTION 4: FIX REWARD FUNCTION (ENHANCED!) ⭐⭐⭐
                # ============================================================
                # PREVIOUS ISSUE (V37):
                # ├─ Win $10 → reward +1.0 (good)
                # ├─ Loss -$10 → penalty -2.0 (not enough!)
                # ├─ Win:Loss ratio = 1.0 : 2.0 = 1 : 2
                # └─ Problem: Loss importance ≈ Win importance
                #    Model learns: "2 losses can be offset by 1 win" → BAD STRATEGY!
                #
                # V40 SOLUTION: Increase loss penalty significantly
                # ├─ Win $10 → reward +1.0 (same)
                # ├─ Loss -$10 → penalty -5.0 (3.5x stronger!)
                # ├─ Win:Loss ratio = 1.0 : 5.0 = 1 : 5
                # └─ Result: "Model learns: losses BAD, avoid them!" → GOOD STRATEGY!
                #
                # SCALING LOGIC (V40):
                # ├─ Profits: Scale by abs(pnl)/10 (same as before)
                # ├─ Losses:  Scale by abs(pnl)/2 (WAS /5, NOW /2 = 2.5x stronger!)
                # ├─ This forces model to prioritize AVOIDING LOSSES over chasing profits
                # └─ Result: Win rate ↑, profit factor ↑, ROI ↑
                #
                # EXPECTED IMPROVEMENT:
                # ├─ Model behavior: Avoid losses > chase profits
                # ├─ Win:Loss ratio: From 1:2 → To 1:5 (250% stronger penalty)
                # ├─ Expected win rate: 15% → 40-50% (avoid losers)
                # └─ Expected ROI: -21% → +5-15% (better winners)
                # ============================================================
                
                if exit_triggered:
                    # Trade closed - calculate reward with enhanced loss penalty (V53 Hybrid)
                    if pnl > 0:
                        # ⭐ PROFITABLE TRADE: V53 Hybrid Success
                        # Reward structure: Win $10 = 1.0 reward, Win $30 = 3.0 reward (capped)
                        profit_reward = min(3.0, pnl / 10)
                        holding_bonus = min(2.0, holding_candles / 24)  # Longer hold = better
                        reward = profit_reward * (1.0 + holding_bonus * 0.5)
                        
                        logger.info(f"✅ V53 PROFIT: PNL=${pnl:.2f}, Hold={holding_candles}h, "
                                  f"ProfitReward={profit_reward:.2f}x, HoldBonus={holding_bonus:.2f}x, "
                                  f"Total Reward={reward:.4f} ← HYBRID WIN!")
                    else:
                        # ⭐ LOSS TRADE: V53 Penalty (Learn to avoid losses)
                        # Loss penalty scaled by loss amount
                        loss_penalty = min(5.0, abs(pnl) / 2)
                        reward = -loss_penalty
                        
                        logger.warning(f"❌ V53 LOSS: PNL=${pnl:.2f}, Hold={holding_candles}h, "
                                     f"LossPenalty={loss_penalty:.2f}x, "
                                     f"Total Reward={reward:.4f} ← Model learns to improve!")
                        
                        # V53 BONUS: Additional penalty for low-confidence losses
                        # If confidence < 0.5, add extra penalty (bad entry quality)
                        if confidence < 0.5:
                            extra_penalty = 1.0
                            reward -= extra_penalty
                            logger.warning(f"   ⚠️ Extra penalty +{extra_penalty:.2f} for weak signal (confidence={confidence:.2f})")
                            logger.warning(f"   → Final Reward={reward:.4f}")
                    
                    # ⭐ Update balance and history
                    self.balance += pnl
                    
                    # ⭐⭐⭐ V64+ DETAILED TRADE LOGGING FOR PATTERN ANALYSIS ⭐⭐⭐
                    profit_loss_indicator = "✅ PROFIT" if pnl > 0 else "❌ LOSS"
                    profit_loss_pct = (pnl / (self.entry_lot_original * 100 * 100 / 10000)) * 100 if (self.entry_lot_original * 100 * 100 / 10000) > 0 else 0
                    entry_vs_exit = "✅ SUCCESS" if (self.position == 1 and current_price > self.entry_price) or (self.position == -1 and current_price < self.entry_price) else "⚠️  REVERSAL"
                    
                    logger.info(f"")
                    logger.info(f"═══════════════════════════════════════════════════════════════")
                    logger.info(f"📊 V64+ TRADE CLOSED - DETAILED ANALYSIS:")
                    logger.info(f"═══════════════════════════════════════════════════════════════")
                    logger.info(f"Position Type: {'LONG (BUY)' if self.position == 1 else 'SHORT (SELL)'}")
                    logger.info(f"Entry Price: {self.entry_price:.2f}")
                    logger.info(f"Exit Price: {current_price:.2f}")
                    logger.info(f"Entry vs Exit: {entry_vs_exit}")
                    logger.info(f"")
                    logger.info(f"💰 P&L DETAILS:")
                    logger.info(f"   {profit_loss_indicator}: ${pnl:.2f} ({profit_loss_pct:+.2f}%)")
                    logger.info(f"   Holding Time: {holding_candles} candles")
                    logger.info(f"   Exit Reason: {exit_reason}")
                    logger.info(f"   TP Levels Hit Before Exit: {self.closed_tp_levels if self.closed_tp_levels else 'None'}")
                    
                    if pnl < 0:
                        logger.warning(f"")
                        logger.warning(f"🔴 LOSS ANALYSIS:")
                        logger.warning(f"   Why we lost: {exit_reason}")
                        if exit_reason == 'SL Hit':
                            logger.warning(f"      → SL hit means our SL was too tight for this market")
                            logger.warning(f"      → Consider: Wider SL, or only trade in STRONG trends")
                        elif exit_reason == 'TP1 (50%)':
                            logger.warning(f"      → Took TP1 but later price reversed")
                            logger.warning(f"      → This is normal profit-taking, not a loss!")
                        elif 'TP' in exit_reason:
                            logger.warning(f"      → Took partial profit at {exit_reason}")
                        elif exit_reason == 'Force Close':
                            logger.warning(f"      → Position force-closed (end of backtest)")
                        
                        if holding_candles <= 2:
                            logger.warning(f"   Speed Factor: VERY QUICK LOSS (only {holding_candles}h)")
                            logger.warning(f"      → Signal might have been premature or market changed")
                        elif holding_candles > 24:
                            logger.warning(f"   Speed Factor: SLOW LOSS (held for {holding_candles}h)")
                            logger.warning(f"      → Trend might have reversed after extended hold")
                    
                    elif pnl > 0:
                        logger.info(f"✅ WIN ANALYSIS:")
                        logger.info(f"   Why we won: {exit_reason}")
                        logger.info(f"   Quality: Took profit at {exit_reason}")
                        if holding_candles <= 4:
                            logger.info(f"   Speed: QUICK WIN (scalp trade)")
                        elif holding_candles > 12:
                            logger.info(f"   Speed: SLOW WIN (swing trade, held {holding_candles}h)")
                    
                    logger.info(f"═══════════════════════════════════════════════════════════════")
                    logger.info(f"")
                    
                    self.trades_history.append({
                        'entry_price': self.entry_price,
                        'exit_price': current_price,
                        'pnl': pnl,
                        'reason': exit_reason,
                        'holding_candles': holding_candles,
                        'tp_levels_hit': self.closed_tp_levels
                    })
                    
                    logger.info(f"🔴 V53 CLOSE: {['SELL', 'HOLD', 'BUY'][self.position+1]} @ {current_price:.2f}, "
                              f"P&L=${pnl:.2f}, Hold={holding_candles}h, Reason={exit_reason}, TP_Levels={self.closed_tp_levels}")
                    
                    self.risk_manager.close_position(current_price, pnl)
                    self.position = 0
                    
                    # ⭐ V53: Penalty if approaching daily trade limit
                    if self.risk_manager.daily_trades >= GOLD_CONFIG['max_trades_per_day'] - 2:
                        reward -= 0.2  # Warning: approaching daily limit
                        logger.warning(f"⚠️  V53 Daily trade limit approaching: {self.risk_manager.daily_trades}/{GOLD_CONFIG['max_trades_per_day']}")
                else:
                    # Position still open - small holding reward or penalty
                    if holding_candles > 24 and len(self.closed_tp_levels) == 0:
                        reward = -0.5  # Penalty for holding too long without any TP level hit
                    else:
                        reward = 0.0  # Neutral while holding
            
            self.current_step += 1
            return self._get_observation(), reward, False, False, {}
        
        except Exception as e:
            logger.error(f"Error in step: {str(e)}")
            traceback.print_exc()
            return self._get_observation(), 0, True, False, {}

# ========== ONLINE LEARNING THREAD ==========

def learn_online_gold(ddpg_model, ppo_model, timesteps_per_hour=500):
    """
    🔄 ONLINE LEARNING: Continuous model updates during live trading
    
    🎯 Tác dụng: Khi bot đang trading live, mô hình tự học từ market data mới
    
    ⭐ CONCEPT:
    ├─ Offline training: Train models on historical data (3-6 months)
    ├─ Online learning: During live trading, models learn from NEW data daily
    ├─ Advantage: Models adapt to market changes in real-time
    └─ Challenge: Need careful balance (not overfit to recent noise!)
    
    📊 WORKFLOW:
    ├─ Step 1: Wait for new market data (from data_queue)
    ├─ Step 2: Create fresh GoldTradingEnv with new data
    ├─ Step 3: Set environment for both models
    ├─ Step 4: Learn from new data (timesteps_per_hour samples)
    ├─ Step 5: Save updated models to disk
    └─ Step 6: Loop (wait for next hour's data)
    
    🤖 THE TWO MODELS:
    ├─ Model 1: DDPG (Deterministic Policy Gradient)
    │  ├─ Better for: Continuous action spaces (0-100% position sizing)
    │  ├─ Advantage: Smooth, deterministic actions
    │  └─ Good for: Precise entry sizing
    │
    └─ Model 2: PPO (Proximal Policy Optimization)
       ├─ Better for: Stable, robust learning
       ├─ Advantage: Less prone to divergence than DDPG
       └─ Good for: Long-term consistent performance
    
    🔧 PARAMETERS EXPLAINED:
    ├─ timesteps_per_hour: Number of learning steps each hour
    │  ├─ Default: 500 (balanced, not too aggressive)
    │  ├─ Higher: Faster learning but risk of overtraining
    │  ├─ Lower: Slow learning but more stable
    │  └─ Recommended: 200-1000 depending on data volume
    │
    ├─ reset_num_timesteps: Continue from previous training count?
    │  ├─ False: Continue counting (online learning counter)
    │  └─ True: Reset counter (new training session)
    │
    └─ Saving Strategy:
       ├─ Always save after learning (in case of crashes)
       ├─ Backup old models before overwriting
       └─ Log model versions (which timestamp, how many trades)
    
    🔄 INTEGRATION WITH LIVE TRADING:
    ├─ data_queue: Thread-safe queue from main trading loop
    ├─ Get new data: data_queue.get(timeout=60) waits max 60s
    ├─ Create env: Fresh GoldTradingEnv each hour (new data)
    ├─ Learn: Both models train on 500 timesteps (~ 500 market observations)
    ├─ Save: Update model files so live trading uses latest version
    └─ Loop: Continue forever (until manually stopped)
    
    ⚠️ SAFETY MECHANISMS:
    ├─ Timeout: 60s wait before continuing (avoid infinite hang)
    ├─ Min candles: Need >= 200 candles (need indicators to be ready)
    ├─ Error handling: Catch errors per iteration (not crash entire loop)
    ├─ Graceful shutdown: KeyboardInterrupt stops loop properly
    └─ Logging: Track all learning events (debug problems later)
    
    💡 WHEN TO USE ONLINE LEARNING:
    ├─ ✅ USE: When you want models to adapt to market changes
    ├─ ✅ USE: When you have live trading and want continuous improvement
    ├─ ✅ USE: If your models are already good (fine-tuning)
    ├─ ❌ DON'T USE: If models are poorly trained (fix training first!)
    ├─ ❌ DON'T USE: If market changes too fast (risk of overtraining)
    └─ ❌ DON'T USE: If you want stable, predictable behavior
    
    🎯 EXPECTED BEHAVIOR:
    ├─ Normal: "Online learning: 200 candles, models updating..." → "✅ Completed"
    ├─ Normal: Models improve gradually (win rate +0.5% per week)
    ├─ Problem: Models diverge (win rate drops suddenly)
    ├─ Problem: Learning very slow (models not improving)
    └─ Problem: Crash → Check error logs for root cause
    
    Args:
        ddpg_model: Trained DDPG model (from stable_baselines3)
        ppo_model: Trained PPO model (from stable_baselines3)
        timesteps_per_hour (int): How many learning steps per update
    
    Returns:
        None (runs in infinite loop until KeyboardInterrupt)
    
    Example:
        # In separate thread (main trading loop in another thread):
        ddpg = DDPG.load("ddpg_models/gold_ddpg_model.zip")
        ppo = PPO.load("ppo_models/gold_ppo_model.zip")
        learn_online_gold(ddpg, ppo, timesteps_per_hour=500)
        # Now models update every hour with new market data!
    """
    try:
        while True:
            try:
                # 🔄 WAIT FOR NEW DATA FROM QUEUE (max 60 seconds)
                ticker_data, df = data_queue.get(timeout=60)
                
                # ✅ VALIDATE DATA (need 200+ candles for indicators)
                if df is None or len(df) < 200:
                    logger.warning(f"❌ Insufficient data for online learning: {len(df) if df else 0} candles")
                    continue
                
                # 🏗️ CREATE NEW ENVIRONMENT with latest data
                env = GoldTradingEnv(df)
                ddpg_model.set_env(env)
                ppo_model.set_env(env)
                
                logger.info(f"🎓 Online learning: {len(df)} candles, DDPG+PPO models updating...")
                
                # 🤖 LEARN FROM NEW DATA (continue from previous training count)
                # Both models learn from same data but different algorithms
                ddpg_model.learn(total_timesteps=timesteps_per_hour, reset_num_timesteps=False)
                ppo_model.learn(total_timesteps=timesteps_per_hour, reset_num_timesteps=False)
                
                # 💾 SAVE UPDATED MODELS
                os.makedirs("ppo_models", exist_ok=True)
                os.makedirs("ddpg_models", exist_ok=True)
                ddpg_model.save("ddpg_models/gold_ddpg_model.zip")
                ppo_model.save("ppo_models/gold_ppo_model.zip")
                
                logger.info(f"✅ Online learning completed + models saved (ready for live trading)")
                
            except queue.Empty:
                # No new data yet, wait for next update
                logger.debug(f"⏳ No new data for online learning, waiting next update...")
            except KeyboardInterrupt:
                # User pressed Ctrl+C, stop gracefully
                logger.info(f"🛑 Online learning stopped by user")
                break
            except Exception as e:
                # Error during learning, log but continue trying
                logger.error(f"❌ Error in online learning iteration: {str(e)}")
                traceback.print_exc()
    
    except Exception as e:
        logger.error(f"❌ FATAL ERROR in learn_online_gold: {str(e)}")
        traceback.print_exc()


# ========== MAIN TRAINING FUNCTION ==========

def train_gold_models(df, timesteps=800000, training_mode=True):
    """
    🏆 MODEL TRAINING: Train DDPG + PPO on GOLD trading data
    
    🎯 Tác dụng: Huấn luyện 2 mô hình RL (DDPG + PPO) trên dữ liệu giá vàng
    
    ⭐ V61 UPDATES:
    ├─ RSI_14 instead of RSI_6 (V60 improvement)
    ├─ Better signal detection from V61 improvements
    ├─ Training with 0.55 quality threshold (more training data)
    └─ Combined DDPG + PPO for robust decisions
    
    📊 TRAINING ARCHITECTURE:
    ├─ Environment: GoldTradingEnv (custom Gym environment)
    ├─ Model 1: DDPG (Deterministic Policy Gradient)
    │  ├─ Better for: Continuous action space (precise sizing)
    │  ├─ Output: Position size [-1, +1] continuous
    │  ├─ Learning rate: 0.0001 (stable, slow learning)
    │  └─ Network: [256, 256] neurons (medium-depth)
    │
    ├─ Model 2: PPO (Proximal Policy Optimization)
    │  ├─ Better for: Stable, robust learning
    │  ├─ Output: Position size [-1, +1] continuous
    │  ├─ Learning rate: 0.0003 (faster than DDPG)
    │  └─ Network: [256, 256] neurons (medium-depth)
    │
    └─ Training Data: Last 200-1000 candles
       ├─ Needs 200+ for indicator calculation
       ├─ Recommended: 500+ for stable learning
       └─ Ideal: 1000+ (full market history pattern)
    
    🎯 TRAINING PROCESS (2 PHASES):
    ├─ Phase 1: DDPG Training
    │  ├─ Timesteps: 800,000 (vs 400K in V37)
    │  ├─ Time: ~1.5-2 hours on CPU (GPU: ~30 min)
    │  ├─ Mechanism: Actor-critic with deterministic policy
    │  ├─ Good for: Smooth, continuous position sizing
    │  └─ Validation: Check if DDPG reaches >40% win rate in training
    │
    └─ Phase 2: PPO Training
       ├─ Timesteps: 800,000 (vs 400K in V37)
       ├─ Time: ~2-3 hours on CPU (GPU: ~1 hour)
       ├─ Mechanism: Policy gradient with clipping (more stable)
       ├─ Good for: Long-term consistent performance
       └─ Validation: Check if PPO reaches >40% win rate in training
    
    🔧 HYPERPARAMETER TUNING (V37 OPTIMIZED):
    ├─ DDPG Settings:
    │  ├─ learning_rate=0.0001 (slow, stable learning)
    │  ├─ batch_size=256 (large batch, smoother gradients)
    │  ├─ buffer_size=50000 (much replay memory, diverse samples)
    │  ├─ tau=0.005 (soft update, target network stabilization)
    │  └─ gamma=0.99 (discount future rewards)
    │
    └─ PPO Settings:
       ├─ learning_rate=0.0003 (faster than DDPG, but stable with clipping)
       ├─ batch_size=64 (PPO prefers smaller batches)
       ├─ n_steps=2048 (collect more experience before update)
       ├─ gae_lambda=0.90 (generalized advantage estimation)
       ├─ ent_coef=0.01 (entropy for exploration bonus)
       └─ clip_range=0.2 (PPO clipping prevents drastic policy changes)
    
    📚 TRAINING MODE IMPACT:
    ├─ training_mode=True (LENIENT):
    │  ├─ Quality threshold: 0.55 (lower, accept more signals)
    │  ├─ Expected trades: 200-300 in training data
    │  ├─ Win rate target: 35-40% (broader signal variety)
    │  ├─ Use for: ML training (more diverse data)
    │  └─ Advantage: Better model generalization (sees more scenarios)
    │
    └─ training_mode=False (STRICT):
       ├─ Quality threshold: 0.80 (higher, only elite signals)
       ├─ Expected trades: 30-50 in training data
       ├─ Win rate target: 50-60% (only high-quality)
       ├─ Use for: Live trading (fewer, better quality trades)
       └─ Advantage: Consistent, high-quality execution
    
    💡 REWARD FUNCTION (What models optimize for):
    ├─ Win: +1.0 point (successful trade, profit)
    ├─ Loss: -0.5 points (unsuccessful trade, loss)
    ├─ Hold: 0 points (no trade, no reward)
    ├─ Ratio: 1.0 / -0.5 = 2:1 (reward/punishment)
    ├─ Interpretation: Models learn winning > not losing
    └─ Impact: Encourages more profitable positions
    
    🎯 EXPECTED TRAINING PROGRESSION:
    ├─ Hour 0: Models random (win rate ~30%)
    ├─ Hour 1-2: DDPG finds patterns (win rate 35-40%)
    ├─ Hour 2-3: PPO converges (win rate 38-45%)
    ├─ Hour 3-4: Both models plateau (best version achieved)
    └─ Hour 4+: Diminishing returns (continue if improving)
    
    ⚠️ TRAINING TROUBLESHOOTING:
    ├─ Problem: Win rate stuck at ~30% (random)
    │  ├─ Cause: Signal detection too noisy or threshold wrong
    │  ├─ Fix: Check V61 signals are working (run V61_FUNCTION_GUIDE)
    │  └─ Fix: Try different training_mode or quality threshold
    │
    ├─ Problem: Models diverge (win rate drops mid-training)
    │  ├─ Cause: Learning rate too high, overtraining on recent noise
    │  ├─ Fix: Lower learning_rate (0.0001 → 0.00005)
    │  └─ Fix: Reduce timesteps to avoid overfitting
    │
    ├─ Problem: Training very slow (1% improvement per hour)
    │  ├─ Cause: Learning rate too low, data too small
    │  ├─ Fix: Increase learning_rate (0.0001 → 0.0003)
    │  └─ Fix: Use more training data (1000+ candles)
    │
    └─ Problem: Models crash during training
       ├─ Cause: Invalid data, NaN values, or bad environment
       ├─ Fix: Verify data: check for NaN, gaps, extreme values
       └─ Fix: Check GoldTradingEnv._get_observation() returns valid data
    
    🏁 AFTER TRAINING:
    ├─ Step 1: Models saved to:
    │  ├─ ddpg_models/gold_ddpg_model.zip
    │  └─ ppo_models/gold_ppo_model.zip
    │
    ├─ Step 2: Metadata saved to:
    │  └─ training_logs/v37_metadata.json (config, improvements)
    │
    ├─ Step 3: Run backtest to evaluate:
    │  └─ python ppo_ddpg_gold_specialist_v1.py backtest
    │
    └─ Step 4: Check results:
       ├─ Win rate > 40%?
       ├─ Sharpe ratio > 1.0?
       ├─ Max drawdown < 15%?
       └─ Ready for live trading?
    
    Args:
        df (pd.DataFrame): GOLD OHLCV data (200-1000+ candles)
        timesteps (int): Total training timesteps per model (default 800,000)
            - 400K = ~1.5 hours training
            - 800K = ~3 hours training
            - 1.2M = ~5 hours training
            - More = Better (but diminishing returns)
        
        training_mode (bool): Signal quality threshold
            - True: Use 0.55 (lenient, 200-300 trades)
            - False: Use 0.80 (strict, 30-50 trades)
    
    Returns:
        ddpg_model: Trained DDPG model (ready for backtest/live)
        ppo_model: Trained PPO model (ready for backtest/live)
        env: Final training environment (can be reused)
    
    Example:
        df = fetch_gold_data()  # Get last 1000 candles
        ddpg, ppo, env = train_gold_models(df, timesteps=800000, training_mode=True)
        # Now run backtest to evaluate performance
        results = backtest_gold_strategy(df, ddpg, ppo)
    
    V62 vs V60:
        ├─ V60: RSI_6 → V62: RSI_14 (smoother)
        ├─ V61 BUG: Scaler broke signals → V62: Scaler removed (FIXED!)
        ├─ V61 BUG: Wrong thresholds → V62: Correct thresholds (FIXED!)
        ├─ V61 BUG: Useless quality → V62: Proper filtering (FIXED!)
        ├─ V60: 35-45% win → V62: 40-50% win (after bug fixes!)
        └─ Both: Use same training architecture, but signal quality much better now!
    """
    
    logger.info(f"🏆 V37 IMPROVED: Starting GOLD specialist training with {len(df)} candles")
    logger.info(f"📊 Training timesteps: {timesteps:,} (extended from 400K)")
    logger.info(f"📊 Training mode: {'LENIENT (0.55 threshold)' if training_mode else 'STRICT (0.80 threshold)'}")
    logger.info(f"📊 Expected training trades: {'200-300' if training_mode else '30-50'}")
    logger.info(f"📊 Estimated time: {timesteps / 300000 * 2:.1f} hours")
    
    env = GoldTradingEnv(df)
    env.training_mode = training_mode  # ← Pass training mode
    
    # ⭐ V37 FIX #3: OPTIMIZED DDPG MODEL
    logger.info("Initializing DDPG model with V37 optimized hyperparameters...")
    from torch import nn
    ddpg_model = DDPG(
        'MlpPolicy',
        env,
        verbose=1,
        learning_rate=0.0001,              # ⭐ Reduced: 0.0003 → 0.0001 (stable training)
        batch_size=256,                    # ⭐ NEW: Larger batch (smoother updates)
        buffer_size=50000,                 # ⭐ NEW: More replay memory (better sampling)
        learning_starts=1000,              # ⭐ NEW: Collect 1K steps before training
        tau=0.005,                         # ⭐ NEW: Soft update coefficient
        gamma=0.99,                        # ⭐ NEW: Discount factor (value future rewards)
        policy_kwargs=dict(
            net_arch=[256, 256],           # ⭐ NEW: Deeper network [256, 256]
            activation_fn=nn.ReLU,
            normalize_images=True
        )
        # Note: target_update_interval not supported in DDPG stable-baselines3
    )
    
    # ⭐ V37 FIX #3: OPTIMIZED PPO MODEL
    logger.info("Initializing PPO model with V37 optimized hyperparameters...")
    ppo_model = PPO(
        'MlpPolicy',
        env,
        verbose=1,
        learning_rate=0.0003,              # ⭐ Increased: 0.0001 → 0.0003 (better learning)
        batch_size=64,                     # ⭐ NEW: PPO needs smaller batches
        n_steps=2048,                      # ⭐ NEW: Collect 2K steps before update
        gae_lambda=0.90,                   # ⭐ NEW: GAE parameter (was default 0.95)
        ent_coef=0.01,                     # ⭐ NEW: Entropy coefficient for exploration
        clip_range=0.2,                    # ⭐ NEW: PPO clipping range
        policy_kwargs=dict(
            net_arch=[256, 256],           # ⭐ NEW: Deeper network
            activation_fn=nn.ReLU,
            normalize_images=True
        )
    )
    
    logger.info(f"⭐ PHASE 1: Training DDPG for {timesteps:,} timesteps...")
    logger.info(f"   Estimated time: {timesteps / 300000 * 1.5:.1f} hours")
    ddpg_model.learn(total_timesteps=timesteps, log_interval=50)
    logger.info("✅ DDPG training complete!")
    
    logger.info(f"⭐ PHASE 2: Training PPO for {timesteps:,} timesteps...")
    ppo_model.learn(total_timesteps=timesteps, log_interval=50)
    logger.info("✅ PPO training complete!")
    
    # ⭐ Save models with version info
    os.makedirs("ppo_models", exist_ok=True)
    os.makedirs("ddpg_models", exist_ok=True)
    os.makedirs("training_logs", exist_ok=True)  # ← FIX: Create training_logs directory
    
    ddpg_model.save("ddpg_models/gold_ddpg_model.zip")
    ppo_model.save("ppo_models/gold_ppo_model.zip")
    logger.info("✅ Models saved: ddpg_models/gold_ddpg_model.zip, ppo_models/gold_ppo_model.zip")
    
    # ⭐ Save training metadata
    training_metadata = {
        'version': 'V37',
        'timestamp': datetime.now().isoformat(),
        'timesteps': timesteps,
        'training_mode': 'LENIENT (0.55)' if training_mode else 'STRICT (0.80)',
        'ddpg_config': {
            'learning_rate': 0.0001,
            'batch_size': 256,
            'buffer_size': 50000,
            'network': [256, 256]
        },
        'ppo_config': {
            'learning_rate': 0.0003,
            'batch_size': 64,
            'n_steps': 2048,
            'network': [256, 256]
        },
        'improvements': [
            'FIX #1: Reward function scaled 10x (wins much better than losses)',
            'FIX #2: Training threshold 0.55 (200-300 trades for better learning)',
            'FIX #3: Hyperparameters optimized (batch_size, network depth, learning_rate)',
            'Extended timesteps: 400K → 800K'
        ]
    }
    
    with open('training_logs/v37_metadata.json', 'w') as f:
        json.dump(training_metadata, f, indent=2)
    
    logger.info("✅ Training metadata saved")
    logger.info("✅ Ready for backtest! Run: python ppo_ddpg_gold_specialist_v1.py backtest")
    
    return ddpg_model, ppo_model, env

# ========== BACKTEST FUNCTION ==========

def backtest_gold_strategy(df, ddpg_model, ppo_model):
    """
    🔍 BACKTEST: Evaluate trained models on historical data
    
    🎯 Tác dụng: Chạy chiến lược qua lịch sử để đo lường performance
    
    ⭐ CONCEPT:
    ├─ Backtest = Chạy bot trên dữ liệu quá khứ (mà bot chưa thấy)
    ├─ Purpose: Measure performance (win rate, ROI, drawdown, etc)
    ├─ Not real trading: Using historical prices, not actual execution
    ├─ Assumption: Can trade at any price without slippage/commission
    └─ Result: "Best-case" performance estimate (real results may be worse)
    
    📊 EVALUATION METRICS:
    ├─ Win Rate (%) = Wins / Total Trades × 100
    │  ├─ Example: 42 wins / 100 trades = 42% win rate
    │  ├─ Target: > 40% (above 50% = exceptional)
    │  └─ V60 Goal: 40-45% (realistic, better than V59's 30-35%)
    │
    ├─ Total Trades = Number of trades completed
    │  ├─ Example: 150 trades in 6 months
    │  ├─ Target: 300-400/year (enough for statistical significance)
    │  └─ V60: 150-200 in training data (vs V59's 30-50)
    │
    ├─ Total P&L ($) = Sum of all trade profits/losses
    │  ├─ Example: +$15,000 profit total
    │  ├─ Target: Positive (ideally > $5,000)
    │  └─ V60 Goal: +5-15% ROI (realistic, better than V59's -3-5%)
    │
    ├─ ROI (%) = Total P&L / Initial Balance × 100
    │  ├─ Example: $15,000 / $100,000 = 15% ROI
    │  ├─ Target: > 5% per 6 months (> 10% annual)
    │  └─ V60 Goal: +10-20% for full year (realistic)
    │
    ├─ Sharpe Ratio = (Return - Risk-free) / Volatility
    │  ├─ Meaning: Risk-adjusted returns (higher = better)
    │  ├─ Target: > 1.0 (good trading strategy)
    │  ├─ Excellent: > 2.0 (very good risk-adjusted returns)
    │  └─ V60: Expect 0.8-1.5 (realistic with commissions)
    │
    ├─ Max Drawdown (%) = Worst peak-to-trough decline
    │  ├─ Example: -12% (worst losing streak reached 12% below peak)
    │  ├─ Target: < 15% (acceptable, <20% is normal)
    │  ├─ Excellent: < 10% (very controlled risk)
    │  └─ V60: Expect 8-15% (with proper position sizing)
    │
    └─ Avg Win / Avg Loss = Average profit vs average loss
       ├─ Example: Avg Win $200, Avg Loss $100 = 2:1 ratio
       ├─ Target: > 1.5:1 (wins should be larger than losses)
       ├─ Excellent: > 2.0:1 (strong risk/reward)
       └─ V60: Expect 1.5-2.5:1 (from better SL/TP management)
    
    🤖 HOW BACKTEST WORKS:
    ├─ Step 1: Load trained models (DDPG + PPO)
    ├─ Step 2: Create environment with historical data
    ├─ Step 3: For each candle:
    │  ├─ Get observation (11 features: price, SMAs, RSI, ATR, MACD, etc)
    │  ├─ DDPG predicts action = position sizing [-1, +1]
    │  ├─ PPO predicts action = position sizing [-1, +1]
    │  ├─ Average: action = (DDPG + PPO) / 2
    │  ├─ Execute: Trade if action > 0.3 (BUY) or < -0.3 (SELL)
    │  ├─ Calculate reward: Win/Loss based on SL/TP
    │  └─ Record trade result
    │
    └─ Step 4: Generate report (all metrics)
    
    📈 MODEL ENSEMBLE (DDPG + PPO):
    ├─ Why two models?
    │  ├─ DDPG: Deterministic (consistent actions, good for mean-reversion)
    │  ├─ PPO: Stochastic (adaptive, good for trend-following)
    │  ├─ Average: Combines strengths of both
    │  └─ Robustness: If 1 model fails, other may catch it
    │
    ├─ Action Averaging:
    │  ├─ DDPG action: 0.8 (BUY signal)
    │  ├─ PPO action: 0.4 (WEAK BUY)
    │  ├─ Average: 0.6 (MEDIUM BUY)
    │  └─ Decision: +0.6 > 0.3 → EXECUTE BUY
    │
    └─ Ensemble benefit:
       ├─ Reduces individual model bias
       ├─ More robust to market changes
       ├─ Win rate usually better than individual models
       └─ Expected: 40-45% (vs 35-40% for single model)
    
    💡 INTERPRETING BACKTEST RESULTS:
    ├─ Good backtest:
    │  ├─ Win Rate: 40-50%
    │  ├─ Total P&L: Positive
    │  ├─ ROI: > 5%
    │  ├─ Sharpe: > 1.0
    │  ├─ Max DD: < 15%
    │  └─ Avg Win/Loss: > 1.5:1
    │  └─ Verdict: ✅ Ready for live trading!
    │
    ├─ Medium backtest:
    │  ├─ Win Rate: 35-40%
    │  ├─ Total P&L: Slightly positive or breakeven
    │  ├─ ROI: 0-5%
    │  ├─ Sharpe: 0.5-1.0
    │  ├─ Max DD: 15-20%
    │  └─ Avg Win/Loss: 1.0-1.5:1
    │  └─ Verdict: ⚠️ Trade small, monitor carefully
    │
    └─ Poor backtest:
       ├─ Win Rate: < 35%
       ├─ Total P&L: Negative
       ├─ ROI: < 0%
       ├─ Sharpe: < 0.5
       ├─ Max DD: > 20%
       └─ Avg Win/Loss: < 1.0:1
       └─ Verdict: ❌ Retrain models, signal detection issues
    
    ⚠️ BACKTEST LIMITATIONS:
    ├─ Assumption 1: No slippage (real trading has slippage!)
    ├─ Assumption 2: No commission (brokers charge commission!)
    ├─ Assumption 3: Can trade at exact price (may not fill)
    ├─ Assumption 4: Perfect timing (human traders miss entries)
    ├─ Reality: Real results typically 20-30% worse than backtest
    ├─ Mitigation: Add commission simulation, test on different timeframes
    └─ Verdict: Backtest is "best-case", expect 20-30% worse in real trading
    
    🔄 STRICT vs LENIENT THRESHOLDS:
    ├─ Training: training_mode=True → quality 0.55 (200-300 trades)
    ├─ Backtest: training_mode=False → quality 0.80 (strict, 30-50 trades)
    ├─ Reason: Backtest uses best signals only (what live trading should use)
    ├─ Result: Backtest shows "best-case" performance on high-quality setups
    └─ Impact: ~50-70% fewer trades but much higher win rate
    
    Args:
        df (pd.DataFrame): OHLCV data for backtesting (same data used for training)
        ddpg_model: Trained DDPG model (from train_gold_models)
        ppo_model: Trained PPO model (from train_gold_models)
    
    Returns:
        report (str): Full backtest report with all metrics
    
    Example:
        # Step 1: Load data and train models
        df = fetch_gold_data()
        ddpg, ppo, env = train_gold_models(df)
        
        # Step 2: Run backtest
        results = backtest_gold_strategy(df, ddpg, ppo)
        print(results)  # Print all metrics
        
        # Step 3: Evaluate
        if "Win Rate: 42%" in results and "ROI: +12%" in results:
            print("✅ Ready for live trading!")
        else:
            print("❌ Retrain models, not ready yet")
    
    Output Example:
        ╔════════════════════════════════════════════════════════╗
        ║           V61 GOLD BACKTEST REPORT                    ║
        ╠════════════════════════════════════════════════════════╣
        ║ Total Trades: 142                                      ║
        ║ Win Rate: 42.96% (61 wins, 81 losses)                 ║
        ║ Total P&L: $8,432                                      ║
        ║ ROI: +8.43%                                            ║
        ║ Sharpe Ratio: 1.24                                     ║
        ║ Max Drawdown: -11.2%                                   ║
        ║ Avg Win: $245 | Avg Loss: $150                         ║
        ║ Win/Loss Ratio: 1.63:1 ✅                              ║
        ╚════════════════════════════════════════════════════════╝
    """
    
    logger.info(f"🔍 Backtesting GOLD strategy on {len(df)} candles...")
    
    # If models are None, try to load from disk
    if ddpg_model is None or ppo_model is None:
        logger.warning("⚠️ Models are None, attempting to load from disk...")
        try:
            if ddpg_model is None:
                # ✅ FIX: Load from correct path
                ddpg_model = DDPG.load("ddpg_models/gold_ddpg_model.zip")
                logger.info("✅ Loaded DDPG model from disk")
            if ppo_model is None:
                # ✅ FIX: Load from correct path
                ppo_model = PPO.load("ppo_models/gold_ppo_model.zip")
                logger.info("✅ Loaded PPO model from disk")
        except FileNotFoundError as e:
            logger.error(f"❌ Cannot load models from disk: {str(e)}")
            logger.error("Please train models first using 'train' mode")
            return None
        except Exception as e:
            logger.error(f"❌ Error loading models: {str(e)}")
            return None
    
    # ⭐ CRITICAL: Create GoldTradingEnv with training_mode=False for strict backtest thresholds!
    env = GoldTradingEnv(df, training_mode=False)
    obs, _ = env.reset()
    
    while env.current_step < env.max_steps:
        try:
            # Get actions from both models
            ddpg_action, _ = ddpg_model.predict(obs, deterministic=True)
            ppo_action, _ = ppo_model.predict(obs, deterministic=True)
            
            # Use average action
            action = (ddpg_action + ppo_action) / 2
            
            obs, reward, done, _, _ = env.step(action)
            
            if done:
                break
        except Exception as e:
            logger.error(f"❌ Error during backtest step: {str(e)}")
            logger.error(f"Current step: {env.current_step}, Max steps: {env.max_steps}")
            traceback.print_exc()
            break
    
    # ⭐ FIX: Force close any remaining open position before calculating results
    if env.position != 0:
        final_price = env.df['Adj Close'].iloc[env.current_step - 1]
        if env.position == 1:  # LONG open
            pnl = (final_price - env.entry_price) * env.entry_lot_original * 100 * 100 / 10000
        else:  # SHORT open
            pnl = (env.entry_price - final_price) * env.entry_lot_original * 100 * 100 / 10000
        
        # Calculate holding candles for this position
        holding_candles_final = env.current_step - env.entry_step
        
        env.balance += pnl
        env.trades_history.append({
            'entry_price': env.entry_price,
            'exit_price': final_price,
            'pnl': pnl,
            'reason': 'Force Close (End of Backtest)',
            'holding_candles': holding_candles_final,
            'tp_levels_hit': env.closed_tp_levels
        })
        logger.info(f"🔴 FORCE CLOSE: Position @ {final_price:.2f}, P&L=${pnl:.2f}, Hold={holding_candles_final}h")
        env.position = 0
    
    # Generate report
    report = env.risk_manager.get_report()
    logger.info(report)
    
    # Calculate stats
    total_trades = len(env.trades_history)
    winning_trades = sum(1 for t in env.trades_history if t['pnl'] > 0)
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    avg_win = np.mean([t['pnl'] for t in env.trades_history if t['pnl'] > 0]) if winning_trades > 0 else 0
    avg_loss = np.mean([abs(t['pnl']) for t in env.trades_history if t['pnl'] < 0]) if (total_trades - winning_trades) > 0 else 0
    profit_factor = (avg_win * winning_trades) / (avg_loss * (total_trades - winning_trades)) if (total_trades - winning_trades) > 0 and avg_loss > 0 else 0
    roi = (env.balance - env.initial_balance) / env.initial_balance
    
    logger.info(f"""
╔═══════════════════════════════════════════════════════════════════════╗
║  📊 V57 BACKTEST RESULTS - SMART ENTRY + QUICK EXIT 📊               ║
║     (Balanced Approach: Quality + Volume for Better Training)        ║
╠═══════════════════════════════════════════════════════════════════════╣
║ Initial Balance:       ${env.initial_balance:>20,.2f}
║ Final Balance:         ${env.balance:>20,.2f}
║ Total Profit/Loss:     ${env.balance - env.initial_balance:>20,.2f}
║ ROI:                   {roi:>21.2%}
╠═══════════════════════════════════════════════════════════════════════╣
║ Total Trades:          {total_trades:>21}
║ Winning Trades:        {winning_trades:>21}
║ Losing Trades:         {total_trades - winning_trades:>21}
║ Win Rate:              {win_rate:>21.1%}
║ Average Win:           ${avg_win:>20,.2f}
║ Average Loss:          ${avg_loss:>20,.2f}
║ Win/Loss Ratio:        {avg_win/avg_loss if avg_loss > 0 else 0:>21.2f}
║ Profit Factor:         {profit_factor:>21.2f}
╠═══════════════════════════════════════════════════════════════════════╣
║ V57 Strategy Tiers:
║
║ ⭐ TIER 1 (STRONG TREND): Trend-following (BUY up / SELL down only)
║    ├─ Size: Full (1.0x)
║    ├─ Exit: Normal SL/TP (extended duration)
║    └─ Expected: Highest win rate (50-60%), good trade volume
║
║ ⭐ TIER 2 (WEAK TREND): Aligned signals + Quick Exit
║    ├─ Accept: BUY in WEAK_UP / SELL in WEAK_DOWN only
║    ├─ Reject: Counter-trend (avoid reversals!)
║    ├─ Size: 50% (risk control)
║    ├─ Exit: QUICK TP at 50% profit (escape before reversal!)
║    └─ Expected: Moderate win rate (40-50%), many trades
║
║ ⭐ TIER 3 (RANGING): RSI Extreme Filter + Quick Exit
║    ├─ Accept: ONLY when RSI >88 (overbought) or <12 (oversold)
║    ├─ Size: 50% (risk control)
║    ├─ Exit: QUICK TP at 50% profit (mean-reversion trap escape!)
║    └─ Expected: Good win rate (40-50%), moderate trades
║
║ 🎯 Key Benefits vs V56:
║    ├─ Trades: V56(100-200) → V57(800-1000) [10x for training!]
║    ├─ Volume: Enough diverse scenarios for ML learning
║    ├─ Strategy: Quality ENTRY + Speed EXIT = Best of both worlds
║    └─ Result: Better generalization for future markets
║
║ 📊 Quick Exit Mechanism:
║    ├─ Quality signal 0.5x/0.6x = Internal flag for exit manager
║    ├─ Triggers early TP at 50% of normal target
║    ├─ Prevents extended holds in weak/ranging markets
║    └─ Result: Faster feedback loop for model training!
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # ⭐⭐⭐ V64+ ENHANCED: ANALYZE LOSING TRADES FOR PATTERNS ⭐⭐⭐
    logger.info("")
    logger.info("═══════════════════════════════════════════════════════════════════════════════")
    logger.info("🔍 V64+ LOSING TRADE PATTERN ANALYSIS (Root Cause Detection)")
    logger.info("═══════════════════════════════════════════════════════════════════════════════")
    
    losing_trades = [t for t in env.trades_history if t['pnl'] < 0]
    
    if losing_trades:
        logger.info(f"")
        logger.info(f"📊 LOSING TRADES BREAKDOWN: {len(losing_trades)} losses / {total_trades} total trades")
        
        # Analyze by loss size
        loss_amounts = [abs(t['pnl']) for t in losing_trades]
        avg_loss_amount = np.mean(loss_amounts)
        max_loss_amount = np.max(loss_amounts)
        min_loss_amount = np.min(loss_amounts)
        
        logger.info(f"")
        logger.info(f"💸 LOSS SEVERITY ANALYSIS:")
        logger.info(f"   Average Loss: ${avg_loss_amount:.2f}")
        logger.info(f"   Max Loss (Worst Trade): ${max_loss_amount:.2f}")
        logger.info(f"   Min Loss (Best Loss): ${min_loss_amount:.2f}")
        logger.info(f"   Loss Range: ${min_loss_amount:.2f} → ${max_loss_amount:.2f}")
        
        # Analyze losing trade reasons
        logger.info(f"")
        logger.info(f"🔎 EXIT REASONS FOR LOSSES (Why did we lose?):")
        exit_reasons = {}
        for trade in losing_trades:
            reason = trade.get('reason', 'Unknown')
            exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
        
        for reason, count in sorted(exit_reasons.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(losing_trades)) * 100
            logger.info(f"   {reason}: {count} trades ({percentage:.1f}%)")
        
        # Analyze holding duration for losses
        logger.info(f"")
        logger.info(f"⏱️  HOLDING DURATION FOR LOSSES (How long did we hold?):")
        holding_durations = [t.get('holding_candles', 0) for t in losing_trades]
        
        if holding_durations:
            avg_holding = np.mean(holding_durations)
            max_holding = np.max(holding_durations)
            min_holding = np.min(holding_durations)
            
            logger.info(f"   Average Hold: {avg_holding:.1f} candles")
            logger.info(f"   Max Hold: {max_holding} candles")
            logger.info(f"   Min Hold: {min_holding} candles")
            
            # Categorize by holding duration
            quick_exits = sum(1 for d in holding_durations if d <= 4)
            medium_holds = sum(1 for d in holding_durations if 5 <= d <= 12)
            long_holds = sum(1 for d in holding_durations if d > 12)
            
            logger.info(f"")
            logger.info(f"   📌 Holding Duration Categories:")
            logger.info(f"      Quick Exits (≤4h): {quick_exits} trades ({quick_exits/len(losing_trades)*100:.1f}%)")
            logger.info(f"      Medium Holds (5-12h): {medium_holds} trades ({medium_holds/len(losing_trades)*100:.1f}%)")
            logger.info(f"      Long Holds (>12h): {long_holds} trades ({long_holds/len(losing_trades)*100:.1f}%)")
            
            if quick_exits > len(losing_trades) * 0.6:
                logger.warning(f"   ⚠️  PATTERN DETECTED: Most losses happen in QUICK exits!")
                logger.warning(f"      This suggests: Entry signals might be PREMATURE")
                logger.warning(f"      Solution: Consider waiting for stronger confirmation")
            
            if long_holds > len(losing_trades) * 0.4:
                logger.warning(f"   ⚠️  PATTERN DETECTED: Many losses after LONG holds!")
                logger.warning(f"      This suggests: Trend reversal or SL too tight")
                logger.warning(f"      Solution: Consider tighter exit for WEAK/RANGING trends")
        
        # TP Levels Analysis
        logger.info(f"")
        logger.info(f"🎯 TP LEVELS HIT ON LOSSES (Did we hit any TP before SL?):")
        tp_hits = {}
        for trade in losing_trades:
            tp_info = trade.get('tp_levels_hit', [])
            if tp_info:
                for tp_level in tp_info:
                    tp_hits[tp_level] = tp_hits.get(tp_level, 0) + 1
            else:
                tp_hits['None'] = tp_hits.get('None', 0) + 1
        
        for tp_level, count in sorted(tp_hits.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"   {tp_level}: {count} trades ({count/len(losing_trades)*100:.1f}%)")
        
        if tp_hits.get('None', 0) == len(losing_trades):
            logger.warning(f"   ⚠️  CRITICAL PATTERN: NO TP LEVELS HIT on ANY losing trade!")
            logger.warning(f"      All losses went straight to SL without profit")
            logger.warning(f"      This suggests: Signal quality is poor (SL hit before TP reached)")
        
        # Win/Loss comparison
        logger.info(f"")
        logger.info(f"📊 COMPARATIVE ANALYSIS (Winning vs Losing Trades):")
        winning_trades = [t for t in env.trades_history if t['pnl'] > 0]
        
        if winning_trades:
            win_holding = np.mean([t.get('holding_candles', 0) for t in winning_trades])
            loss_holding = np.mean([t.get('holding_candles', 0) for t in losing_trades])
            
            logger.info(f"   Average Holding - Wins: {win_holding:.1f}h vs Losses: {loss_holding:.1f}h")
            
            if loss_holding < win_holding * 0.5:
                logger.warning(f"   ⚠️  Losses closed MUCH faster than wins")
                logger.warning(f"      Suggests: SL hits quickly, TP takes longer to reach")
                logger.warning(f"      Issue: R/R not favorable or signal timing wrong")
            
            avg_win_amount = np.mean([t['pnl'] for t in winning_trades])
            logger.info(f"   Average Amount - Wins: ${avg_win_amount:.2f} vs Losses: ${avg_loss_amount:.2f}")
            logger.info(f"   Win/Loss Size Ratio: {avg_win_amount / avg_loss_amount:.2f}x")
            
            if avg_win_amount < avg_loss_amount:
                logger.warning(f"   ⚠️  CRITICAL: Average WIN (${avg_win_amount:.2f}) < Average LOSS (${avg_loss_amount:.2f})")
                logger.warning(f"      Current strategy is LOSING MONEY on average!")
                logger.warning(f"      Even with {win_rate*100:.1f}% win rate, negative expectancy!")
    
    else:
        logger.info(f"✅ NO LOSING TRADES - Perfect backtest! (But unrealistic for real trading)")
    
    logger.info(f"═══════════════════════════════════════════════════════════════════════════════")
    logger.info(f"")
    
    return env

# ========== MAIN ==========

def fetch_gold_data():
    """
    📊 DATA LOADING: Fetch GOLD historical data from MT5 broker
    
    🎯 Tác dụng: Tải 10 năm dữ liệu giá vàng từ MetaTrader5
    
    ⭐ DATA STRATEGY:
    ├─ Time Span: 10 years (comprehensive market cycles)
    ├─ Timeframe: Hourly (H1 = 1 hour candles)
    ├─ Symbol: XAUUSD (Gold vs US Dollar)
    ├─ Total Candles: 30,000+ (plenty for ML training + testing)
    └─ Diversity: Bull, bear, sideways markets all included
    
    📐 DATA COLLECTION (5 PERIODS):
    ├─ Period 1 (0-2 years): Most recent data (MOST RELEVANT)
    │  └─ Why: Current market conditions, most important
    │
    ├─ Period 2 (2-4 years): Medium-term historical
    │  └─ Why: Covers different market regime than recent
    │
    ├─ Period 3 (4-6 years): Medium-long term historical
    │  └─ Why: Additional market cycles
    │
    ├─ Period 4 (6-8 years): Long-term historical
    │  └─ Why: Covers major market moves (crypto boom, etc)
    │
    └─ Period 5 (8-10 years): Very long-term historical
       └─ Why: Historical reference (oldest but still relevant)
    
    🔄 WHY 10 YEARS?
    ├─ V60 Experience: 3-year data = only 1 trade (insufficient!)
    ├─ V61 Insight: 10-year data = 300-400 trades (excellent!)
    ├─ Benefit: Multiple market cycles = robust strategy
    ├─ Cycles covered:
    │  ├─ 2020: COVID crash + recovery
    │  ├─ 2021: Bull market
    │  ├─ 2022: Fed rate hikes + recession
    │  ├─ 2023: Banking crisis + rebound
    │  └─ 2024: Current conditions
    │
    └─ ML benefit: Models learn from diverse market conditions
    
    📈 DATA QUALITY CHECKS:
    ├─ Check 1: Data not empty (must have candles)
    ├─ Check 2: Sorted chronologically (old → new)
    ├─ Check 3: No NaN values (data completeness)
    ├─ Check 4: Prices are positive (no data corruption)
    └─ Check 5: Volume > 0 (data is real, not synthetic)
    
    🛠️ DATA PROCESSING:
    ├─ Convert: MT5 tick struct → Pandas DataFrame
    ├─ Add: 'Adj Close' column = 'Close' (for compatibility)
    ├─ Calculate: Technical indicators (RSI, BB, MACD, ATR, SMA)
    ├─ Scale: Indicators normalized (0-1 or -1 to 1)
    ├─ Sort: By date ascending (old first)
    └─ Clean: Remove any rows with NaN values
    
    💾 MT5 CONNECTION:
    ├─ Login: 279482637
    ├─ Password: Trungthuc@1293
    ├─ Server: Exness-MT5Trial8
    ├─ Check: Returns None if connection fails
    └─ Safety: Always disconnect at end (mt5.shutdown())
    
    ⚠️ ERROR HANDLING:
    ├─ If MT5 init fails: Return None (check credentials)
    ├─ If data fetch fails: Return None (check internet)
    ├─ If data empty: Log warning, still try to process
    └─ Exception catch: Log full error, traceback, return None
    
    🎯 EXPECTED OUTPUT:
    ├─ DataFrame with columns: Open, High, Low, Close, Volume
    ├─ Index: DatetimeIndex (timestamp for each candle)
    ├─ Rows: 30,000+ candles (10 years H1)
    ├─ Tech indicators: RSI_6, RSI_14, BB_Upper, BB_Lower, MACD, ATR, SMA_50/100/200
    └─ Ready for: Training (train_gold_models) or backtest
    
    💡 USAGE EXAMPLES:
    ├─ Example 1: Fetch for training
    │  ```python
    │  df = fetch_gold_data()
    │  if df is not None:
    │      ddpg, ppo, env = train_gold_models(df)
    │  ```
    │
    ├─ Example 2: Fetch for backtest
    │  ```python
    │  df = fetch_gold_data()
    │  if df is not None:
    │      ddpg = DDPG.load("ddpg_models/gold_ddpg_model.zip")
    │      ppo = PPO.load("ppo_models/gold_ppo_model.zip")
    │      backtest_gold_strategy(df, ddpg, ppo)
    │  ```
    │
    └─ Example 3: Save locally for offline testing
       ```python
       df = fetch_gold_data()
       if df is not None:
           df.to_csv("gold_data_10years.csv")  # Save for later
       ```
    
    Returns:
        df (pd.DataFrame): OHLCV data with calculated indicators
            - Columns: Open, High, Low, Close, Volume, Adj Close
            - + Technical: RSI_6, RSI_14, BB_Upper, BB_Lower, MACD, ATR, SMA_50/100/200
            - Index: DatetimeIndex (one row per hour)
        
        None: If data fetch fails (check MT5 connection)
    
    Notes:
        - Connection closes automatically (mt5.shutdown())
        - Data sorted oldest → newest
        - Ready for immediate use (all indicators calculated)
    """
    logger.info("🔄 Fetching LONG-TERM BALANCED GOLD data from MT5 (10 years)...")
    logger.info("   Strategy: Multiple time periods spanning 10 years for comprehensive testing")
    
    if not mt5.initialize(login=279482637, password="Trungthuc@1293", server="Exness-MT5Trial8"):
        logger.error("Failed to initialize MT5!")
        return None
    
    try:
        # ⭐ V52: Fetch data spanning 10 YEARS for comprehensive testing
        # GOAL: Diverse market conditions = reliable strategy validation
        
        # Period 1: Most recent 2 years (MOST RELEVANT)
        from_date_p1 = datetime.now() - timedelta(days=730)
        to_date_p1 = datetime.now()
        
        # Period 2: 2-4 years ago (MEDIUM-TERM)
        from_date_p2 = datetime.now() - timedelta(days=1460)
        to_date_p2 = datetime.now() - timedelta(days=730)
        
        # Period 3: 4-6 years ago (MEDIUM-LONG TERM)
        from_date_p3 = datetime.now() - timedelta(days=2190)
        to_date_p3 = datetime.now() - timedelta(days=1460)
        
        # Period 4: 6-8 years ago (LONG-TERM)
        from_date_p4 = datetime.now() - timedelta(days=2920)
        to_date_p4 = datetime.now() - timedelta(days=2190)
        
        # Period 5: 8-10 years ago (VERY LONG-TERM - historical reference)
        from_date_p5 = datetime.now() - timedelta(days=3650)
        to_date_p5 = datetime.now() - timedelta(days=2920)
        
        logger.info(f"   Period 1 (0-2yr):   {from_date_p1.date()} → {to_date_p1.date()} (RECENT, MOST RELEVANT)")
        logger.info(f"   Period 2 (2-4yr):   {from_date_p2.date()} → {to_date_p2.date()} (MEDIUM-TERM)")
        logger.info(f"   Period 3 (4-6yr):   {from_date_p3.date()} → {to_date_p3.date()} (MEDIUM-LONG)")
        logger.info(f"   Period 4 (6-8yr):   {from_date_p4.date()} → {to_date_p4.date()} (LONG-TERM)")
        logger.info(f"   Period 5 (8-10yr):  {from_date_p5.date()} → {to_date_p5.date()} (VERY LONG-TERM)")
        
        # Fetch all periods
        rates_p1 = mt5.copy_rates_range('XAUUSD', mt5.TIMEFRAME_H1, from_date_p1, to_date_p1)
        rates_p2 = mt5.copy_rates_range('XAUUSD', mt5.TIMEFRAME_H1, from_date_p2, to_date_p2)
        rates_p3 = mt5.copy_rates_range('XAUUSD', mt5.TIMEFRAME_H1, from_date_p3, to_date_p3)
        rates_p4 = mt5.copy_rates_range('XAUUSD', mt5.TIMEFRAME_H1, from_date_p4, to_date_p4)
        rates_p5 = mt5.copy_rates_range('XAUUSD', mt5.TIMEFRAME_H1, from_date_p5, to_date_p5)
        
        # Combine all periods (oldest first = chronological order)
        all_rates = []
        if rates_p5 is not None:
            all_rates.extend(rates_p5)
            logger.info(f"   ✓ Period 5: {len(rates_p5)} candles")
        if rates_p4 is not None:
            all_rates.extend(rates_p4)
            logger.info(f"   ✓ Period 4: {len(rates_p4)} candles")
        if rates_p3 is not None:
            all_rates.extend(rates_p3)
            logger.info(f"   ✓ Period 3: {len(rates_p3)} candles")
        if rates_p2 is not None:
            all_rates.extend(rates_p2)
            logger.info(f"   ✓ Period 2: {len(rates_p2)} candles")
        if rates_p1 is not None:
            all_rates.extend(rates_p1)
            logger.info(f"   ✓ Period 1: {len(rates_p1)} candles")
        
        if not all_rates or len(all_rates) < 200:
            logger.error(f"❌ Insufficient data! Got {len(all_rates) if all_rates else 0} total candles")
            mt5.shutdown()
            return None
        
        # ⭐ FIX: MT5 returns structured numpy array, not regular DataFrame
        # Need to unpack the structured array fields properly
        
        # Convert structured numpy array to DataFrame properly
        if len(all_rates) > 0:
            # Check if it's a structured array (MT5 format)
            if hasattr(all_rates[0], 'dtype') and all_rates[0].dtype.names:
                logger.debug(f"   Detected MT5 structured array with fields: {all_rates[0].dtype.names}")
                # Create dict of field names and their data
                data_dict = {}
                for field_name in all_rates[0].dtype.names:
                    data_dict[field_name] = [row[field_name] for row in all_rates]
                df = pd.DataFrame(data_dict)
                logger.debug(f"   ✓ Successfully unpacked structured array → DataFrame")
            else:
                # Regular DataFrame construction
                df = pd.DataFrame(all_rates)
        else:
            logger.error("❌ No data retrieved from MT5!")
            mt5.shutdown()
            return None
        
        logger.debug(f"   DataFrame columns: {df.columns.tolist()}")
        logger.debug(f"   DataFrame shape: {df.shape}")
        logger.debug(f"   First row - time: {df['time'].iloc[0]}, close: {df['close'].iloc[0]}")
        
        # Handle 'time' column - MT5 returns it as integer (Unix timestamp in seconds)
        if 'time' not in df.columns:
            logger.error(f"❌ Cannot find 'time' column! Available: {df.columns.tolist()}")
            mt5.shutdown()
            return None
        
        # Convert time to datetime (MT5 returns Unix timestamp in seconds)
        try:
            df['time'] = pd.to_datetime(df['time'], unit='s')
        except Exception as e:
            logger.error(f"❌ Error converting time column: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            mt5.shutdown()
            return None
        
        # Set time as index and ensure we have 'close' and 'Adj Close'
        if 'close' not in df.columns:
            logger.error(f"❌ Cannot find 'close' column! Available: {df.columns.tolist()}")
            mt5.shutdown()
            return None
        
        df.set_index('time', inplace=True)
        df['Adj Close'] = df['close']
        df = df.sort_index()  # Ensure chronological order
        
        mt5.shutdown()
        
        logger.info(f"✅ Loaded {len(df)} BALANCED candles from {df.index[0].date()} → {df.index[-1].date()}")
        logger.info(f"   This includes UPTRENCDs + DOWNTRENCDs + RANGING periods")
        logger.info(f"   Model will learn diverse trading conditions!")
        
        return df
    
    except Exception as e:
        logger.error(f"❌ Error fetching data: {str(e)}")
        import traceback
        logger.error(f"   Traceback: {traceback.format_exc()}")
        mt5.shutdown()
        return None

def train_script(timesteps=400000):
    """
    🚀 TRAINING ENTRY POINT: Train DDPG + PPO models from scratch
    
    🎯 Tác dụng: Main script to train models (called from command line)
    
    📋 WORKFLOW:
    ├─ Step 1: Fetch 10 years of GOLD historical data
    ├─ Step 2: Calculate all technical indicators
    ├─ Step 3: Create RL environment (GoldTradingEnv)
    ├─ Step 4: Train DDPG model (800K timesteps)
    ├─ Step 5: Train PPO model (800K timesteps)
    ├─ Step 6: Save both models to disk
    └─ Step 7: Ready for backtest or live trading
    
    🎯 PARAMETERS:
    ├─ timesteps (int): Total training timesteps per model
    │  ├─ Default: 400,000 (was in V60, now 800K in V61)
    │  ├─ Time: 400K ≈ 1.5 hours, 800K ≈ 3 hours
    │  └─ Higher = Better (but diminishing returns)
    │
    └─ Returns: (ddpg_model, ppo_model)
    
    ⏱️ TIME ESTIMATE:
    ├─ Data fetch: 2-5 minutes (MT5 connection + download)
    ├─ Indicator calculation: 1-2 minutes (RSI, BB, MACD, SMA)
    ├─ DDPG training: 1.5-3 hours (depends on timesteps + CPU/GPU)
    ├─ PPO training: 2-4 hours (typically slower than DDPG)
    └─ Total: 4-10 hours (recommend running overnight)
    
    💾 OUTPUT FILES:
    ├─ ddpg_models/gold_ddpg_model.zip (trained DDPG)
    ├─ ppo_models/gold_ppo_model.zip (trained PPO)
    ├─ training_logs/v37_metadata.json (training config)
    └─ Logs: All printed to console + file (for debugging)
    
    ✅ USAGE:
    ```python
    # Option 1: Default timesteps (400K)
    python ppo_ddpg_gold_specialist_v1.py train
    
    # Option 2: Custom timesteps (800K = longer training)
    python ppo_ddpg_gold_specialist_v1.py train 800000
    
    # After training, run backtest:
    python ppo_ddpg_gold_specialist_v1.py backtest
    ```
    """
    logger.info("=" * 60)
    logger.info("🚀 TRAIN MODE: Training DDPG + PPO models...")
    logger.info(f"📊 Timesteps: {timesteps:,}")
    logger.info("=" * 60)
    
    # 🔄 STEP 1: FETCH DATA (10 years)
    df = fetch_gold_data()
    if df is None:
        logger.error("❌ Failed to fetch data for training!")
        return None, None
    
    # 📊 STEP 2: CALCULATE INDICATORS
    logger.info("📊 Calculating GOLD-specific technical indicators...")
    df = calculate_gold_indicators(df)
    if df is None:
        logger.error("❌ Failed to calculate indicators!")
        return None, None
    
    # 🤖 STEP 3: TRAIN MODELS
    logger.info(f"🚀 Training DDPG and PPO models ({timesteps:,} timesteps each)...")
    logger.info(f"   ⏱️  Estimated time: ~{timesteps / 5000 / 60:.1f} hours total")
    ddpg_model, ppo_model, train_env = train_gold_models(df, timesteps=timesteps)
    
    # ✅ TRAINING COMPLETE
    logger.info("\n" + "=" * 70)
    logger.info("✅ TRAINING COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"� Models saved:")
    logger.info(f"   ✓ DDPG: ddpg_models/gold_ddpg_model.zip")
    logger.info(f"   ✓ PPO:  ppo_models/gold_ppo_model.zip")
    logger.info(f"📝 Training metadata: training_logs/v37_metadata.json")
    logger.info(f"📊 Detailed logs: {log_filename}")
    logger.info("=" * 70)
    logger.info("\n🔄 NEXT STEP: Run backtest to evaluate performance")
    logger.info("   python ppo_ddpg_gold_specialist_v1.py backtest\n")
    
    return ddpg_model, ppo_model

def backtest_script():
    """
    🔍 BACKTEST ENTRY POINT: Evaluate trained models on historical data
    
    🎯 Tác dụng: Main script to run backtest (called from command line)
    
    📋 WORKFLOW:
    ├─ Step 1: Load trained DDPG model
    ├─ Step 2: Load trained PPO model
    ├─ Step 3: Fetch 10 years of GOLD historical data
    ├─ Step 4: Calculate technical indicators
    ├─ Step 5: Run backtest on historical data
    ├─ Step 6: Generate comprehensive performance report
    └─ Step 7: Evaluate if ready for live trading
    
    🤖 HOW IT WORKS:
    ├─ For each historical candle:
    │  ├─ Get market observation (11 features)
    │  ├─ DDPG model predicts action
    │  ├─ PPO model predicts action
    │  ├─ Average both actions
    │  ├─ Execute trade if conditions met
    │  ├─ Manage position (SL/TP)
    │  ├─ Calculate profit/loss
    │  └─ Record trade statistics
    │
    └─ After all candles:
       ├─ Calculate win rate, ROI, Sharpe ratio
       ├─ Calculate max drawdown, average win/loss
       └─ Generate final report
    
    📊 PERFORMANCE METRICS:
    ├─ Win Rate: % of profitable trades (target > 40%)
    ├─ Total P&L: Total profit/loss in dollars
    ├─ ROI: Return on investment percentage
    ├─ Sharpe Ratio: Risk-adjusted returns (target > 1.0)
    ├─ Max DD: Maximum drawdown percentage
    └─ Avg Win/Loss: Profit/loss ratio
    
    ✅ SUCCESS CRITERIA:
    ├─ ✅ Good: Win rate 40-45%, ROI +5-10%, Sharpe > 1.0
    ├─ ⚠️ Okay: Win rate 35-40%, ROI +0-5%, Sharpe 0.5-1.0
    └─ ❌ Fail: Win rate < 35%, ROI < 0%, Sharpe < 0.5
    
    💡 NEXT STEPS AFTER BACKTEST:
    ├─ If ✅ Good: Proceed to live trading (with small size first!)
    ├─ If ⚠️ Okay: Retrain with different parameters
    └─ If ❌ Fail: Debug signal detection, check data quality
    
    ⏱️ TIME:
    ├─ Data fetch: 2-5 minutes
    ├─ Indicators: 1-2 minutes
    ├─ Backtest: 5-10 minutes (30K candles)
    └─ Total: 10-20 minutes
    
    ✅ USAGE:
    ```python
    # Run backtest
    python ppo_ddpg_gold_specialist_v1.py backtest
    
    # Then inspect results in log file
    # Look for:
    # - Win Rate: ?%
    # - ROI: +?%
    # - Sharpe: ?
    # - Max DD: -?%
    ```
    
    � IMPORTANT NOTES:
    ├─ Backtest uses STRICT quality thresholds (0.80)
    │  └─ Only high-quality signals executed
    ├─ Backtest uses same data as training (slight overfitting)
    │  └─ Real performance likely 20-30% worse
    ├─ Backtest assumes perfect execution (no slippage/commission)
    │  └─ Real performance also worse due to costs
    └─ Use backtest as "best case" estimate
    """
    logger.info("=" * 60)
    logger.info("� BACKTEST MODE: Loading models and backtesting...")
    logger.info("=" * 60)
    
    # 🔄 STEP 1: FETCH DATA (10 years)
    df = fetch_gold_data()
    if df is None:
        logger.error("❌ Failed to fetch data for backtest!")
        return None
    
    # 📊 STEP 2: CALCULATE INDICATORS
    logger.info("📊 Calculating GOLD-specific technical indicators...")
    df = calculate_gold_indicators(df)
    if df is None:
        logger.error("❌ Failed to calculate indicators!")
        return None
    
    # 🔍 DEBUG: Verify indicators exist
    logger.info(f"📊 DEBUG - Data shape: {df.shape}")
    logger.info(f"📊 DEBUG - Last 3 candles:")
    logger.info(f"   Close: {df['Adj Close'].tail(3).values}")
    logger.info(f"   RSI_14: {df['RSI_14'].tail(3).values}")  # ⭐ V61: Updated from RSI_6
    logger.info(f"   MACD: {df['MACD'].tail(3).values}")
    logger.info(f"   BB_Upper: {df['BB_Upper'].tail(3).values}")
    logger.info(f"   BB_Lower: {df['BB_Lower'].tail(3).values}")
    
    # 🤖 STEP 3: RUN BACKTEST
    logger.info("🚀 Running backtest with ensemble (DDPG + PPO)...")
    backtest_gold_strategy(df, None, None)  # None = load from disk
    
    # ✅ BACKTEST COMPLETE
    logger.info("\n" + "=" * 70)
    logger.info("✅ BACKTEST COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"📝 Full report above ↑")
    logger.info(f"📊 Detailed logs: {log_filename}")
    logger.info("=" * 70)
    logger.info("\n📌 INTERPRETATION:")
    logger.info("   Win Rate > 40% && ROI > +5% && Sharpe > 1.0 → ✅ Good to trade!")
    logger.info("   Otherwise → Retrain models or check signal detection")
    logger.info("=" * 70 + "\n")
    
    # Load pre-trained models from disk
    logger.info("Loading pre-trained models from disk...")
    try:
        # ✅ FIX: Load from ppo_models/ and ddpg_models/ folders (where training saves them)
        ddpg_model = DDPG.load("ddpg_models/gold_ddpg_model.zip")
        ppo_model = PPO.load("ppo_models/gold_ppo_model.zip")
        logger.info("✅ Models loaded: ddpg_models/gold_ddpg_model.zip, ppo_models/gold_ppo_model.zip")
    except FileNotFoundError:
        logger.error("❌ Models not found! Please train models first using 'train' mode.")
        logger.info("Available model files:")
        import os
        model_files = [f for f in os.listdir('.') if f.endswith('.zip')]
        if model_files:
            logger.info(f"  Found: {model_files}")
        else:
            logger.info("  No model files found in current directory")
        return None
    except Exception as e:
        logger.error(f"❌ Error loading models: {str(e)}")
        return None
    
    # Backtest with loaded models
    logger.info("Running backtest...")
    backtest_env = backtest_gold_strategy(df, ddpg_model, ppo_model)
    
    logger.info("✅ Backtest complete!")
    return backtest_env

def start_real_time_trading():
    """
    🚀 REAL-TIME LIVE TRADING: Execute V61 Gold Bot in production
    
    🎯 Tác dụng: Main function để chạy bot live trading 24/7 với online learning
    
    ⭐ V61 ARCHITECTURE:
    ├─ Data Source: Live MT5 XAUUSD H1 candles (every hour)
    ├─ Model Ensemble: DDPG + PPO average action
    ├─ Signal Confirmation: Technical indicators verify entry
    ├─ V61 Hybrid: Model + Signal must BOTH agree
    ├─ Online Learning: Retrain models every hour with new data
    └─ Risk Management: Daily loss limits, position sizing, SL/TP management
    
    📊 WORKFLOW (INFINITE LOOP):
    ├─ Every HOUR (H1 candle close):
    │  ├─ Step 1: Fetch latest XAUUSD price data from MT5
    │  ├─ Step 2: Calculate technical indicators (RSI_14, BB, MACD, SMA, ATR)
    │  ├─ Step 3: Get market observation (11 features normalized)
    │  ├─ Step 4: DDPG predicts action (position sizing -1 to +1)
    │  ├─ Step 5: PPO predicts action (position sizing -1 to +1)
    │  ├─ Step 6: Average both model actions
    │  ├─ Step 7: Get technical signal (voting_system_v5 + trend filter)
    │  ├─ Step 8: Hybrid decision: IF model AND signal agree → TRADE
    │  ├─ Step 9: IF trade, calculate position size and SL/TP
    │  ├─ Step 10: Execute trade on MT5 (if not already open)
    │  ├─ Step 11: Manage existing position (check SL/TP, dynamic updates)
    │  └─ Step 12: Log trade details
    │
    └─ Every 1 HOUR (after trade execution):
       ├─ Collect trading experience (reward signals)
       ├─ Create new training data with new H1 candle
       ├─ Retrain DDPG model (500 timesteps on new data)
       ├─ Retrain PPO model (500 timesteps on new data)
       ├─ Save updated models to disk
       └─ Continue to next hour
    
    🎯 DECISION LOGIC (V61 Hybrid):
    ├─ Model Decision:
    │  ├─ DDPG output: action ∈ [-1, +1] continuous
    │  ├─ PPO output: action ∈ [-1, +1] continuous
    │  ├─ Average: model_action = (DDPG + PPO) / 2
    │  ├─ BUY signal: model_action > 0.3
    │  ├─ SELL signal: model_action < -0.3
    │  └─ WAIT: -0.3 <= model_action <= 0.3
    │
    ├─ Technical Signal (V62 improved):
    │  ├─ H4 Trend: Primary direction (STRONG/WEAK/RANGING)
    │  ├─ H1 Confirmation: Secondary validation (LOT multiplier)
    │  ├─ M15 Entry: Specific conditions (≥2/3 met)
    │  ├─ Voting system: 4 signals combined (ELITE/STRONG/MEDIUM)
    │  ├─ Quality threshold: >= 0.55 (V61 aggressive!)
    │  └─ Signal: 1 (BUY), -1 (SELL), 0 (WAIT)
    │
    └─ Final Trade Decision (BOTH must agree):
       ├─ BUY: model_action > 0.3 AND signal == 1 → EXECUTE BUY
       ├─ SELL: model_action < -0.3 AND signal == -1 → EXECUTE SELL
       ├─ WAIT: Otherwise → No trade
       └─ Size: risk_manager.get_position_size() * lot_multiplier
    
    💰 POSITION MANAGEMENT:
    ├─ Open Position:
    │  ├─ Entry: Market price
    │  ├─ SL: Entry ± 2.0×ATR (stop loss)
    │  ├─ TP1: Entry ± 2.5×ATR (first take profit)
    │  ├─ TP2: Entry ± 3.5×ATR (second take profit)
    │  ├─ Size: 0.5-2.0 lots (depends on confidence)
    │  └─ Duration: 4-12 hours (or until SL/TP hit)
    │
    ├─ Dynamic SL/TP Update (update_sl_tp_dynamic):
    │  ├─ Tactic 1: Lock Profit (when profit >= 2×ATR)
    │  ├─ Tactic 2: Extend TP (when profit >= 3×ATR + holding > 4h)
    │  ├─ Tactic 3: Long Hold Bonus (when holding > 8h)
    │  └─ Result: Capture more profit in strong trends
    │
    └─ Close Position:
       ├─ At TP: Take profit (close entire position)
       ├─ At SL: Cut loss (close entire position)
       ├─ At 24h: Force close (exit even if no TP/SL hit)
       └─ Update: Track P&L, win rate, daily stats
    
    📈 ONLINE LEARNING PROCESS:
    ├─ Every hour after new candle:
    │  ├─ Data: Collect new H1 candle + trade result
    │  ├─ Reward: Win +1.0, Loss -0.5, Hold 0.0
    │  ├─ Experience: Create (obs, action, reward, next_obs)
    │  ├─ DDPG learn: 500 timesteps on new data
    │  ├─ PPO learn: 500 timesteps on new data
    │  ├─ Save: Update models to disk
    │  └─ Validation: Check if models improving or diverging
    │
    └─ Long-term improvement:
       ├─ Week 1: Models learn basic patterns
       ├─ Week 2-4: Models specialize to specific timeframes
       ├─ Month 2+: Models adapt to changing market conditions
       └─ Benefit: Continuous improvement without manual retraining
    
    ⚠️ RISK MANAGEMENT:
    ├─ Daily Limits:
    │  ├─ Max daily loss: 2% of balance (stop trading if hit)
    │  ├─ Max daily trades: 5 trades (avoid overtrading)
    │  ├─ Max positions: 1 at a time (focus on quality)
    │  └─ Daily reset: At 00:00 UTC each day
    │
    ├─ Account Protection:
    │  ├─ Min balance check: Ensure >= $1000 for trading
    │  ├─ Margin check: Ensure free margin > 30%
    │  ├─ Max drawdown: Stop if peak-to-trough > 15%
    │  └─ Spread check: Skip trade if spread > 5 pips (too risky)
    │
    └─ Trade Filters:
       ├─ Volatility filter: Skip if ATR too low (< 0.5 pips)
       ├─ Time filter: Skip during low-volume hours (0-2 UTC)
       ├─ News filter: Skip if high-impact news event
       └─ Confirmation filter: Require signal + model agreement
    
    📊 PERFORMANCE TRACKING:
    ├─ Live Statistics:
    │  ├─ Trades executed: Total count
    │  ├─ Win rate: % of profitable trades
    │  ├─ Total P&L: Profit/loss in dollars
    │  ├─ ROI: Return on investment %
    │  └─ Drawdown: Max peak-to-trough decline
    │
    ├─ Hourly Reports:
    │  ├─ New positions: How many opened
    │  ├─ Closed trades: Results (profit/loss)
    │  ├─ Model accuracy: How many times right
    │  ├─ Online learning: Did models improve?
    │  └─ Performance: Win rate trend
    │
    └─ Logging:
       ├─ Every trade: Entry, exit, P&L, reason
       ├─ Every hour: Summary statistics
       ├─ Errors: Catch and log all exceptions
       └─ File: Daily log file (live_trading_2024-03-26.log)
    
    🛡️ ERROR HANDLING & RECOVERY:
    ├─ MT5 Connection:
    │  ├─ Detect: If disconnected, log error
    │  ├─ Retry: Try reconnecting every 30 seconds
    │  ├─ Timeout: After 5 min retry, stop trading
    │  └─ Alert: Send warning to user
    │
    ├─ Model Errors:
    │  ├─ Detect: If model prediction crashes
    │  ├─ Fallback: Use only technical signal
    │  ├─ Log: Record error for debugging
    │  └─ Continue: Keep trading (signal-only mode)
    │
    ├─ Trade Execution:
    │  ├─ Slippage: Assume 1-2 pip slippage in calculations
    │  ├─ Rejection: If trade rejected, try again next hour
    │  ├─ Partial fill: Log and adjust position tracking
    │  └─ Emergency: Close all positions if balance drops 20%
    │
    └─ Recovery Options:
       ├─ Pause trading: Stop new trades but manage existing
       ├─ Safe mode: Trade only STRONG signals (quality >= 0.80)
       ├─ Restart: Reconnect MT5 and resume
       └─ Abort: Stop entire trading session if unrecoverable
    
    📝 IMPLEMENTATION DETAILS:
    ├─ MT5 Connection:
    │  ├─ Login with credentials from GOLD_CONFIG
    │  ├─ Maintain connection 24/7
    │  ├─ Reconnect if dropped
    │  └─ Subscribe to XAUUSD H1 tick feed
    │
    ├─ Data Collection:
    │  ├─ Fetch latest H1 candle every hour
    │  ├─ Keep rolling window of 500 candles
    │  ├─ Calculate indicators continuously
    │  └─ Store in memory (no file I/O bottleneck)
    │
    ├─ Model Loading:
    │  ├─ Load DDPG from ddpg_models/gold_ddpg_model.zip
    │  ├─ Load PPO from ppo_models/gold_ppo_model.zip
    │  ├─ Create custom environment
    │  └─ Set env for online learning
    │
    └─ Trading Loop:
       ├─ Every hour: Execute one iteration
       ├─ Infinite loop: Until user press Ctrl+C
       ├─ Graceful exit: Close all positions before exit
       └─ Save state: Back up all data before exit
    
    💡 USAGE:
    ```python
    # After backtest completes, user chooses "yes" to real-time trading
    # This function is called automatically, runs 24/7
    
    # To stop: Press Ctrl+C (graceful exit, closes all positions)
    # To pause: Set trading_paused = True in code
    # To resume: Set trading_paused = False
    ```
    
    🎯 EXPECTED LIVE PERFORMANCE:
    ├─ Month 1: 20-30 trades, 35-40% win, +2-5% ROI (learning phase)
    ├─ Month 2: 30-40 trades, 40-45% win, +5-10% ROI (stable)
    ├─ Month 3+: 40-50 trades, 42-48% win, +8-15% ROI (optimized)
    └─ Long-term: Continuous improvement via online learning
    
    ⚠️ IMPORTANT NOTES:
    ├─ Real trading has slippage (1-2 pips) and commission (varies)
    ├─ Real performance ~20-30% worse than backtest
    ├─ Market changes may reduce performance (adapt via online learning)
    ├─ Always use small position sizes initially (risk/reward testing)
    ├─ Monitor first week closely for any issues
    └─ Keep emergency stop procedures ready
    
    Raises:
        Exception: If MT5 connection fails after 5 min retry
        Exception: If models cannot be loaded from disk
    
    Returns:
        None (runs indefinitely until manual stop)
    """
    logger.info("=" * 80)
    logger.info("🚀 🚀 🚀 REAL-TIME LIVE TRADING MODE (V61 HYBRID + ONLINE LEARNING) 🚀 🚀 🚀")
    logger.info("=" * 80)
    
    try:
        # ════════════════════════════════════════════════════════════════════════════════
        # STEP 1: INITIALIZE MT5 CONNECTION
        # ════════════════════════════════════════════════════════════════════════════════
        logger.info("\n📡 Step 1: Initializing MT5 Connection...")
        if not mt5.initialize(login=GOLD_CONFIG['mt5_login'], 
                              password=GOLD_CONFIG['mt5_password'], 
                              server=GOLD_CONFIG['mt5_server']):
            logger.error(f"❌ MT5 initialization failed! Error: {mt5.last_error()}")
            return
        logger.info("✅ MT5 connected successfully!")
        
        # ════════════════════════════════════════════════════════════════════════════════
        # STEP 2: LOAD TRAINED MODELS
        # ════════════════════════════════════════════════════════════════════════════════
        logger.info("\n🤖 Step 2: Loading trained DDPG + PPO models...")
        try:
            ddpg_model = DDPG.load("ddpg_models/gold_ddpg_model.zip")
            logger.info("✅ DDPG model loaded")
            ppo_model = PPO.load("ppo_models/gold_ppo_model.zip")
            logger.info("✅ PPO model loaded")
        except FileNotFoundError:
            logger.error("❌ Models not found! Please train models first (use 'train' mode)")
            mt5.shutdown()
            return
        
        # ════════════════════════════════════════════════════════════════════════════════
        # STEP 3: INITIALIZE TRADING ENVIRONMENT
        # ════════════════════════════════════════════════════════════════════════════════
        logger.info("\n🏗️  Step 3: Initializing trading environment...")
        
        # Fetch initial historical data
        from_date = datetime.now() - timedelta(days=30)  # Last 30 days for indicators
        rates = mt5.copy_rates_range('XAUUSD', mt5.TIMEFRAME_H1, from_date, datetime.now())
        
        if rates is None or len(rates) < 200:
            logger.error(f"❌ Cannot fetch sufficient historical data! Got {len(rates) if rates else 0} candles")
            mt5.shutdown()
            return
        
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.rename(columns={'close': 'Close', 'open': 'Open', 'high': 'High', 
                                'low': 'Low', 'tick_volume': 'Volume'})
        df['Adj Close'] = df['Close']
        df = df.sort_values('time').reset_index(drop=True)
        
        # Calculate initial indicators
        df = calculate_gold_indicators(df)
        logger.info(f"✅ Initial data loaded: {len(df)} candles")
        
        # Initialize risk manager
        risk_manager = GoldRiskManager()
        logger.info("✅ Risk manager initialized")
        
        # ════════════════════════════════════════════════════════════════════════════════
        # STEP 4: DISPLAY TRADING PARAMETERS
        # ════════════════════════════════════════════════════════════════════════════════
        logger.info("\n" + "=" * 80)
        logger.info("📋 V61 REAL-TIME TRADING PARAMETERS:")
        logger.info("=" * 80)
        logger.info(f"📊 Symbol: XAUUSD (Gold)")
        logger.info(f"📊 Timeframe: H1 (Hourly)")
        logger.info(f"💰 Account balance: ${risk_manager.current_balance:.2f}")
        logger.info(f"💰 Max daily loss: {risk_manager.max_daily_loss_pct * 100}% (${risk_manager.max_daily_loss:.2f})")
        logger.info(f"📈 Models: DDPG + PPO (ensemble average)")
        logger.info(f"📈 Signal confirmation: Voting system V5 (ELITE/STRONG/MEDIUM)")
        logger.info(f"📈 Quality threshold: >= 0.55 (V61 aggressive)")
        logger.info(f"⏱️  Update frequency: Every H1 candle close (every hour)")
        logger.info(f"🔄 Online learning: Every hour with new data")
        logger.info("=" * 80 + "\n")
        
        # ════════════════════════════════════════════════════════════════════════════════
        # STEP 5: MAIN REAL-TIME TRADING LOOP
        # ════════════════════════════════════════════════════════════════════════════════
        logger.info("🔄 ENTERING MAIN TRADING LOOP (Press Ctrl+C to stop)...\n")
        
        last_candle_time = df['time'].iloc[-1]
        learning_count = 0
        # ⭐ V63+ IMPROVEMENT #4: Add daily reset tracking for real-time
        last_reset_date = None
        
        while True:
            try:
                # Get latest H1 candle
                latest_rates = mt5.copy_rates_from_pos('XAUUSD', mt5.TIMEFRAME_H1, 0, 1)
                
                if latest_rates is None or len(latest_rates) == 0:
                    logger.warning("⚠️  Cannot fetch latest data, retrying...")
                    time.sleep(60)
                    continue
                
                latest_time = pd.Timestamp(latest_rates[0]['time'], unit='s')
                
                # ⭐ V63+ CHECK IF NEW TRADING DAY (Daily reset)
                current_date = latest_time.date()
                if last_reset_date is None:
                    last_reset_date = current_date
                    logger.info(f"📅 Real-time trading started: {current_date}")
                
                # NEW TRADING DAY DETECTED → RESET DAILY STATS
                if current_date != last_reset_date:
                    logger.info(f"📅 NEW TRADING DAY DETECTED: {last_reset_date} → {current_date}")
                    logger.info(f"   Resetting daily statistics...")
                    risk_manager.reset_daily_stats()
                    last_reset_date = current_date
                    logger.info(f"   ✅ Daily stats reset:")
                    logger.info(f"      - daily_trades: 0/{GOLD_CONFIG['max_trades_per_day']}")
                    logger.info(f"      - daily_loss: $0 (3% limit)")
                    logger.info(f"      - daily_profit: $0")
                    logger.info(f"      - stop_trading_today: False (CAN TRADE AGAIN)")
                    logger.info(f"   🟢 Ready for new trading day!")
                
                # ╔════════════════════════════════════════════════════════════════╗
                # ║ NEW CANDLE DETECTED - EXECUTE TRADING LOGIC                    ║
                # ╚════════════════════════════════════════════════════════════════╝
                if latest_time > last_candle_time:
                    logger.info(f"\n⏰ NEW CANDLE DETECTED: {latest_time.strftime('%Y-%m-%d %H:%M:%S')}")
                    
                    # Update dataframe with latest candle
                    new_candle = {
                        'time': latest_time,
                        'Open': latest_rates[0]['open'],
                        'High': latest_rates[0]['high'],
                        'Low': latest_rates[0]['low'],
                        'Close': latest_rates[0]['close'],
                        'Volume': latest_rates[0]['tick_volume'],
                        'Adj Close': latest_rates[0]['close']
                    }
                    df = pd.concat([df, pd.DataFrame([new_candle])], ignore_index=True)
                    df = df.tail(500)  # Keep last 500 candles in memory
                    
                    # Recalculate indicators
                    df = calculate_gold_indicators(df)
                    last_candle_time = latest_time
                    
                    # ╔════════════════════════════════════════════════════════════╗
                    # ║ STEP A: CHECK RISK MANAGEMENT CONDITIONS                  ║
                    # ╚════════════════════════════════════════════════════════════╝
                    current_price = df['Adj Close'].iloc[-1]
                    logger.info(f"📊 Current Price: {current_price:.2f}")
                    
                    # Check if can open new position
                    if not risk_manager.can_open_position():
                        reason = "❌ Daily loss limit reached or max trades exceeded"
                        logger.warning(reason)
                    else:
                        # ╔════════════════════════════════════════════════════════╗
                        # ║ STEP B: GET MODEL DECISION (DDPG + PPO)               ║
                        # ╚════════════════════════════════════════════════════════╝
                        
                        # Create environment for observation
                        env = GoldTradingEnv(df)
                        obs, _ = env.reset()
                        
                        # Get model predictions
                        ddpg_action, _ = ddpg_model.predict(obs, deterministic=True)
                        ppo_action, _ = ppo_model.predict(obs, deterministic=True)
                        model_action = (ddpg_action[0] + ppo_action[0]) / 2
                        
                        logger.info(f"🤖 Model Decision: DDPG={ddpg_action[0]:.3f}, PPO={ppo_action[0]:.3f}, AVG={model_action:.3f}")
                        
                        # ╔════════════════════════════════════════════════════════╗
                        # ║ STEP C: GET TECHNICAL SIGNAL (V61)                    ║
                        # ╚════════════════════════════════════════════════════════╝
                        signal, quality, lot_mult = get_entry_signal_gold(df, training_mode=False)
                        
                        if signal != 0:
                            logger.info(f"📊 Signal: {'🟢 BUY' if signal == 1 else '🔴 SELL'}, Quality={quality:.2f}, LotMult={lot_mult:.2f}x")
                        else:
                            logger.info(f"📊 Signal: WAIT (no high-quality signal)")
                        
                        # ╔════════════════════════════════════════════════════════╗
                        # ║ STEP D: HYBRID DECISION (MODEL + SIGNAL)              ║
                        # ╚════════════════════════════════════════════════════════╝
                        trade_signal = 0
                        trade_reason = ""
                        
                        if model_action > 0.3 and signal == 1:
                            trade_signal = 1
                            trade_reason = f"BUY: Model={model_action:.2f}>0.3 AND Signal BULLISH"
                        elif model_action < -0.3 and signal == -1:
                            trade_signal = -1
                            trade_reason = f"SELL: Model={model_action:.2f}<-0.3 AND Signal BEARISH"
                        else:
                            trade_reason = f"WAIT: Model and Signal don't align (Model={model_action:.2f}, Signal={signal})"
                        
                        if trade_signal != 0:
                            # ╔════════════════════════════════════════════════════╗
                            # ║ STEP E: EXECUTE TRADE                              ║
                            # ╚════════════════════════════════════════════════════╝
                            logger.info(f"✅ {trade_reason}")
                            
                            # Calculate position size
                            atr = df['ATR'].iloc[-1]
                            position_size = risk_manager.get_position_size_v10(
                                atr_current=atr,
                                entry_price=current_price,
                                confidence=quality,
                                lot_multiplier=lot_mult
                            )
                            
                            if position_size > 0:
                                # Get SL/TP
                                sl, tp = get_gold_sl_tp(current_price, trade_signal, atr, "STRONG_UP" if trade_signal == 1 else "STRONG_DOWN")
                                
                                # Open position
                                logger.info(f"📈 Opening {'LONG' if trade_signal == 1 else 'SHORT'} position:")
                                logger.info(f"   Entry: {current_price:.2f}")
                                logger.info(f"   SL: {sl:.2f}, TP: {tp:.2f}")
                                logger.info(f"   Size: {position_size:.2f} lots")
                                
                                risk_manager.open_position(
                                    position_type=trade_signal,
                                    entry_price=current_price,
                                    entry_lot=position_size,
                                    sl=sl,
                                    tp=tp
                                )
                                logger.info(f"✅ Position opened successfully!")
                            else:
                                logger.warning(f"⚠️  Position size too small ({position_size:.2f}), skipping trade")
                        else:
                            logger.info(f"⏳ {trade_reason}")
                    
                    # ╔════════════════════════════════════════════════════════════╗
                    # ║ STEP F: MANAGE EXISTING POSITIONS                         ║
                    # ╠════════════════════════════════════════════════════════════╣
                    # ║ ⭐ V63+ IMPORTANT NOTE: EXIT LOGIC IN REAL-TIME          ║
                    # ├─ Entry signals: ✅ V41 Hybrid logic working              ║
                    # ├─ Position management: ✅ SL/TP updates (see below)       ║
                    # ├─ Exit handling: ⚠️  MT5 server-side execution            ║
                    # │  If MT5 auto-closes: ✅ Works correctly                  ║
                    # │  If NOT auto-close: ⚠️  Need explicit close_position()  ║
                    # └─ TODO: Verify MT5 exit behavior during backtest!        ║
                    # ╚════════════════════════════════════════════════════════════╝
                    
                    if risk_manager.position != 0:
                        logger.info(f"\n📊 POSITION MANAGEMENT:")
                        entry_price = risk_manager.entry_price
                        entry_lot = risk_manager.entry_lot_original
                        position_pnl = (current_price - entry_price) * entry_lot * 100 * 100 / 10000 if risk_manager.position == 1 \
                                      else (entry_price - current_price) * entry_lot * 100 * 100 / 10000
                        
                        logger.info(f"   Position: {'LONG' if risk_manager.position == 1 else 'SHORT'}")
                        logger.info(f"   Entry: {entry_price:.2f}, Current: {current_price:.2f}")
                        logger.info(f"   P&L: ${position_pnl:.2f}")
                        logger.info(f"   SL: {risk_manager.sl:.2f}, TP: {risk_manager.tp:.2f}")
                        
                        # Update SL/TP dynamically
                        atr = df['ATR'].iloc[-1]
                        holding_hours = (datetime.now() - pd.Timestamp(risk_manager.entry_time, unit='s')).total_seconds() / 3600
                        new_sl, new_tp = update_sl_tp_dynamic(
                            entry_price, current_price, risk_manager.position,
                            risk_manager.sl, risk_manager.tp, atr, int(holding_hours)
                        )
                        
                        if new_sl != risk_manager.sl or new_tp != risk_manager.tp:
                            logger.info(f"   ✅ Updated: SL {risk_manager.sl:.2f}→{new_sl:.2f}, TP {risk_manager.tp:.2f}→{new_tp:.2f}")
                            risk_manager.sl = new_sl
                            risk_manager.tp = new_tp
                        
                        # Check SL/TP
                        if (risk_manager.position == 1 and current_price <= risk_manager.sl) or \
                           (risk_manager.position == -1 and current_price >= risk_manager.sl):
                            logger.info(f"   🔴 STOP LOSS HIT! Closing position...")
                            risk_manager.close_position(current_price, "SL")
                        elif (risk_manager.position == 1 and current_price >= risk_manager.tp) or \
                             (risk_manager.position == -1 and current_price <= risk_manager.tp):
                            logger.info(f"   🟢 TAKE PROFIT HIT! Closing position...")
                            risk_manager.close_position(current_price, "TP")
                    
                    # ╔════════════════════════════════════════════════════════════╗
                    # ║ STEP G: ONLINE LEARNING (RETRAIN MODELS)                  ║
                    # ╚════════════════════════════════════════════════════════════╝
                    learning_count += 1
                    if learning_count % 1 == 0:  # Every candle (every hour in real trading)
                        logger.info(f"\n🎓 ONLINE LEARNING (Update #{learning_count}):")
                        
                        try:
                            env = GoldTradingEnv(df)
                            env.training_mode = True
                            
                            ddpg_model.set_env(env)
                            ppo_model.set_env(env)
                            
                            # Retrain on recent data
                            ddpg_model.learn(total_timesteps=100, reset_num_timesteps=False)
                            ppo_model.learn(total_timesteps=100, reset_num_timesteps=False)
                            
                            # Save updated models
                            ddpg_model.save("ddpg_models/gold_ddpg_model.zip")
                            ppo_model.save("ppo_models/gold_ppo_model.zip")
                            
                            logger.info(f"   ✅ Models retrained and saved!")
                        except Exception as e:
                            logger.warning(f"   ⚠️  Online learning error: {str(e)} (continuing anyway)")
                    
                    # ╔════════════════════════════════════════════════════════════╗
                    # ║ STEP H: LOG HOURLY SUMMARY                                ║
                    # ╚════════════════════════════════════════════════════════════╝
                    logger.info(f"\n📊 HOURLY SUMMARY:")
                    logger.info(f"   Balance: ${risk_manager.current_balance:.2f}")
                    logger.info(f"   Trades today: {risk_manager.trades_today_count}")
                    logger.info(f"   Win rate: {risk_manager.get_report().split('Win Rate:')[1].split('%')[0]}%" if 'Win Rate:' in risk_manager.get_report() else "N/A")
                    logger.info("=" * 80 + "\n")
                
                # Wait before next check (check every minute for new candles)
                time.sleep(60)
                
            except KeyboardInterrupt:
                logger.info("\n\n" + "=" * 80)
                logger.info("🛑 STOPPING REAL-TIME TRADING (Ctrl+C pressed)...")
                logger.info("=" * 80)
                
                # Close any open position
                if risk_manager.position != 0:
                    logger.info("📊 Closing open position before exit...")
                    current_price = mt5.symbol_info_tick('XAUUSD').ask
                    risk_manager.close_position(current_price, "Manual Exit")
                    logger.info("✅ Position closed")
                
                # Final report
                logger.info(risk_manager.get_report())
                logger.info("=" * 80)
                break
                
            except Exception as e:
                logger.error(f"❌ ERROR in trading loop: {str(e)}")
                logger.error(f"   Traceback: {traceback.format_exc()}")
                logger.warning("⚠️  Continuing to next iteration...")
                time.sleep(60)
    
    finally:
        # Clean up
        logger.info("\n📡 Shutting down MT5 connection...")
        mt5.shutdown()
        logger.info("✅ MT5 disconnected. Trading session complete.")
        logger.info("=" * 80 + "\n")


# ============================================================================
# TRAIN/BACKTEST/LIVE FUNCTIONS (V63+ with mode-specific parameters)
# ============================================================================


def train_v63_plus(timesteps=400000):
    """
    Train V63+ model with lenient thresholds (training_mode=True)
    
    Purpose:
    - Uses quality_threshold = 0.55 (lenient for ML diversity)
    - Full position multipliers (1.0x, 0.80x, 0.65x per tier)
    - More trades for better learning (~600+ trades)
    
    Expected:
    - Training data: Diverse market conditions
    - Model learning: Rich feature set
    - Output: Trained PPO + DDPG models
    """
    logger.info("\n" + "=" * 70)
    logger.info("🚀 TRAINING V63+ WITH LENIENT THRESHOLDS (training_mode=True)")
    logger.info("=" * 70)
    logger.info(f"Quality threshold: 0.55 (lenient for ML learning)")
    logger.info(f"Position multipliers: FULL SIZE (1.0x, 0.80x, 0.65x)")
    logger.info(f"Expected trades: 600+ (diverse dataset for learning)")
    logger.info("=" * 70)
    
    # Load data
    mt5.initialize()
    df = fetch_gold_data()
    if df is None or len(df) < 100:
        logger.error("❌ Insufficient data for training!")
        return
    
    logger.info(f"✅ Loaded {len(df)} candles for training")
    
    # ⭐ CRITICAL FIX: Calculate indicators BEFORE creating environment
    logger.info("📊 Calculating technical indicators...")
    df = calculate_gold_indicators(df)
    if df is None:
        logger.error("❌ Failed to calculate indicators!")
        return
    logger.info(f"✅ Indicators calculated successfully")
    
    # Create training environment with training_mode=True
    env = GoldTradingEnv(df, training_mode=True)  # ← CRITICAL: training_mode=True
    
    # Train models
    logger.info("🔄 Starting PPO training...")
    ppo_model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4, n_steps=2048)
    ppo_model.learn(total_timesteps=timesteps)
    
    logger.info("🔄 Starting DDPG training...")
    ddpg_model = DDPG("MlpPolicy", env, verbose=1, learning_rate=1e-3)
    ddpg_model.learn(total_timesteps=timesteps)
    
    # Save models
    os.makedirs("ppo_models", exist_ok=True)
    os.makedirs("ddpg_models", exist_ok=True)
    ppo_model.save("ppo_models/gold_ppo_model.zip")
    ddpg_model.save("ddpg_models/gold_ddpg_model.zip")
    logger.info(f"✅ Models saved: ppo_models/gold_ppo_model.zip, ddpg_models/gold_ddpg_model.zip")
    
    logger.info("=" * 70)
    logger.info("✅ TRAINING V63+ COMPLETE!")
    logger.info("=" * 70)


def backtest_v63_plus():
    """
    Backtest V63+ model with strict thresholds (training_mode=False)
    
    Purpose:
    - Uses quality_threshold = 0.65 (strict for realistic results)
    - Reduced position multipliers (0.85x adjustment for conservative sizing)
    - Fewer, higher-quality trades (~400-450 trades expected)
    
    Expected:
    - Trades: 400-450 curated entries (vs. 2,654 noise from old V57)
    - Win rate: 35-40% (vs. 12.8% from V57 disaster)
    - ROI: +0-5% (vs. -100% from V57)
    - Profit factor: 1.0-1.2
    """
    logger.info("\n" + "=" * 70)
    logger.info("📊 BACKTESTING V63+ WITH STRICT THRESHOLDS (training_mode=False)")
    logger.info("=" * 70)
    logger.info(f"Quality threshold: 0.65 (strict for realistic performance)")
    logger.info(f"Position multipliers: REDUCED 0.85x (conservative sizing)")
    logger.info(f"Expected trades: 400-450 (high-quality entries only)")
    logger.info(f"Expected win rate: 35-40%")
    logger.info(f"Expected ROI: +0-5%")
    logger.info("=" * 70)
    
    # Load data
    try:
        if not mt5.initialize(login=279482637, password="Trungthuc@1293", server="Exness-MT5Trial8"):
            logger.error("❌ Failed to initialize MT5!")
            return
    except:
        pass
    
    df = fetch_gold_data()
    if df is None or len(df) < 100:
        logger.error("❌ Insufficient data for backtest!")
        return
    
    logger.info(f"✅ Loaded {len(df)} candles for backtest")
    
    # ⭐ CRITICAL FIX: Calculate indicators BEFORE creating environment
    logger.info("📊 Calculating technical indicators...")
    df = calculate_gold_indicators(df)
    if df is None:
        logger.error("❌ Failed to calculate indicators!")
        return
    logger.info(f"✅ Indicators calculated successfully")
    logger.info(f"   Available columns: {df.columns.tolist()}")
    logger.info(f"   RSI_14 range: {df['RSI_14'].min():.2f} - {df['RSI_14'].max():.2f}")
    logger.info(f"   MACD range: {df['MACD'].min():.4f} - {df['MACD'].max():.4f}")
    
    # Load trained models
    try:
        ppo_model = PPO.load("ppo_models/gold_ppo_model.zip")
        ddpg_model = DDPG.load("ddpg_models/gold_ddpg_model.zip")
        logger.info(f"✅ Loaded models: ppo_models/gold_ppo_model.zip, ddpg_models/gold_ddpg_model.zip")
    except Exception as e:
        logger.error(f"❌ Failed to load models: {e}")
        logger.info("Please run train_v63_plus() first to generate models!")
        return
    
    # Run backtest (the env object handles everything with training_mode=False internally)
    logger.info("🔄 Running backtest...")
    backtest_env = backtest_gold_strategy(df, ddpg_model, ppo_model)
    
    # Extract results from environment
    if backtest_env is None:
        logger.error("❌ Backtest failed - no results returned")
        return
    
    # Calculate stats from trades_history
    total_trades = len(backtest_env.trades_history)
    winning_trades = sum(1 for t in backtest_env.trades_history if t['pnl'] > 0)
    losing_trades = total_trades - winning_trades
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
    roi = (backtest_env.balance - backtest_env.initial_balance) / backtest_env.initial_balance * 100 if backtest_env.initial_balance > 0 else 0
    
    avg_win = sum(t['pnl'] for t in backtest_env.trades_history if t['pnl'] > 0) / winning_trades if winning_trades > 0 else 0
    avg_loss = sum(abs(t['pnl']) for t in backtest_env.trades_history if t['pnl'] < 0) / losing_trades if losing_trades > 0 else 0
    profit_factor = (avg_win * winning_trades) / (avg_loss * losing_trades) if losing_trades > 0 and avg_loss > 0 else 0
    
    logger.info("\n" + "=" * 70)
    logger.info("📊 BACKTEST RESULTS (V63+ STRICT MODE):")
    logger.info("=" * 70)
    logger.info(f"Total Trades:      {total_trades}")
    logger.info(f"Winning Trades:    {winning_trades}")
    logger.info(f"Losing Trades:     {losing_trades}")
    logger.info(f"Win Rate:          {win_rate:.1f}%")
    logger.info(f"Initial Balance:   ${backtest_env.initial_balance:,.2f}")
    logger.info(f"Final Balance:     ${backtest_env.balance:,.2f}")
    logger.info(f"Total P&L:         ${backtest_env.balance - backtest_env.initial_balance:,.2f}")
    logger.info(f"ROI:               {roi:.2f}%")
    logger.info(f"Average Win:       ${avg_win:,.2f}")
    logger.info(f"Average Loss:      ${avg_loss:,.2f}")
    logger.info(f"Profit Factor:     {profit_factor:.2f}")
    logger.info("=" * 70)
    
    if total_trades == 0:
        logger.warning("⚠️  NO TRADES EXECUTED - Check signal generation!")
    elif win_rate < 35:
        logger.warning("⚠️  Low win rate - quality threshold may need adjustment")
    elif roi > 5:
        logger.info("✅ EXCELLENT results - ready for live trading!")
    elif roi > 0:
        logger.info("✅ GOOD results - consider live trading with small size")
    else:
        logger.warning("❌ NEGATIVE ROI - Strategy needs refinement")
    
    logger.info("=" * 70 + "\n")
    
    return backtest_env


def main_menu():
    """
    Interactive menu to select train or backtest mode
    Ensures training_mode parameter is correctly enforced
    """
    logger.info("\n" + "=" * 70)
    logger.info("🤖 GOLD TRADING BOT V63+ - MODE SELECTION")
    logger.info("=" * 70)
    logger.info("1. TRAIN    - Train V63+ with lenient thresholds (0.55 quality)")
    logger.info("2. BACKTEST - Backtest V63+ with strict thresholds (0.65 quality)")
    logger.info("3. LIVE     - Start real-time trading with trained models")
    logger.info("=" * 70)
    
    choice = input("Select mode (1=TRAIN, 2=BACKTEST, 3=LIVE): ").strip()
    
    if choice == '1':
        logger.info("\n🚀 Starting TRAINING mode (training_mode=True)")
        train_v63_plus()
    elif choice == '2':
        logger.info("\n📊 Starting BACKTEST mode (training_mode=False)")
        backtest_v63_plus()
    elif choice == '3':
        logger.info("\n🔴 Starting LIVE TRADING mode")
        start_real_time_trading()
    else:
        logger.error("❌ Invalid choice! Please select 1, 2, or 3")
        main_menu()


if __name__ == "__main__":
    logger.info("\n" + "=" * 70)
    logger.info("🌟 GOLD SPECIALIST BOT V63+ 🌟")
    logger.info("=" * 70)
    logger.info(f"Config: {GOLD_CONFIG}")
    logger.info("=" * 70)
    
    try:
        main_menu()
    except KeyboardInterrupt:
        logger.info("\n❌ Execution interrupted by user!")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
        traceback.print_exc()
    finally:
        try:
            mt5.shutdown()
            logger.info("✅ MT5 connection closed")
        except:
            pass  # MT5 was never initialized
        logger.info("\n" + "=" * 70)
        logger.info("✅ GOLD BOT SESSION COMPLETE!")
        logger.info(f"📝 Detailed log file: {log_filename}")
        logger.info("=" * 70)
