import pandas as pd


def BollingerBands(df: pd.DataFrame, window=20, sigmas=2) -> pd.DataFrame:
    high_low_close = (df.high + df.low + df.close) / 3
    stddev = high_low_close.rolling(window=window).std()
    df["BB_MA"] = high_low_close.rolling(window=window).mean()
    df["BB_UP"] = df["BB_MA"] + stddev * sigmas
    df["BB_DOWN"] = df["BB_MA"] - stddev * sigmas

    return df


def AverageTrueRange(df: pd.DataFrame, window=14) -> pd.DataFrame:
    prev_close = df.close.shift(1)
    true_range1 = df.high - df.low
    true_range2 = df.high - prev_close
    true_range3 = df.prev_close - df.low
    true_range = pd.DataFrame(
        {"tr1": true_range1, "tr2": true_range2, "tr3": true_range3}
    ).max(axis=1)
    df[f"ATR_{window}"] = true_range.rolling(window=window).mean()

    return df


def KeltnerChannels(df: pd.DataFrame, window_ema=20, window_atr=10) -> pd.DataFrame:
    df["EMA"] = df.close.ewm(span=window_ema, min_periods=window_ema).mean()
    df = AverageTrueRange(df, window=window_atr)
    c_atr = f"ATR_{window_atr}"
    df["KeUp"] = df[c_atr] * 2 + df.EMA
    df["KeLo"] = df.EMA - df[c_atr] * 2
    df.drop(c_atr, axis=1, inplace=True)

    return df


def RSI(df: pd.DataFrame, window=14) -> pd.DataFrame:
    alpha = 1.0 / window
    gains = df.close.diff()

    wins = pd.Series([x if x >= 0 else 0.0 for x in gains], name="wins")
    losses = pd.Series([x * -1 if x < 0 else 0.0 for x in gains], name="losses")

    wins_rma = wins.ewm(min_periods=window, alpha=alpha).mean()
    losses_rma = losses.ewm(min_periods=window, alpha=alpha).mean()

    rs = wins_rma / losses_rma

    df[f"RSI_{window}"] = 100.0 - (100 / (1.0 + rs))
    return df


def MACD(df: pd.DataFrame, n_slow=26, n_fast=12, n_signal=9) -> pd.DataFrame:
    ema_long = df.close.ewm(min_periods=n_slow, span=n_slow).mean()
    ema_short = df.close.ewm(min_periods=n_fast, span=n_fast).mean()

    df["MACD"] = ema_short - ema_long
    df["SIGNAL"] = df.MACD.ewm(min_periods=n_signal, span=n_signal).mean()
    df["HIST"] = df.MACD - df.SIGNAL

    return df
