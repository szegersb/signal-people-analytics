"""Módulo de remuestreo, interpolación y análisis espectral preliminar (PSD).

Transforma procesos puntuales asincrónicos (marcas temporales de correos o commits)
y mediciones continuas intermitentes en series temporales discretas equiespaciadas
con frecuencia de muestreo constante ``fs`` expresada en ciclos/día.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import CubicSpline


def _normalize_freq_str(freq: str) -> str:
    """Normaliza cadenas de frecuencia de pandas (ej. 'h' -> '1h', '6h' -> '6h')."""
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("El parámetro 'freq' debe ser una cadena no vacía (ej. '6h', '1D').")
    cleaned = freq.strip()
    if cleaned[0].isalpha():
        cleaned = f"1{cleaned}"
    return cleaned


def freq_to_fs_per_day(freq: str) -> float:
    """Convierte una frecuencia temporal de pandas a frecuencia de muestreo en muestras/día.

    Parameters
    ----------
    freq : str
        Cadena de frecuencia fija compatible con ``pandas.Timedelta``
        (por ejemplo, ``"1h"``, ``"6h"``, ``"12h"``, ``"1D"``).

    Returns
    -------
    float
        Frecuencia de muestreo ``fs`` expresada en muestras (ciclos) por día.
        Por ejemplo, ``"6h"`` devuelve ``4.0``.

    Raises
    ------
    ValueError
        Si ``freq`` es vacía, inválida o representa un intervalo no positivo.
    """
    normalized_freq = _normalize_freq_str(freq)
    step = pd.Timedelta(normalized_freq)
    if step <= pd.Timedelta(0):
        raise ValueError(f"La frecuencia debe representar un intervalo positivo, recibido: {freq!r}.")
    return float(pd.Timedelta("1D") / step)


def events_to_count_series(
    timestamps: pd.Series,
    freq: str = "6h",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Convierte marcas temporales de eventos puntuales en una serie de conteos uniforme.

    Normaliza las marcas de tiempo a UTC, construye una grilla temporal continua sin
    huecos con paso ``freq`` y contabiliza los eventos por intervalo. Los intervalos
    sin actividad (noches, fines de semana, feriados) se preservan como ceros reales
    sin aplicar interpolación.

    Parameters
    ----------
    timestamps : pd.Series
        Serie con marcas de tiempo de eventos individuales (strings o datetimes,
        con o sin zona horaria).
    freq : str, default="6h"
        Paso de la grilla temporal uniforme (ej. ``"1h"``, ``"6h"``, ``"1D"``).
    start_date : str | None, default=None
        Fecha/hora inicial opcional para acotar o extender el inicio del índice en UTC.
    end_date : str | None, default=None
        Fecha/hora final opcional para acotar o extender el fin del índice en UTC.

    Returns
    -------
    pd.DataFrame
        DataFrame indexado por un ``DatetimeIndex`` continuo en UTC (nombre ``"timestamp"``)
        con una única columna entera ``"event_count"``.

    Raises
    ------
    ValueError
        Si no hay eventos válidos y no se especifican ambos bordes ``start_date`` y
        ``end_date``, o si ``end_date < start_date``.
    """
    normalized_freq = _normalize_freq_str(freq)
    _ = freq_to_fs_per_day(normalized_freq)  # Valida que freq sea un intervalo positivo

    ts = pd.to_datetime(pd.Series(timestamps), utc=True).dropna()

    start_ts = pd.Timestamp(pd.to_datetime(start_date, utc=True)) if start_date is not None else None
    end_ts = pd.Timestamp(pd.to_datetime(end_date, utc=True)) if end_date is not None else None

    if start_ts is not None and end_ts is not None and end_ts < start_ts:
        raise ValueError(
            f"'end_date' ({end_ts}) no puede ser anterior a 'start_date' ({start_ts})."
        )

    if start_ts is not None:
        ts = ts[ts >= start_ts]
    if end_ts is not None:
        ts = ts[ts <= end_ts]

    if ts.empty:
        if start_ts is None or end_ts is None:
            raise ValueError(
                "No existen timestamps válidos en el rango indicado y no se definieron "
                "ambos límites 'start_date' y 'end_date'."
            )
        full_index = pd.date_range(start=start_ts, end=end_ts, freq=normalized_freq, tz="UTC")
        full_index.name = "timestamp"
        return pd.DataFrame({"event_count": np.zeros(len(full_index), dtype=np.int64)}, index=full_index)

    origin: str | pd.Timestamp = start_ts if start_ts is not None else "start_day"
    binned_counts = (
        pd.Series(1, index=pd.DatetimeIndex(ts))
        .resample(normalized_freq, origin=origin)
        .sum()
    )

    grid_start = start_ts if start_ts is not None else binned_counts.index[0]
    grid_end = end_ts if end_ts is not None else binned_counts.index[-1]

    full_index = pd.date_range(start=grid_start, end=grid_end, freq=normalized_freq, tz="UTC")
    full_index.name = "timestamp"

    aligned_counts = binned_counts.reindex(full_index, fill_value=0).astype(np.int64)
    return pd.DataFrame({"event_count": aligned_counts}, index=full_index)


def interpolate_intermittent_series(
    series: pd.Series,
    clip_min: float | None = None,
) -> pd.DataFrame:
    """Interpola una serie continua intermitente comparando distintos esquemas de reconstrucción.

    Diseñada para magnitudes que solo están definidas cuando ocurre actividad (por ejemplo,
    latencia de respuesta a correos o tiempo entre commits), donde los intervalos vacíos
    contienen ``NaN`` genuinos.

    Parameters
    ----------
    series : pd.Series
        Serie numérica indexada por ``DatetimeIndex`` o ``TimedeltaIndex`` con posibles ``NaN``.
    clip_min : float | None, default=None
        Cota inferior opcional aplicada a ``interp_spline``. Si es ``None``, se conserva la
        salida sin recortar para permitir analizar sobreoscilaciones (*ringing*) en huecos largos.

    Returns
    -------
    pd.DataFrame
        DataFrame con el mismo índice temporal que ``series`` (ordenado cronológicamente) y
        las columnas:
        - ``raw``: serie original con ``NaN``.
        - ``interp_ffill``: retención de orden cero (``ffill`` + ``bfill`` en bordes).
        - ``interp_linear``: interpolación lineal ponderada por tiempo (``method="time"``
          + relleno constante en bordes iniciales/finales).
        - ``interp_spline``: interpolación mediante ``scipy.interpolate.CubicSpline`` sobre
          las muestras válidas (con relleno constante fuera del soporte observado y recorte
          inferior opcional ``clip_min``).

    Raises
    ------
    TypeError
        Si el índice de ``series`` no es ``DatetimeIndex`` ni ``TimedeltaIndex``.
    ValueError
        Si la serie carece de valores válidos o presenta marcas temporales duplicadas.
    """
    if not isinstance(series.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        raise TypeError(
            "La serie debe estar indexada por un DatetimeIndex o TimedeltaIndex "
            "para soportar interpolación temporal (method='time')."
        )

    s_raw = series.astype(float).sort_index()
    if s_raw.index.has_duplicates:
        raise ValueError("El índice temporal de la serie contiene marcas duplicadas.")

    valid_mask = s_raw.notna().to_numpy()
    n_valid = int(valid_mask.sum())
    if n_valid == 0:
        raise ValueError("La serie no contiene observaciones válidas (todos los valores son NaN).")

    interp_ffill = s_raw.ffill().bfill()
    interp_linear = s_raw.interpolate(method="time").bfill().ffill()

    if n_valid == 1:
        interp_spline = interp_ffill.copy()
    else:
        if isinstance(s_raw.index, pd.DatetimeIndex):
            t_days = (s_raw.index - s_raw.index[0]).total_seconds().to_numpy(dtype=float) / 86400.0
        else:
            t_days = s_raw.index.total_seconds().to_numpy(dtype=float) / 86400.0

        y_valid = s_raw.to_numpy(dtype=float)[valid_mask]
        cs = CubicSpline(t_days[valid_mask], y_valid, extrapolate=False)
        interp_spline = pd.Series(cs(t_days), index=s_raw.index).bfill().ffill()

    if clip_min is not None:
        interp_spline = interp_spline.clip(lower=clip_min)

    return pd.DataFrame(
        {
            "raw": s_raw,
            "interp_ffill": interp_ffill,
            "interp_linear": interp_linear,
            "interp_spline": interp_spline,
        },
        index=s_raw.index,
    )


def compute_psd_welch(
    df: pd.DataFrame,
    columns: list[str],
    fs: float,
    nperseg: int | None = None,
) -> pd.DataFrame:
    """Calcula la Densidad Espectral de Potencia (PSD) mediante el método de Welch.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con las señales temporales muestreadas uniformemente.
    columns : list[str]
        Lista de nombres de columnas en ``df`` sobre las cuales estimar la PSD.
    fs : float
        Frecuencia de muestreo en muestras (ciclos) por día.
    nperseg : int | None, default=None
        Longitud de cada segmento de Welch. Si es ``None``, se ajusta automáticamente
        a ``min(256, len(df))``.

    Returns
    -------
    pd.DataFrame
        DataFrame indexado por ``freq_cycles_per_day`` con una columna PSD por cada
        señal solicitada en ``columns``.

    Raises
    ------
    ValueError
        Si ``df`` está vacío, ``columns`` está vacía, ``fs <= 0``, ``nperseg <= 0`` o
        alguna columna seleccionada contiene ``NaN``.
    KeyError
        Si alguna columna solicitada no existe en ``df``.
    """
    if df.empty:
        raise ValueError("El DataFrame está vacío; no se puede estimar la PSD.")
    if not columns:
        raise ValueError("Debe especificarse al menos una columna en 'columns'.")
    if fs <= 0:
        raise ValueError(f"La frecuencia de muestreo 'fs' debe ser mayor a 0, recibido: {fs}.")

    missing_cols = [col for col in columns if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Columnas ausentes en el DataFrame: {missing_cols}.")

    effective_nperseg = min(256, len(df)) if nperseg is None else min(nperseg, len(df))
    if effective_nperseg <= 0:
        raise ValueError(f"'nperseg' debe ser un entero positivo, recibido: {nperseg}.")

    psd_dict: dict[str, np.ndarray] = {}
    freqs_out: np.ndarray | None = None

    for col in columns:
        values = df[col].to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError(
                f"La columna {col!r} contiene valores NaN. Utilice una serie sin huecos "
                "o interpolada antes de calcular la PSD."
            )
        freqs, psd = signal.welch(
            values,
            fs=fs,
            nperseg=effective_nperseg,
            detrend="constant",
        )
        if freqs_out is None:
            freqs_out = freqs
        psd_dict[col] = psd

    freq_index = pd.Index(freqs_out, name="freq_cycles_per_day")
    return pd.DataFrame(psd_dict, index=freq_index)


if __name__ == "__main__":
    rng = np.random.default_rng(seed=42)

    # 1. Verificación de conversión de frecuencia a muestras/día
    freq_step = "6h"
    fs_day = freq_to_fs_per_day(freq_step)
    assert np.isclose(fs_day, 4.0), f"Se esperaba fs=4.0 para '6h', obtenido {fs_day}"

    # 2. Simulación de proceso puntual inhomogéneo con ciclo diario (f=1.0) y semanal (f=1/7)
    n_days = 180
    dt_sim_hours = 0.25  # Grilla fina de 15 min para generar timestamps de eventos
    t_days = np.arange(0, n_days, dt_sim_hours / 24.0)

    f_daily = 1.0
    f_weekly = 1.0 / 7.0  # ~0.142857 ciclos/día

    # Tasa instantánea >= 0 (eventos/hora) con modulación circadiana y laboral semanal
    rate_per_hour = np.clip(
        1.2
        + 0.75 * np.cos(2.0 * np.pi * f_daily * t_days)
        + 0.45 * np.cos(2.0 * np.pi * f_weekly * t_days),
        a_min=0.0,
        a_max=None,
    )
    counts_fine = rng.poisson(lam=rate_per_hour * dt_sim_hours)

    base_start = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    event_offsets = np.repeat(t_days, counts_fine) + rng.uniform(
        0.0, dt_sim_hours / 24.0, size=int(counts_fine.sum())
    )
    synthetic_timestamps = pd.Series(base_start + pd.to_timedelta(event_offsets, unit="D"))

    # 3. Construcción de serie de conteos equiespaciada
    counts_df = events_to_count_series(
        synthetic_timestamps,
        freq=freq_step,
        start_date="2025-01-01 00:00:00",
        end_date="2025-06-29 18:00:00",
    )
    assert len(counts_df) == n_days * int(fs_day)
    assert counts_df.index.tz is not None and str(counts_df.index.tz) == "UTC"

    # 4. Estimación espectral Welch y detección de picos dominantes
    psd_df = compute_psd_welch(counts_df, columns=["event_count"], fs=fs_day)
    psd_vals = psd_df["event_count"].to_numpy()
    freqs = psd_df.index.to_numpy()

    peak_indices, _ = signal.find_peaks(psd_vals)
    top_two_idx = peak_indices[np.argsort(psd_vals[peak_indices])[-2:]]
    detected_peaks = np.sort(freqs[top_two_idx])

    weekly_peak, daily_peak = detected_peaks[0], detected_peaks[1]
    assert np.isclose(weekly_peak, f_weekly, atol=0.02), (
        f"Pico semanal fuera de rango esperado (~0.143): {weekly_peak:.4f}"
    )
    assert np.isclose(daily_peak, f_daily, atol=0.02), (
        f"Pico diario fuera de rango esperado (1.000): {daily_peak:.4f}"
    )

    # 5. Verificación rápida de interpolación en serie intermitente con huecos
    t_grid_days = np.arange(len(counts_df)) / fs_day
    continuous_signal = pd.Series(
        2.0 + np.sin(2.0 * np.pi * f_daily * t_grid_days) + 0.5 * np.cos(2.0 * np.pi * f_weekly * t_grid_days),
        index=counts_df.index,
    )
    intermittent_signal = continuous_signal.mask(counts_df["event_count"] == 0)
    interp_df = interpolate_intermittent_series(intermittent_signal, clip_min=None)
    assert list(interp_df.columns) == ["raw", "interp_ffill", "interp_linear", "interp_spline"]
    assert interp_df[["interp_ffill", "interp_linear", "interp_spline"]].isna().sum().sum() == 0

    print("=== Test rápido de src/resampling.py superado exitosamente ===")
    print(f"Frecuencia de muestreo (freq='{freq_step}'): fs = {fs_day:.1f} muestras/día")
    print(f"Longitud de la serie remuestreada: {len(counts_df)} muestras ({ (counts_df['event_count'] == 0).sum() } ceros reales)")
    print(f"Pico semanal detectado : f = {weekly_peak:.4f} ciclos/día (teórico ≈ {f_weekly:.4f})")
    print(f"Pico diario detectado  : f = {daily_peak:.4f} ciclos/día (teórico = {f_daily:.4f})")
