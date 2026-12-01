"""Módulo de ingesta en streaming y generación de señales del Enron Email Corpus (Dataset A).

Procesa el dataset crudo de correos de Enron por bloques (sin cargar el archivo
completo en memoria), estima latencias de respuesta por hilo de conversación y
construye series temporales equiespaciadas de tráfico entrante/saliente y tiempos
de respuesta, incluyendo un generador sintético de respaldo (*fallback*).
"""

from __future__ import annotations

import os
import re
import sys
from datetime import timezone
from email.parser import HeaderParser
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.resampling import (
        _normalize_freq_str,
        events_to_count_series,
        freq_to_fs_per_day,
        interpolate_intermittent_series,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.resampling import (
        _normalize_freq_str,
        events_to_count_series,
        freq_to_fs_per_day,
        interpolate_intermittent_series,
    )


ENRON_PROFILES: dict[str, dict[str, str | None]] = {
    "skilling-j": {
        "email_match": "skilling",
        "group": "turnover",
        "exit_date": "2001-08-14",
    },
    "kaminski-v": {
        "email_match": "kaminski",
        "group": "turnover",
        "exit_date": "2001-10-01",
    },
    "delainey-d": {
        "email_match": "delainey",
        "group": "turnover",
        "exit_date": "2001-02-01",
    },
    "lay-k": {
        "email_match": "lay",
        "group": "control_crisis",
        "exit_date": "2002-01-23",
    },
    "dasovich-j": {
        "email_match": "dasovich",
        "group": "control_active",
        "exit_date": None,
    },
    "beck-s": {
        "email_match": "beck",
        "group": "control_active",
        "exit_date": None,
    },
}

_METADATA_COLUMNS = [
    "employee",
    "folder",
    "direction",
    "sender",
    "recipient",
    "timestamp",
    "subject",
]

_SIGNAL_COLUMNS = [
    "timestamp",
    "employee",
    "group",
    "exit_date",
    "is_synthetic",
    "sent_count",
    "received_count",
    "response_lag_raw",
    "response_lag_linear",
    "response_lag_spline",
]

_SUBJECT_PREFIX_RE = re.compile(r"^(?:\s*(?:re|fw|fwd)\s*:\s*)+", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def _save_parquet(df: pd.DataFrame, path: str) -> None:
    """Exporta un DataFrame a formato Parquet informando claramente si falta pyarrow."""
    try:
        df.to_parquet(path, index=False)
    except ImportError as exc:
        raise ImportError(
            "No se encontró un motor Parquet ('pyarrow'). "
            "Instalalo ejecutando: pip install -r requirements.txt"
        ) from exc


def _clean_header_value(val: str | None) -> str:
    """Limpia encabezados MIME plegados (saltos de línea y tabulaciones) en una sola línea."""
    if not val:
        return ""
    return _WHITESPACE_RE.sub(" ", str(val)).strip()


def _parse_email_date_utc(date_str: str | None) -> str | None:
    """Parsea el encabezado Date de un correo RFC 2822 a string ISO-8601 en UTC."""
    if not date_str or not date_str.strip():
        return None
    raw = date_str.strip()
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        if dt.year < 1970 or dt.year > 2030:
            return None
        return dt.isoformat()
    except Exception:
        ts = pd.to_datetime(raw, utc=True, errors="coerce")
        if pd.isna(ts) or ts.year < 1970 or ts.year > 2030:
            return None
        return ts.isoformat()


def _normalize_subject(subject_series: pd.Series) -> pd.Series:
    """Normaliza asuntos en minúsculas eliminando prefijos repetidos re:, fw:, fwd:."""
    cleaned = (
        subject_series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(_SUBJECT_PREFIX_RE, "", regex=True)
        .str.replace(_WHITESPACE_RE, " ", regex=True)
        .str.strip()
    )
    return cleaned


def extract_enron_headers_streaming(
    raw_emails_csv: str,
    output_metadata_csv: str = "data/raw/enron_metadata.csv",
    chunksize: int = 25000,
    target_employees: list[str] | None = None,
) -> str:
    """Extrae metadatos de encabezados del CSV crudo de Enron (Kaggle) en modo streaming.

    Filtra tempranamente por casilla de empleado antes de invocar ``HeaderParser``
    para minimizar el uso de CPU y memoria RAM.

    Parameters
    ----------
    raw_emails_csv : str
        Ruta al archivo CSV crudo de Kaggle con columnas ``file`` y ``message``.
    output_metadata_csv : str, default="data/raw/enron_metadata.csv"
        Ruta del CSV liviano de salida donde volcar incrementalmente los encabezados.
    chunksize : int, default=25000
        Cantidad de filas leídas por bloque en ``pandas.read_csv``.
    target_employees : list[str] | None, default=None
        Lista de casillas a conservar (ej. ``["skilling-j", "kaminski-v"]``). Si es
        ``None``, utiliza todas las claves de ``ENRON_PROFILES``.

    Returns
    -------
    str
        Ruta del archivo ``output_metadata_csv`` generado.
    """
    if not os.path.exists(raw_emails_csv):
        raise FileNotFoundError(f"No se encontró el archivo crudo de Enron: {raw_emails_csv!r}")

    target_set = set(target_employees) if target_employees is not None else set(ENRON_PROFILES.keys())
    email_match_map: dict[str, str] = {}
    for emp in target_set:
        if emp in ENRON_PROFILES and ENRON_PROFILES[emp].get("email_match"):
            email_match_map[emp] = str(ENRON_PROFILES[emp]["email_match"]).lower()
        else:
            email_match_map[emp] = emp.split("-")[0].lower()

    out_parent = os.path.dirname(os.path.abspath(output_metadata_csv))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)

    # Inicializa el archivo con su encabezado
    pd.DataFrame(columns=_METADATA_COLUMNS).to_csv(output_metadata_csv, index=False, encoding="utf-8")

    header_parser = HeaderParser()

    reader = pd.read_csv(
        raw_emails_csv,
        usecols=["file", "message"],
        chunksize=chunksize,
        dtype={"file": str, "message": str},
    )

    for chunk in reader:
        chunk = chunk.dropna(subset=["file", "message"])
        if chunk.empty:
            continue

        norm_paths = chunk["file"].str.replace("\\", "/", regex=False).str.lstrip("/")
        # Soporta tanto 'skilling-j/sent/1.' (Kaggle) como 'maildir/skilling-j/sent/1.' (CMU)
        norm_paths = norm_paths.str.removeprefix("maildir/")

        segments = norm_paths.str.split("/", n=2)
        employees = segments.str[0]

        mask = employees.isin(target_set)
        if not mask.any():
            continue

        sub_employees = employees[mask].to_numpy()
        sub_folders = segments[mask].str[1].fillna("").to_numpy()
        sub_messages = chunk.loc[mask, "message"].to_numpy()

        parsed_rows: list[dict[str, object]] = []

        for emp, folder, msg_text in zip(sub_employees, sub_folders, sub_messages):
            # Solo necesitamos el bloque de encabezados previo a la primera línea en blanco
            header_block = msg_text.partition("\n\n")[0]
            headers = header_parser.parsestr(header_block, headersonly=True)

            timestamp_iso = _parse_email_date_utc(headers.get("Date"))
            if timestamp_iso is None:
                continue

            sender = _clean_header_value(headers.get("From"))
            recipient = _clean_header_value(headers.get("To"))
            subject = _clean_header_value(headers.get("Subject"))

            emp_match = email_match_map.get(emp, "")
            folder_lower = str(folder).lower()
            sender_lower = sender.lower()

            if "sent" in folder_lower or (emp_match and emp_match in sender_lower):
                direction = "sent"
            else:
                direction = "received"

            parsed_rows.append(
                {
                    "employee": emp,
                    "folder": folder,
                    "direction": direction,
                    "sender": sender,
                    "recipient": recipient,
                    "timestamp": timestamp_iso,
                    "subject": subject,
                }
            )

        if parsed_rows:
            pd.DataFrame(parsed_rows, columns=_METADATA_COLUMNS).to_csv(
                output_metadata_csv,
                mode="a",
                header=False,
                index=False,
                encoding="utf-8",
            )

    return output_metadata_csv


def compute_employee_response_lags(emp_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula la latencia de respuesta en horas dentro de hilos de correo de un empleado.

    Normaliza el asunto (``clean_subject``) removiendo prefijos ``re:``, ``fw:``, ``fwd:``
    repetidos, ordena por hilo y ``timestamp``, y mide el tiempo transcurrido únicamente
    cuando un correo ``"sent"`` sucede inmediatamente a un correo ``"received"`` del mismo
    hilo, acotando valores válidos al intervalo ``[0, 168]`` horas.

    Parameters
    ----------
    emp_df : pd.DataFrame
        DataFrame de correos de un empleado con al menos ``subject``, ``direction`` y ``timestamp``.

    Returns
    -------
    pd.DataFrame
        Copia ordenada por ``['clean_subject', 'timestamp']`` con las columnas adicionales
        ``clean_subject`` y ``response_lag_hours`` (``NaN`` cuando no aplica o excede 168h).
    """
    if emp_df.empty:
        out = emp_df.copy()
        out["clean_subject"] = pd.Series(dtype=str)
        out["response_lag_hours"] = pd.Series(dtype=float)
        return out

    work = emp_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["clean_subject"] = _normalize_subject(work["subject"])

    work = work.sort_values(["clean_subject", "timestamp"], kind="mergesort").reset_index(drop=True)

    grouped = work.groupby("clean_subject", sort=False)
    prev_direction = grouped["direction"].shift(1)
    prev_timestamp = grouped["timestamp"].shift(1)

    lag_hours = (work["timestamp"] - prev_timestamp).dt.total_seconds() / 3600.0

    valid_reply = (
        (work["clean_subject"] != "")
        & (work["direction"] == "sent")
        & (prev_direction == "received")
        & (lag_hours >= 0.0)
        & (lag_hours <= 168.0)
    )

    work["response_lag_hours"] = np.where(valid_reply, lag_hours, np.nan)
    return work


def build_enron_signals(
    raw_csv_path: str = "data/raw/enron_metadata.csv",
    freq: str = "6h",
    output_dir: str = "data/processed",
) -> pd.DataFrame:
    """Construye las señales temporales uniformes del corpus de Enron y exporta a Parquet.

    Acota las observaciones al período ``2000-01-01`` a ``2002-03-01`` y, para cada
    empleado con al menos 100 correos válidos, genera ``sent_count``, ``received_count``
    y las series de latencia de respuesta (``raw``, ``linear``, ``spline``) sobre la
    misma grilla equiespaciada.

    Parameters
    ----------
    raw_csv_path : str, default="data/raw/enron_metadata.csv"
        Ruta al CSV de metadatos generado por ``extract_enron_headers_streaming``.
    freq : str, default="6h"
        Paso de muestreo temporal uniforme (ej. ``"6h"`` -> ``fs = 4.0`` muestras/día).
    output_dir : str, default="data/processed"
        Directorio donde guardar ``enron_signals.parquet``.

    Returns
    -------
    pd.DataFrame
        DataFrame consolidado con señales y metadatos (``is_synthetic=False``).
    """
    if not os.path.exists(raw_csv_path):
        raise FileNotFoundError(f"No se encontró el archivo de metadatos: {raw_csv_path!r}")

    normalized_freq = _normalize_freq_str(freq)
    os.makedirs(output_dir, exist_ok=True)

    meta_df = pd.read_csv(raw_csv_path)
    meta_df["timestamp"] = pd.to_datetime(meta_df["timestamp"], utc=True, errors="coerce")
    meta_df = meta_df.dropna(subset=["employee", "direction", "timestamp"])

    start_bound = pd.Timestamp("2000-01-01 00:00:00", tz="UTC")
    end_bound = pd.Timestamp("2002-03-01 23:59:59", tz="UTC")
    meta_df = meta_df[
        (meta_df["timestamp"] >= start_bound) & (meta_df["timestamp"] <= end_bound)
    ].copy()

    # Elimina copias espejo idénticas entre subcarpetas (ej. all_documents vs sent/inbox)
    dedup_cols = [c for c in ("employee", "direction", "timestamp", "sender", "subject") if c in meta_df.columns]
    meta_df = meta_df.drop_duplicates(subset=dedup_cols).sort_values("timestamp").reset_index(drop=True)

    signal_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []

    for emp, emp_df in meta_df.groupby("employee", sort=True):
        if len(emp_df) < 100:
            continue

        profile = ENRON_PROFILES.get(
            str(emp),
            {"email_match": str(emp).split("-")[0], "group": "unknown", "exit_date": None},
        )
        group_label = str(profile["group"])
        exit_ts = pd.to_datetime(profile["exit_date"], utc=True) if profile["exit_date"] else pd.NaT

        emp_start = emp_df["timestamp"].min().floor(normalized_freq)
        emp_end = emp_df["timestamp"].max()

        sent_ts = emp_df.loc[emp_df["direction"] == "sent", "timestamp"]
        recv_ts = emp_df.loc[emp_df["direction"] == "received", "timestamp"]

        sent_counts_df = events_to_count_series(
            sent_ts,
            freq=normalized_freq,
            start_date=emp_start.isoformat(),
            end_date=emp_end.isoformat(),
        )
        recv_counts_df = events_to_count_series(
            recv_ts,
            freq=normalized_freq,
            start_date=emp_start.isoformat(),
            end_date=emp_end.isoformat(),
        )
        grid_index = sent_counts_df.index

        lag_df = compute_employee_response_lags(emp_df)
        lag_binned = (
            pd.Series(
                lag_df["response_lag_hours"].to_numpy(dtype=float),
                index=pd.DatetimeIndex(lag_df["timestamp"]),
            )
            .resample(normalized_freq, origin=emp_start)
            .median()
            .reindex(grid_index)
        )

        if lag_binned.notna().sum() >= 1:
            interp_df = interpolate_intermittent_series(lag_binned, clip_min=None)
            lag_raw = interp_df["raw"]
            lag_linear = interp_df["interp_linear"]
            lag_spline = interp_df["interp_spline"]
        else:
            nan_series = pd.Series(np.nan, index=grid_index, dtype=float)
            lag_raw = nan_series
            lag_linear = nan_series
            lag_spline = nan_series

        emp_signals = pd.DataFrame(
            {
                "employee": str(emp),
                "group": group_label,
                "exit_date": exit_ts,
                "is_synthetic": False,
                "sent_count": sent_counts_df["event_count"],
                "received_count": recv_counts_df["event_count"],
                "response_lag_raw": lag_raw,
                "response_lag_linear": lag_linear,
                "response_lag_spline": lag_spline,
            },
            index=grid_index,
        ).reset_index()

        emp_signals = emp_signals[_SIGNAL_COLUMNS]
        signal_frames.append(emp_signals)

        summary_rows.append(
            {
                "employee": str(emp),
                "group": group_label,
                "total_mails": len(emp_df),
                "sent": int(sent_counts_df["event_count"].sum()),
                "received": int(recv_counts_df["event_count"].sum()),
                "valid_lags": int(lag_df["response_lag_hours"].notna().sum()),
                "bins": len(grid_index),
            }
        )

    if not signal_frames:
        raise ValueError(
            "Ningún empleado superó el umbral mínimo de 100 correos válidos en 2000-01-01..2002-03-01."
        )

    signals_df = pd.concat(signal_frames, ignore_index=True)
    output_path = os.path.join(output_dir, "enron_signals.parquet")
    _save_parquet(signals_df, output_path)

    summary_table = pd.DataFrame(summary_rows)
    print("\n=== Resumen de Señales Reales Enron (Dataset A) ===")
    print(summary_table.to_string(index=False))
    print(f"Archivo exportado: {output_path} ({len(signals_df):,} filas)")

    return signals_df


def generate_synthetic_enron_fallback(
    freq: str = "6h",
    output_dir: str = "data/processed",
) -> pd.DataFrame:
    """Genera un dataset sintético realista de respaldo con la estructura exacta de Enron.

    Modela para cada perfil de ``ENRON_PROFILES``:
    - Ciclos circadianos (24 h) y semanales (7 días) en ``received_count`` y ``sent_count``,
      con acoplamiento causal entrada -> salida para análisis de correlación cruzada.
    - Para perfiles ``turnover`` durante los 60 días previos a ``exit_date``:
      ruptura progresiva de rutina (actividad nocturna y en fines de semana) y deterioro
      creciente en ``response_lag_hours``.
    - Para ``control_crisis``: incremento de volumen entrante/saliente durante el colapso
      corporativo de fines de 2001 manteniendo la estructura circadiana.

    Guarda el resultado en ``{output_dir}/enron_signals_synthetic.parquet`` sin sobrescribir
    nunca ``enron_signals.parquet``.

    Parameters
    ----------
    freq : str, default="6h"
        Paso de muestreo temporal uniforme (ej. ``"6h"`` -> ``fs = 4.0`` muestras/día).
    output_dir : str, default="data/processed"
        Directorio de salida donde escribir ``enron_signals_synthetic.parquet``.

    Returns
    -------
    pd.DataFrame
        DataFrame sintético consolidado con ``is_synthetic=True``.
    """
    print(
        "\n"
        "========================================================================\n"
        "[ADVERTENCIA] Usando datos SINTÉTICOS de respaldo (is_synthetic=True).\n"
        "No se está sobrescribiendo 'enron_signals.parquet'. El archivo se\n"
        f"guardará por separado en: {os.path.join(output_dir, 'enron_signals_synthetic.parquet')}\n"
        "========================================================================"
    )

    normalized_freq = _normalize_freq_str(freq)
    fs = freq_to_fs_per_day(normalized_freq)
    os.makedirs(output_dir, exist_ok=True)

    rng = np.random.default_rng(seed=2026)

    global_start = pd.Timestamp("2000-01-01 00:00:00", tz="UTC")
    global_end = pd.Timestamp("2002-03-01 18:00:00", tz="UTC")

    signal_frames: list[pd.DataFrame] = []

    for idx_emp, (emp, profile) in enumerate(ENRON_PROFILES.items()):
        group_label = str(profile["group"])
        exit_str = profile["exit_date"]
        exit_ts = pd.to_datetime(exit_str, utc=True) if exit_str else pd.NaT

        # Los perfiles con fecha de salida terminan su serie activa en exit_date
        emp_end = exit_ts if pd.notna(exit_ts) else global_end
        grid_index = pd.date_range(start=global_start, end=emp_end, freq=normalized_freq, tz="UTC")
        grid_index.name = "timestamp"
        n_bins = len(grid_index)

        t_days = (grid_index - global_start).total_seconds().to_numpy(dtype=float) / 86400.0
        hours_utc = grid_index.hour.to_numpy(dtype=float)
        day_of_week = grid_index.dayofweek.to_numpy(dtype=int)
        is_weekend = (day_of_week >= 5).astype(float)

        # Modulación circadiana (pico laboral en Houston ~16:00 UTC) y semanal (pico a mitad de semana)
        # Nota: 2000-01-01 fue sábado, por lo que desplazamos -4.5 días para centrar el máximo en miércoles
        circadian_wave = np.maximum(0.0, np.cos(2.0 * np.pi * (hours_utc - 16.0) / 24.0))
        weekly_wave = 0.55 + 0.45 * np.cos(2.0 * np.pi * ((t_days - 4.5) / 7.0))
        routine_envelope = (0.12 + 1.45 * circadian_wave) * (1.0 - 0.78 * is_weekend) * weekly_wave

        # Factor de estrés/burnout progresivo en los 60 días previos a exit_date para turnover
        burnout_ramp = np.zeros(n_bins, dtype=float)
        if group_label == "turnover" and pd.notna(exit_ts):
            days_to_exit = (exit_ts - grid_index).total_seconds().to_numpy(dtype=float) / 86400.0
            in_pre_exit = (days_to_exit >= 0.0) & (days_to_exit <= 60.0)
            burnout_ramp[in_pre_exit] = 1.0 - (days_to_exit[in_pre_exit] / 60.0)

        # Sobrecarga institucional en control_crisis (octubre 2001 - enero 2002)
        crisis_boost = np.ones(n_bins, dtype=float)
        if group_label == "control_crisis":
            crisis_start = pd.Timestamp("2001-10-15 00:00:00", tz="UTC")
            in_crisis = grid_index >= crisis_start
            crisis_boost[in_crisis] = 2.1

        base_scale = (4.2 + 0.6 * (idx_emp % 3)) * (4.0 / fs)

        # Ruptura de rutina en turnover: se atenúa el ciclo regular y emerge actividad nocturna/finde
        irregular_offhours = (is_weekend * 0.9 + (1.0 - circadian_wave) * 0.85) * burnout_ramp
        recv_rate = np.clip(
            base_scale * crisis_boost * ((1.0 - 0.45 * burnout_ramp) * routine_envelope + 0.85 * irregular_offhours),
            a_min=0.05,
            a_max=None,
        )
        received_count = rng.poisson(lam=recv_rate).astype(np.int64)

        # Señal enviada acoplada con retardo respecto a recibidos + ráfagas nocturnas de burnout
        lag_bins = max(1, int(round(fs * 0.25)))  # ~6h de retardo típico
        lagged_recv = np.roll(received_count, shift=lag_bins).astype(float)
        lagged_recv[:lag_bins] = received_count[:lag_bins]

        sent_rate = np.clip(
            0.52 * base_scale * ((1.0 - 0.55 * burnout_ramp) * routine_envelope + 1.15 * irregular_offhours)
            + 0.32 * (1.0 - 0.35 * burnout_ramp) * lagged_recv,
            a_min=0.02,
            a_max=None,
        )
        sent_count = rng.poisson(lam=sent_rate).astype(np.int64)

        # Latencia de respuesta: definida únicamente en bins donde sent_count > 0
        # Base ~3.5h en régimen estacionario; sube progresivamente hasta ~55-80h antes de renunciar
        mean_lag_hours = 3.5 + 52.0 * (burnout_ramp ** 1.4) + 2.5 * (crisis_boost - 1.0)
        gamma_shape = 2.5
        raw_lags = rng.gamma(shape=gamma_shape, scale=mean_lag_hours / gamma_shape, size=n_bins)
        raw_lags = np.clip(raw_lags, a_min=0.1, a_max=168.0)

        lag_series = pd.Series(
            np.where(sent_count > 0, raw_lags, np.nan),
            index=grid_index,
            dtype=float,
        )
        interp_df = interpolate_intermittent_series(lag_series, clip_min=None)

        emp_signals = pd.DataFrame(
            {
                "employee": emp,
                "group": group_label,
                "exit_date": exit_ts,
                "is_synthetic": True,
                "sent_count": sent_count,
                "received_count": received_count,
                "response_lag_raw": interp_df["raw"],
                "response_lag_linear": interp_df["interp_linear"],
                "response_lag_spline": interp_df["interp_spline"],
            },
            index=grid_index,
        ).reset_index()

        signal_frames.append(emp_signals[_SIGNAL_COLUMNS])

    synthetic_df = pd.concat(signal_frames, ignore_index=True)
    synthetic_path = os.path.join(output_dir, "enron_signals_synthetic.parquet")
    _save_parquet(synthetic_df, synthetic_path)

    return synthetic_df


if __name__ == "__main__":
    default_raw_kaggle = "data/raw/emails.csv"
    default_metadata_csv = "data/raw/enron_metadata.csv"

    if os.path.exists(default_metadata_csv):
        print(f"Procesando metadatos existentes desde {default_metadata_csv}...")
        build_enron_signals(raw_csv_path=default_metadata_csv, freq="6h", output_dir="data/processed")
    elif os.path.exists(default_raw_kaggle):
        print(f"Extrayendo encabezados en streaming desde {default_raw_kaggle}...")
        extract_enron_headers_streaming(
            raw_emails_csv=default_raw_kaggle,
            output_metadata_csv=default_metadata_csv,
        )
        build_enron_signals(raw_csv_path=default_metadata_csv, freq="6h", output_dir="data/processed")
    else:
        generate_synthetic_enron_fallback(freq="6h", output_dir="data/processed")
