"""Módulo de ingesta y construcción de señales de actividad técnica desde GitHub (Dataset B).

Extrae el historial de commits mediante un clon bare parcial sin blobs
(``--bare --filter=blob:none``) para evitar límites de tasa de la API REST,
selecciona cohortes de desarrolladores (*turnover* vs. *control*) y construye
series temporales equiespaciadas listas para análisis espectral y tiempo-frecuencia.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.resampling import (
        _normalize_freq_str,
        events_to_count_series,
        interpolate_intermittent_series,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.resampling import (
        _normalize_freq_str,
        events_to_count_series,
        interpolate_intermittent_series,
    )


_COMMIT_COLUMNS = [
    "sha",
    "email",
    "author_name",
    "timestamp",
    "lines_added",
    "lines_deleted",
    "files_changed",
]

_BOT_SUBSTRINGS = (
    "[bot]",
    "dependabot",
    "github-actions",
    "pre-commit-ci",
)


def _sanitize_repo_url(repo_url: str) -> str:
    """Extrae la URL limpia si accidentalmente viene formateada como enlace Markdown."""
    cleaned = repo_url.strip()
    md_match = re.match(r"^\[.*?\]\((https?://[^\s)]+)\)$", cleaned)
    if md_match:
        return md_match.group(1)
    return cleaned


def _save_parquet(df: pd.DataFrame, path: str) -> None:
    """Guarda un DataFrame en formato Parquet con un mensaje claro si falta pyarrow."""
    try:
        df.to_parquet(path, index=False)
    except ImportError as exc:
        raise ImportError(
            "No se encontró un motor Parquet ('pyarrow'). "
            "Instalalo ejecutando: pip install -r requirements.txt"
        ) from exc


def extract_git_commits(
    repo_url: str = "https://github.com/scikit-learn/scikit-learn.git",
    local_bare_dir: str = "data/raw/sklearn_bare.git",
    since: str = "2020-01-01",
) -> pd.DataFrame:
    """Clona ligeramente un repositorio Git (si no existe) y extrae su historial de commits.

    Utiliza ``git clone --bare --filter=blob:none`` para minimizar la descarga inicial y
    ``git log --no-merges --numstat`` para cuantificar volumen de cambios por commit.

    Parameters
    ----------
    repo_url : str, default="https://github.com/scikit-learn/scikit-learn.git"
        URL remota (o ruta local) del repositorio Git a analizar.
    local_bare_dir : str, default="data/raw/sklearn_bare.git"
        Directorio local donde alojar el clon bare parcial.
    since : str, default="2020-01-01"
        Fecha mínima (formato ISO ``YYYY-MM-DD``) pasada a ``--since``.

    Returns
    -------
    pd.DataFrame
        DataFrame ordenado cronológicamente con columnas:
        ``['sha', 'email', 'author_name', 'timestamp', 'lines_added', 'lines_deleted', 'files_changed']``,
        con ``email`` en minúsculas, ``timestamp`` en UTC y cuentas automatizadas/bots excluidas.
    """
    clean_url = _sanitize_repo_url(repo_url)

    if not os.path.exists(local_bare_dir):
        parent_dir = os.path.dirname(os.path.abspath(local_bare_dir))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--bare", "--filter=blob:none", clean_url, local_bare_dir],
            check=True,
        )

    log_cmd = [
        "git",
        f"--git-dir={local_bare_dir}",
        "log",
        "--no-merges",
        f"--since={since}",
        "--numstat",
        "--format=COMMIT|%H|%ae|%an|%aI",
    ]
    result = subprocess.run(
        log_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )

    records: list[dict[str, object]] = []
    current: dict[str, object] | None = None

    for raw_line in result.stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        if stripped.startswith("COMMIT|"):
            if current is not None:
                records.append(current)
            parts = stripped.split("|")
            if len(parts) < 5:
                current = None
                continue
            sha = parts[1].strip()
            email = parts[2].strip().lower()
            timestamp_str = parts[-1].strip()
            author_name = "|".join(parts[3:-1]).strip()
            current = {
                "sha": sha,
                "email": email,
                "author_name": author_name,
                "timestamp": timestamp_str,
                "lines_added": 0,
                "lines_deleted": 0,
                "files_changed": 0,
            }
        elif current is not None:
            stat_parts = raw_line.split("\t")
            if len(stat_parts) >= 3:
                added_str = stat_parts[0].strip()
                deleted_str = stat_parts[1].strip()
                added = int(added_str) if added_str.isdigit() else 0
                deleted = int(deleted_str) if deleted_str.isdigit() else 0
                current["lines_added"] = int(current["lines_added"]) + added
                current["lines_deleted"] = int(current["lines_deleted"]) + deleted
                current["files_changed"] = int(current["files_changed"]) + 1

    if current is not None:
        records.append(current)

    if not records:
        empty_df = pd.DataFrame(columns=_COMMIT_COLUMNS)
        empty_df["timestamp"] = pd.to_datetime(empty_df["timestamp"], utc=True)
        for int_col in ("lines_added", "lines_deleted", "files_changed"):
            empty_df[int_col] = empty_df[int_col].astype(np.int64)
        return empty_df

    df = pd.DataFrame(records, columns=_COMMIT_COLUMNS)
    df["email"] = df["email"].astype(str).str.strip().str.lower()
    df["author_name"] = df["author_name"].astype(str).str.strip()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["lines_added"] = df["lines_added"].astype(np.int64)
    df["lines_deleted"] = df["lines_deleted"].astype(np.int64)
    df["files_changed"] = df["files_changed"].astype(np.int64)

    # Filtrado de bots conocidos y cuentas automatizadas
    email_lower = df["email"]
    name_lower = df["author_name"].str.lower()

    is_bot = pd.Series(False, index=df.index)
    for pattern in _BOT_SUBSTRINGS:
        is_bot |= email_lower.str.contains(pattern, regex=False, na=False)
        is_bot |= name_lower.str.contains(pattern, regex=False, na=False)

    # noreply@github.com automatizado (sin excluir desarrolladores reales @users.noreply.github.com)
    is_automated_noreply = email_lower.str.contains(
        "noreply@github.com", regex=False, na=False
    ) & (~email_lower.str.contains("@users.noreply.github.com", regex=False, na=False))

    is_github_system_bot = name_lower.isin(["github", "github actions", "github-actions"]) & (
        email_lower.str.contains("noreply", regex=False, na=False)
    )
    is_bot |= is_automated_noreply | is_github_system_bot

    df = df.loc[~is_bot].dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def _most_frequent_name(names: pd.Series) -> str:
    """Devuelve el nombre de autor más frecuente en una serie."""
    clean = names.dropna().astype(str)
    if clean.empty:
        return ""
    return str(clean.value_counts().index[0])


def select_turnover_and_control_devs(
    commits_df: pd.DataFrame,
    min_commits: int = 80,
    min_active_days: int = 180,
    inactive_days_threshold: int = 180,
) -> dict[str, pd.DataFrame]:
    """Selecciona y clasifica contribuidores en grupos de *turnover* (baja/inactividad) y *control*.

    Parameters
    ----------
    commits_df : pd.DataFrame
        DataFrame de commits crudos producido por ``extract_git_commits``.
    min_commits : int, default=80
        Cantidad mínima de commits totales exigida para considerar a un autor.
    min_active_days : int, default=180
        Extensión mínima en días entre el primer y el último commit del autor.
    inactive_days_threshold : int, default=180
        Días mínimos sin actividad respecto al cierre del dataset para clasificar en ``turnover``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Diccionario con claves ``"turnover"`` y ``"control"``. Cada valor es un DataFrame
        ordenado por ``total_commits`` descendente con columnas:
        ``['email', 'author_name', 'total_commits', 'first_commit', 'last_commit',
        'active_span_days', 'days_since_last']``.
    """
    summary_cols = [
        "email",
        "author_name",
        "total_commits",
        "first_commit",
        "last_commit",
        "active_span_days",
        "days_since_last",
    ]
    if commits_df.empty:
        empty = pd.DataFrame(columns=summary_cols)
        return {"turnover": empty.copy(), "control": empty.copy()}

    work = commits_df.copy()
    work["email"] = work["email"].astype(str).str.strip().str.lower()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)

    dataset_end = work["timestamp"].max()

    grouped = (
        work.groupby("email", as_index=False)
        .agg(
            author_name=("author_name", _most_frequent_name),
            total_commits=("sha", "count"),
            first_commit=("timestamp", "min"),
            last_commit=("timestamp", "max"),
        )
    )

    grouped["active_span_days"] = (
        grouped["last_commit"] - grouped["first_commit"]
    ).dt.total_seconds() / 86400.0
    grouped["days_since_last"] = (
        dataset_end - grouped["last_commit"]
    ).dt.total_seconds() / 86400.0

    eligible = grouped[
        (grouped["total_commits"] >= min_commits)
        & (grouped["active_span_days"] >= min_active_days)
    ].copy()

    turnover_df = (
        eligible[eligible["days_since_last"] >= inactive_days_threshold]
        .sort_values("total_commits", ascending=False)
        .reset_index(drop=True)[summary_cols]
    )
    control_df = (
        eligible[eligible["days_since_last"] <= 21.0]
        .sort_values("total_commits", ascending=False)
        .reset_index(drop=True)[summary_cols]
    )

    return {"turnover": turnover_df, "control": control_df}


def build_github_signals(
    repo_url: str = "https://github.com/scikit-learn/scikit-learn.git",
    repo_tag: str = "scikit_learn",
    freq: str = "6h",
    top_n: int = 3,
    output_dir: str = "data/processed",
) -> pd.DataFrame:
    """Ejecuta el pipeline completo de señales técnicas de GitHub y exporta Parquet.

    Extrae y persiste los commits crudos en ``data/raw/{repo_tag}_commits.parquet``,
    selecciona los ``top_n`` desarrolladores de *turnover* y ``top_n`` de *control*,
    construye las series remuestreadas e interpoladas y exporta el conjunto consolidado
    a ``{output_dir}/github_signals.parquet``.

    Parameters
    ----------
    repo_url : str, default="https://github.com/scikit-learn/scikit-learn.git"
        URL del repositorio Git remoto (o local).
    repo_tag : str, default="scikit_learn"
        Identificador corto usado para nombrar el archivo de commits crudos.
    freq : str, default="6h"
        Paso temporal de muestreo uniforme (ej. ``"6h"`` -> ``fs = 4.0`` muestras/día).
    top_n : int, default=3
        Cantidad de desarrolladores principales a seleccionar por grupo.
    output_dir : str, default="data/processed"
        Directorio de salida para ``github_signals.parquet``.

    Returns
    -------
    pd.DataFrame
        DataFrame consolidado con las señales temporales y metadatos de todos los
        desarrolladores seleccionados.
    """
    normalized_freq = _normalize_freq_str(freq)

    raw_dir = "data/raw"
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    local_bare_dir = (
        os.path.join(raw_dir, "sklearn_bare.git")
        if repo_tag == "scikit_learn"
        else os.path.join(raw_dir, f"{repo_tag}_bare.git")
    )

    commits_df = extract_git_commits(repo_url=repo_url, local_bare_dir=local_bare_dir)
    raw_commits_path = os.path.join(raw_dir, f"{repo_tag}_commits.parquet")
    _save_parquet(commits_df, raw_commits_path)

    cohorts = select_turnover_and_control_devs(commits_df)
    turnover_sel = cohorts["turnover"].head(top_n).assign(group="turnover")
    control_sel = cohorts["control"].head(top_n).assign(group="control")
    selected_devs = pd.concat([turnover_sel, control_sel], ignore_index=True)

    if selected_devs.empty:
        raise ValueError(
            "Ningún desarrollador cumplió los umbrales de selección para turnover o control."
        )

    # Si dos emails seleccionados comparten exactamente el mismo author_name, desambiguamos
    duplicated_names = set(
        selected_devs["author_name"][selected_devs["author_name"].duplicated(keep=False)]
    )

    signal_frames: list[pd.DataFrame] = []

    for row in selected_devs.itertuples(index=False):
        dev_commits = (
            commits_df[commits_df["email"] == row.email]
            .sort_values("timestamp")
            .copy()
        )

        # 1. Serie de conteo de commits (preserva ceros reales)
        counts_df = events_to_count_series(dev_commits["timestamp"], freq=normalized_freq)
        grid_index = counts_df.index

        # 2. Volumen de código modificado (lines_added + lines_deleted) por bin
        commit_lines = (dev_commits["lines_added"] + dev_commits["lines_deleted"]).to_numpy()
        lines_changed = (
            pd.Series(commit_lines, index=pd.DatetimeIndex(dev_commits["timestamp"]))
            .resample(normalized_freq, origin="start_day")
            .sum()
            .reindex(grid_index, fill_value=0)
            .astype(np.int64)
        )

        # 3. Tiempo entre commits sucesivos del autor (mediana por bin, topeada en 336h)
        delta_hours = (
            dev_commits["timestamp"].diff().dt.total_seconds() / 3600.0
        ).clip(lower=0.0, upper=336.0)

        inter_commit_binned = (
            pd.Series(delta_hours.to_numpy(), index=pd.DatetimeIndex(dev_commits["timestamp"]))
            .resample(normalized_freq, origin="start_day")
            .median()
            .reindex(grid_index)
        )

        interp_df = interpolate_intermittent_series(inter_commit_binned, clip_min=None)

        author_label = (
            f"{row.author_name} <{row.email}>"
            if row.author_name in duplicated_names
            else str(row.author_name)
        )

        dev_signals = pd.DataFrame(
            {
                "commit_count": counts_df["event_count"],
                "lines_changed": lines_changed,
                "inter_commit_raw": interp_df["raw"],
                "inter_commit_linear": interp_df["interp_linear"],
                "inter_commit_spline": interp_df["interp_spline"],
                "author": author_label,
                "email": str(row.email),
                "group": str(row.group),
                "last_commit_date": row.last_commit,
            },
            index=grid_index,
        ).reset_index()

        signal_frames.append(dev_signals)

    signals_df = pd.concat(signal_frames, ignore_index=True)

    signals_output_path = os.path.join(output_dir, "github_signals.parquet")
    _save_parquet(signals_df, signals_output_path)

    return signals_df


if __name__ == "__main__":
    repo_tag_default = "scikit_learn"
    top_n_default = 3

    print("Ejecutando pipeline de señales de GitHub (Dataset B)...")
    signals = build_github_signals(
        repo_url="https://github.com/scikit-learn/scikit-learn.git",
        repo_tag=repo_tag_default,
        freq="6h",
        top_n=top_n_default,
        output_dir="data/processed",
    )

    raw_parquet = os.path.join("data/raw", f"{repo_tag_default}_commits.parquet")
    commits = pd.read_parquet(raw_parquet)
    cohorts_res = select_turnover_and_control_devs(commits)

    summary_df = pd.concat(
        [
            cohorts_res["turnover"].head(top_n_default).assign(group="turnover"),
            cohorts_res["control"].head(top_n_default).assign(group="control"),
        ],
        ignore_index=True,
    )

    display_table = pd.DataFrame(
        {
            "autor": summary_df["author_name"],
            "grupo": summary_df["group"],
            "total_commits": summary_df["total_commits"],
            "primera_fecha": summary_df["first_commit"].dt.strftime("%Y-%m-%d %H:%M UTC"),
            "ultima_fecha": summary_df["last_commit"].dt.strftime("%Y-%m-%d %H:%M UTC"),
        }
    )

    print("\n=== Resumen de Desarrolladores Seleccionados ===")
    print(display_table.to_string(index=False))
    print(f"\nTotal de filas generadas en github_signals.parquet: {len(signals):,}")
