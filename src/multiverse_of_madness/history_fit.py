"""Fit historical task cycle-time logs to ``TaskSpec`` parameters.

Parses a generic CSV of durations or a Jira issue export (comma or
semicolon delimited, explicit duration columns or Created/Resolved
dates) and estimates, using only the standard library, the
``(base_duration, cv, distribution)`` triple that ``engine.TaskSpec``
samples from:

- normal:     ``mean = base``, ``sd = base * cv``
- lognormal:  ``mean = base``, ``sd = base * cv`` (engine derives
  ``sigma^2 = log(1 + cv^2)`` and ``mu = log(base) - sigma^2 / 2``)
- uniform:    symmetric about ``base`` with ``sd = base * cv``
- triangular: ``low = base * (1 - 1.5*cv)``, ``mode = base``,
  ``high = base * (1 + 2*cv)``

Normal and lognormal use maximum likelihood (population variance,
divisor ``n``). Uniform uses the MLE ``(min, max)``. Triangular uses
method of moments on the mean and variance, inverted through the
engine triangular family above. With ``distribution="auto"`` the fit
with the highest log-likelihood wins (every family has two free
parameters, so raw log-likelihood and AIC rank them identically).
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from .engine import TaskSpec, WorldState

SUPPORTED_DISTRIBUTIONS: tuple[str, ...] = ("lognormal", "normal", "triangular", "uniform")

# Preference order used only to break exact likelihood ties.
_AUTO_ORDER: tuple[str, ...] = ("lognormal", "normal", "triangular", "uniform")

# Triangular engine family: sd = base * cv * _TRI_K.
_TRI_K = math.sqrt(37.0 / 72.0)
_TRI_MAX_CV = 0.66

_EXPLICIT_TASK_COLS = ("task_id", "taskid", "task")
_ISSUE_KEY_COLS = ("issue_key", "issuekey", "key", "issue_id", "ticket_id", "ticket", "id")
_TYPE_COLS = ("issue_type", "type", "task_type", "category")

_DURATION_PRIORITY = (
    "cycle_time_hours",
    "duration_hours",
    "cycle_time_hrs",
    "duration_hrs",
    "elapsed_hours",
    "effort_hours",
    "time_spent_hours",
    "cycle_time",
    "duration",
    "elapsed",
    "effort",
    "time_spent",
    "actual_duration",
    "hours",
    "hrs",
    "cycle_time_days",
    "duration_days",
    "days",
    "cycle_time_minutes",
    "duration_minutes",
    "minutes",
)

_DATE_PAIRS = (
    ("resolved", "created"),
    ("resolution_date", "created"),
    ("resolutiondate", "created"),
    ("resolved_date", "created"),
    ("closed", "opened"),
    ("close_date", "open_date"),
    ("end_date", "start_date"),
    ("finish_date", "start_date"),
    ("finish", "start"),
    ("end", "start"),
    ("completed", "started"),
    ("completion_date", "start_date"),
)

_DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%d/%b/%Y %H:%M:%S",
    "%d/%b/%Y %I:%M %p",
    "%d/%b/%Y %H:%M",
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%Y-%m-%d",
    "%d/%b/%Y",
    "%m/%d/%Y",
    "%d/%m/%Y",
)

_DURATION_PART_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(days?|d|hours?|hrs?|h|minutes?|mins?)\b", re.IGNORECASE
)


def _mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs)


def _pvar(xs: list[float], mean: float) -> float:
    """Population variance (MLE divisor n)."""
    return math.fsum((x - mean) ** 2 for x in xs) / len(xs)


def _validate_samples(samples: Any, distribution: str) -> list[float]:
    try:
        xs = [float(x) for x in samples]
    except (TypeError, ValueError) as exc:
        raise ValueError("samples must be numeric durations") from exc
    if not xs:
        raise ValueError("at least one duration sample is required")
    for x in xs:
        if not math.isfinite(x) or x <= 0:
            raise ValueError(
                f"duration samples for {distribution} fits must be positive and finite, got {x!r}"
            )
    return xs


@dataclass(frozen=True)
class DistributionFit:
    """One fitted distribution mapped to TaskSpec (base_duration, cv) terms."""

    distribution: str
    base_duration: float
    cv: float
    n: int
    mean: float
    std: float
    log_likelihood: float
    method: str
    parameters: dict[str, float] = field(default_factory=dict)

    @property
    def aic(self) -> float:
        if math.isinf(self.log_likelihood):
            return float("-inf") if self.log_likelihood > 0 else float("inf")
        return 2.0 * 2 - 2.0 * self.log_likelihood

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution,
            "base_duration": round(self.base_duration, 6),
            "cv": round(self.cv, 6),
            "n": self.n,
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "log_likelihood": self.log_likelihood,
            "aic": self.aic,
            "method": self.method,
            "parameters": {k: round(v, 6) for k, v in self.parameters.items()},
        }

    def to_task_spec(
        self,
        task_id: str,
        *,
        name: str | None = None,
        resource_pool: str = "default",
        dependencies: tuple[str, ...] = (),
        priority: int = 1,
        tags: tuple[str, ...] = (),
    ) -> TaskSpec:
        return TaskSpec(
            task_id=str(task_id),
            name=name if name is not None else str(task_id),
            resource_pool=resource_pool,
            base_duration=round(float(self.base_duration), 6),
            distribution=self.distribution,
            cv=round(float(self.cv), 6),
            dependencies=tuple(dependencies),
            priority=int(priority),
            tags=tuple(tags),
        )


def _fit_normal(xs: list[float]) -> DistributionFit:
    mean = _mean(xs)
    sigma = math.sqrt(_pvar(xs, mean))
    if sigma <= 0:
        return DistributionFit(
            "normal", mean, 0.0, len(xs), mean, 0.0, float("inf"), "mle",
            {"mean": mean, "sigma": 0.0},
        )
    ll = math.fsum(
        -0.5 * math.log(2.0 * math.pi * sigma * sigma) - ((x - mean) ** 2) / (2.0 * sigma * sigma)
        for x in xs
    )
    return DistributionFit(
        "normal", mean, sigma / mean, len(xs), mean, sigma, ll, "mle",
        {"mean": mean, "sigma": sigma},
    )


def _fit_lognormal(xs: list[float]) -> DistributionFit:
    logs = [math.log(x) for x in xs]
    mu = _mean(logs)
    sigma2 = _pvar(logs, mu)
    sigma = math.sqrt(sigma2)
    mean = _mean(xs)
    std = math.sqrt(_pvar(xs, mean))
    if sigma <= 0:
        base = math.exp(mu)
        return DistributionFit(
            "lognormal", base, 0.0, len(xs), mean, std, float("inf"), "mle",
            {"mu": mu, "sigma": 0.0},
        )
    base = math.exp(mu + 0.5 * sigma2)
    cv = math.sqrt(math.exp(sigma2) - 1.0)
    ll = math.fsum(
        -math.log(x) - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)
        - ((math.log(x) - mu) ** 2) / (2.0 * sigma2)
        for x in xs
    )
    return DistributionFit(
        "lognormal", base, cv, len(xs), mean, std, ll, "mle",
        {"mu": mu, "sigma": sigma},
    )


def _fit_uniform(xs: list[float]) -> DistributionFit:
    mean = _mean(xs)
    std = math.sqrt(_pvar(xs, mean))
    lo = min(xs)
    hi = max(xs)
    if hi <= lo:
        return DistributionFit(
            "uniform", lo, 0.0, len(xs), mean, std, float("inf"), "mle",
            {"low": lo, "high": hi},
        )
    base = 0.5 * (lo + hi)
    cv = (hi - lo) / (2.0 * base * math.sqrt(3.0)) if base > 0 else 0.0
    ll = -len(xs) * math.log(hi - lo)
    return DistributionFit(
        "uniform", base, cv, len(xs), mean, std, ll, "mle",
        {"low": lo, "high": hi},
    )


def _triangular_loglik(xs: list[float], low: float, mode: float, high: float) -> float:
    if high <= low:
        return float("inf") if all(x == low for x in xs) else float("-inf")
    total = 0.0
    width = high - low
    for x in xs:
        if x < low or x > high:
            return float("-inf")
        if x <= mode:
            if mode <= low:
                pdf = 2.0 * (high - x) / (width * width)
            else:
                pdf = 2.0 * (x - low) / (width * (mode - low))
        else:
            if high <= mode:
                pdf = 2.0 * (x - low) / (width * width)
            else:
                pdf = 2.0 * (high - x) / (width * (high - mode))
        if pdf <= 0:
            return float("-inf")
        total += math.log(pdf)
    return total


def _fit_triangular(xs: list[float]) -> DistributionFit:
    mean = _mean(xs)
    std = math.sqrt(_pvar(xs, mean))
    if std <= 0:
        return DistributionFit(
            "triangular", mean, 0.0, len(xs), mean, std, float("inf"),
            "method_of_moments", {"low": mean, "mode": mean, "high": mean},
        )
    # Mean/variance of the engine triangular family:
    #   mean = base * (1 + cv/6),  sd = base * cv * sqrt(37/72)
    # so cv = ratio / (K - ratio/6) with ratio = sd / mean.
    ratio = std / mean
    denom = _TRI_K - ratio / 6.0
    cv = ratio / denom if denom > 1e-12 else _TRI_MAX_CV
    cv = min(max(cv, 0.0), _TRI_MAX_CV)
    base = mean / (1.0 + cv / 6.0)
    low = base * (1.0 - 1.5 * cv)
    high = base * (1.0 + 2.0 * cv)
    ll = _triangular_loglik(xs, low, base, high)
    return DistributionFit(
        "triangular", base, cv, len(xs), mean, std, ll, "method_of_moments",
        {"low": low, "mode": base, "high": high},
    )


_FITTERS = {
    "normal": _fit_normal,
    "lognormal": _fit_lognormal,
    "uniform": _fit_uniform,
    "triangular": _fit_triangular,
}


def _normalize_distribution(distribution: str) -> str:
    dist = str(distribution).strip().lower()
    if dist in ("", "auto"):
        return "auto"
    if dist not in SUPPORTED_DISTRIBUTIONS:
        raise ValueError(
            f"Unsupported distribution {distribution!r}; "
            f"choose one of {', '.join(SUPPORTED_DISTRIBUTIONS)} or 'auto'"
        )
    return dist


def fit_distribution(samples: Any, distribution: str = "auto") -> DistributionFit:
    """Fit one distribution (or pick the best by likelihood) to duration samples.

    Samples must be positive finite numbers (hours, matching TaskSpec units).
    """
    dist = _normalize_distribution(distribution)
    xs = _validate_samples(samples, dist)
    if dist != "auto":
        return _FITTERS[dist](xs)
    best: DistributionFit | None = None
    for name in _AUTO_ORDER:
        candidate = _FITTERS[name](xs)
        if best is None or candidate.log_likelihood > best.log_likelihood:
            best = candidate
    assert best is not None
    return best


def fit_task_spec(
    samples: Any,
    task_id: str,
    *,
    name: str | None = None,
    resource_pool: str = "default",
    distribution: str = "auto",
    dependencies: tuple[str, ...] = (),
    priority: int = 1,
    tags: tuple[str, ...] = (),
) -> TaskSpec:
    """Fit samples and return a TaskSpec carrying (base_duration, cv, distribution)."""
    fit = fit_distribution(samples, distribution)
    return fit.to_task_spec(
        task_id,
        name=name,
        resource_pool=resource_pool,
        dependencies=dependencies,
        priority=priority,
        tags=tags,
    )


def fit_history(
    samples_by_group: Mapping[str, Any],
    distribution: str = "auto",
) -> dict[str, DistributionFit]:
    """Fit every group in a ``group -> durations`` mapping."""
    dist = _normalize_distribution(distribution)
    if not samples_by_group:
        raise ValueError("at least one history group is required")
    return {str(group): fit_distribution(samples, dist) for group, samples in samples_by_group.items()}


fit_cycle_times = fit_history


def _norm_header(header: Any) -> str:
    text = str(header or "").strip().lstrip("\ufeff")
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_duration_value(value: Any, column_name: str = "") -> float | None:
    """Parse one duration cell to hours. Returns None when unparseable/empty.

    Accepts plain numbers (honouring a ``days``/``minutes`` column suffix),
    decimal commas, thousands separators, and component strings such as
    ``"2d 3h"`` or ``"1.5 days"``. Plain numbers are assumed to be hours.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    text = str(value).strip()
    if not text:
        return None

    parts = _DURATION_PART_RE.findall(text)
    remainder = _DURATION_PART_RE.sub("", text)
    if parts and not re.fullmatch(r"[\s,;]*", remainder):
        parts = []
    if parts:
        total = 0.0
        for amount, unit in parts:
            amount_f = float(amount.replace(",", "."))
            unit_l = unit.lower()
            if unit_l.startswith("d"):
                total += amount_f * 24.0
            elif unit_l.startswith("min"):
                total += amount_f / 60.0
            else:  # hours / hrs / h
                total += amount_f
        return total

    cleaned = text.replace("\u00a0", "").strip()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", cleaned):
        cleaned = cleaned.replace(",", "")
    elif re.fullmatch(r"-?\d+,\d+", cleaned):
        cleaned = cleaned.replace(",", ".")
    cleaned = cleaned.replace(",", "") if "," in cleaned and "." in cleaned else cleaned
    try:
        number = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None

    col = _norm_header(column_name)
    if col.endswith(("days", "day")) or col == "days":
        return number * 24.0
    if col.endswith(("minutes", "minute", "mins", "min")):
        return number / 60.0
    return number


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text:
        return None
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        return datetime.fromisoformat(candidate)
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _read_text(source: Any) -> str:
    if isinstance(source, str) and "\n" not in source and not Path(source).exists():
        # A bare string is treated as a path, matching CLI usage.
        raise FileNotFoundError(source)
    if isinstance(source, (str, Path)):
        return Path(source).read_text(encoding="utf-8-sig")
    if isinstance(source, bytes):
        return source.decode("utf-8-sig")
    read = getattr(source, "read", None)
    if callable(read):
        data = read()
        if isinstance(data, bytes):
            return data.decode("utf-8-sig")
        return str(data)
    raise TypeError("source must be a path, bytes, or a readable text stream")


def _detect_delimiter(text: str) -> str:
    first_line = text.splitlines()[0] if text.splitlines() else ""
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ";" if first_line.count(";") > first_line.count(",") else ","


def parse_cycle_times_csv(
    source: Any,
    *,
    group_by: str | None = None,
    default_group: str = "default",
) -> dict[str, list[float]]:
    """Parse a generic cycle-time CSV or a Jira issue export.

    Duration source per row, in order: an explicit duration/cycle-time
    column, else an end/start date pair (``Resolved``-``Created`` etc.)
    converted to hours. Rows with empty, non-positive, or unparseable
    durations (including unresolved Jira issues) are skipped.

    Grouping: ``group_by`` names a column explicitly. Otherwise a
    ``task_id``-style column wins; for Jira exports the unique
    ``Issue key`` column falls back to ``Issue Type`` when present so
    repeated issue types pool into one fitted distribution. With no
    grouping column every row lands in ``default_group``.
    """
    text = _read_text(source)
    if not text.strip():
        raise ValueError("history CSV is empty")
    delimiter = _detect_delimiter(text)
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("history CSV has no header row")

    norm_to_raw: dict[str, str] = {}
    for raw_name in reader.fieldnames:
        norm = _norm_header(raw_name)
        if norm and norm not in norm_to_raw:
            norm_to_raw[norm] = raw_name
    headers = list(norm_to_raw)
    if not headers:
        raise ValueError("history CSV has no usable header row")

    duration_col: str | None = next((c for c in _DURATION_PRIORITY if c in norm_to_raw), None)
    if duration_col is None:
        duration_col = next(
            (c for c in headers if "duration" in c or ("cycle" in c and "time" in c)),
            None,
        )

    date_pair: tuple[str, str] | None = next(
        ((end, start) for end, start in _DATE_PAIRS if end in norm_to_raw and start in norm_to_raw),
        None,
    )
    if duration_col is None and date_pair is None:
        raise ValueError(
            "No duration/cycle-time column or start/end date pair found in "
            f"history CSV headers: {sorted(norm_to_raw)}"
        )

    rows: list[dict[str, Any]] = []
    for raw_row in reader:
        if raw_row is None:
            continue
        norm_row = {
            norm: raw_row.get(raw_name)
            for norm, raw_name in norm_to_raw.items()
        }
        if all(v is None or str(v).strip() == "" for v in norm_row.values()):
            continue
        rows.append(norm_row)
    if not rows:
        raise ValueError("history CSV has no data rows")

    group_col: str | None
    if group_by is not None:
        group_col = _norm_header(group_by)
        if group_col not in norm_to_raw:
            raise ValueError(
                f"group-by column {group_by!r} not found in history CSV headers: {sorted(norm_to_raw)}"
            )
    else:
        explicit = next((c for c in _EXPLICIT_TASK_COLS if c in norm_to_raw), None)
        issue_key = next((c for c in _ISSUE_KEY_COLS if c in norm_to_raw), None)
        type_col = next((c for c in _TYPE_COLS if c in norm_to_raw), None)
        if explicit is not None:
            group_col = explicit
        elif issue_key is not None and type_col is not None:
            values = [str(r.get(issue_key) or "").strip() for r in rows]
            values = [v for v in values if v]
            unique_ratio = (len(set(values)) / len(values)) if values else 0.0
            group_col = type_col if unique_ratio > 0.9 else issue_key
        elif issue_key is not None:
            group_col = issue_key
        else:
            group_col = type_col

    groups: dict[str, list[float]] = {}
    for row in rows:
        hours: float | None = None
        if duration_col is not None:
            hours = parse_duration_value(row.get(duration_col), duration_col)
        if (hours is None or hours <= 0 or not math.isfinite(hours)) and date_pair is not None:
            end_raw, start_raw = date_pair
            end_dt = _parse_datetime(row.get(end_raw))
            start_dt = _parse_datetime(row.get(start_raw))
            if end_dt is not None and start_dt is not None:
                if (end_dt.tzinfo is None) != (start_dt.tzinfo is None):
                    end_dt = end_dt.replace(tzinfo=None)
                    start_dt = start_dt.replace(tzinfo=None)
                hours = (end_dt - start_dt).total_seconds() / 3600.0
            else:
                hours = None
        if hours is None or hours <= 0 or not math.isfinite(hours):
            continue
        group = str(row.get(group_col) or "").strip() if group_col else ""
        if not group:
            group = default_group
        groups.setdefault(group, []).append(float(hours))

    if not groups:
        raise ValueError("history CSV contains no usable cycle-time rows")
    return groups


parse_history_csv = parse_cycle_times_csv


def fit_history_csv(
    source: Any,
    *,
    distribution: str = "auto",
    group_by: str | None = None,
) -> dict[str, DistributionFit]:
    """Parse a CSV/Jira export and fit a distribution per group."""
    return fit_history(parse_cycle_times_csv(source, group_by=group_by), distribution)


def task_specs_from_fits(
    fits: Mapping[str, DistributionFit],
    baseline: WorldState | None = None,
    *,
    resource_pool: str = "default",
) -> tuple[TaskSpec, ...]:
    """Turn fits into TaskSpecs, patching matching baseline tasks in place.

    Groups with no matching baseline task become new tasks (no
    dependencies, ``resource_pool`` pool); baseline tasks without a
    history group keep their original parameters.
    """
    if baseline is None:
        return tuple(fit.to_task_spec(group, resource_pool=resource_pool) for group, fit in fits.items())
    specs: list[TaskSpec] = []
    for task in baseline.tasks:
        fit = fits.get(task.task_id)
        if fit is None:
            specs.append(task)
        else:
            specs.append(
                replace(
                    task,
                    base_duration=round(fit.base_duration, 6),
                    cv=round(fit.cv, 6),
                    distribution=fit.distribution,
                )
            )
    known = {task.task_id for task in baseline.tasks}
    for group, fit in fits.items():
        if group not in known:
            specs.append(fit.to_task_spec(group, resource_pool=resource_pool))
    return tuple(specs)


def build_task_specs_from_history(
    source: Any,
    *,
    baseline: WorldState | None = None,
    distribution: str = "auto",
    group_by: str | None = None,
    resource_pool: str = "default",
) -> tuple[TaskSpec, ...]:
    """Parse + fit a history CSV and return TaskSpecs (see task_specs_from_fits)."""
    fits = fit_history_csv(source, distribution=distribution, group_by=group_by)
    return task_specs_from_fits(fits, baseline, resource_pool=resource_pool)


__all__ = [
    "SUPPORTED_DISTRIBUTIONS",
    "DistributionFit",
    "build_task_specs_from_history",
    "fit_cycle_times",
    "fit_distribution",
    "fit_history",
    "fit_history_csv",
    "fit_task_spec",
    "parse_cycle_times_csv",
    "parse_duration_value",
    "parse_history_csv",
    "task_specs_from_fits",
]
