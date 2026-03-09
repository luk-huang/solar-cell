import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import analyze


PAIR_RE = re.compile(r"(?i)^(.*?)[\s_-]?(dark|light)_JV\.csv$")
DEFAULT_N_IDEALITY = getattr(analyze, "DEFAULT_N_IDEALITY", 1.85)
N_IDEALITY_OVERRIDES = {}

def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    stem = stem.strip("_")
    return stem or "device"


def _parse_dark_light(path: Path):
    match = PAIR_RE.match(path.name)
    if not match:
        return None, None
    base = re.sub(r"[\s_-]+$", "", match.group(1))
    kind = match.group(2).lower()
    return base, kind


def _jsonable(value):
    try:
        import numpy as np

        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:
        pass

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _collect_devices(folder: Path):
    devices = {}
    skipped = []
    for csv_path in sorted(folder.glob("*_JV.csv")):
        base, kind = _parse_dark_light(csv_path)
        if base is None:
            skipped.append(csv_path.name)
            continue
        if base not in devices:
            devices[base] = {"dark": None, "light": None}
        devices[base][kind] = csv_path
    return devices, skipped


def _load_n_ideality_overrides(root: Path, overrides_json_path: str | None):
    merged = dict(N_IDEALITY_OVERRIDES)
    if overrides_json_path is not None:
        path = Path(overrides_json_path)
        if not path.is_absolute():
            path = (root / path).resolve()
        with path.open("r", encoding="utf-8") as f:
            from_file = json.load(f)
        if not isinstance(from_file, dict):
            raise ValueError("n_ideality_overrides config must be a JSON object.")
        merged.update(from_file)

    normalized = {}
    for key, value in merged.items():
        key_path = Path(key)
        if not key_path.is_absolute():
            key_path = (root / key_path).resolve()
        normalized[str(key_path)] = float(value)
    return normalized


def _resolve_n_ideality(
    folder: Path,
    dark_csv: Path | None,
    light_csv: Path | None,
    overrides: dict[str, float],
    default_n_ideality: float,
):
    candidates = []
    if dark_csv is not None:
        candidates.append(dark_csv.resolve())
    if light_csv is not None:
        candidates.append(light_csv.resolve())
    candidates.append(folder.resolve())
    for candidate in candidates:
        key = str(candidate)
        if key in overrides:
            return overrides[key]
    return float(default_n_ideality)


def _extract_dark_metrics(dark_iv, series_mode: str, n_ideality: float):
    series_fit = analyze._extract_series(dark_iv, mode=series_mode, n_ideality=n_ideality)
    shunt_fit = analyze._extract_shunt(dark_iv)
    saturation_fit = analyze._extract_saturation(
        dark_iv,
        series_fit["R_series_ohm"],
        shunt_fit["R_shunt_ohm"],
        n_ideality=n_ideality,
    )
    metrics = {
        "n_ideality": float(n_ideality),
        "R_series_ohm": series_fit["R_series_ohm"],
        "R_shunt_ohm": shunt_fit["R_shunt_ohm"],
        "I_s_A": saturation_fit["I_s_A"],
        "saturation_slope_V": saturation_fit["slope_V"],
        "saturation_slope_over_VT": saturation_fit["slope_V"] / analyze.V_T,
        "series_points_used": series_fit["points_used"],
        "shunt_points_used": shunt_fit["points_used"],
        "saturation_points_used": saturation_fit["points_used"],
        "series_intercept_v": series_fit["intercept_v"],
        "shunt_intercept_v": shunt_fit["intercept_v"],
        "saturation_intercept_lnA": saturation_fit["intercept_lnA"],
    }
    return metrics, shunt_fit, series_fit, saturation_fit


def _fit_dark_with_self_consistent_n(
    dark_iv,
    series_mode: str,
    initial_n_ideality: float,
    max_iters: int = 6,
    tol: float = 1e-4,
):
    """
    Update n_ideality per file using saturation_slope_over_VT until stable.
    """
    n_curr = float(initial_n_ideality)
    metrics = None
    shunt_fit = None
    series_fit = None
    saturation_fit = None

    for _ in range(max_iters):
        metrics, shunt_fit, series_fit, saturation_fit = _extract_dark_metrics(
            dark_iv,
            series_mode,
            n_curr,
        )
        n_next = float(metrics["saturation_slope_over_VT"])
        if not (math.isfinite(n_next) and n_next > 0):
            break
        if abs(n_next - n_curr) < tol:
            n_curr = n_next
            break
        n_curr = n_next

    # Ensure returned metrics correspond to returned n_curr.
    metrics, shunt_fit, series_fit, saturation_fit = _extract_dark_metrics(
        dark_iv,
        series_mode,
        n_curr,
    )
    return n_curr, metrics, shunt_fit, series_fit, saturation_fit


def _extract_light_metrics(light_iv):
    power_fit = analyze._extract_power(light_iv)
    # Power curve array is useful for plotting but too large for JSON.
    metrics = {k: v for k, v in power_fit.items() if k != "power_curve_W"}
    return metrics, power_fit


def process_folder(
    folder: Path,
    series_mode: str,
    n_ideality_overrides: dict[str, float],
    default_n_ideality: float,
):
    output_dir = folder / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    devices, skipped_files = _collect_devices(folder)
    folder_summary = {
        "folder": folder.name,
        "output_dir": str(output_dir),
        "series_mode": series_mode,
        "default_n_ideality": float(default_n_ideality),
        "skipped_csv_files": skipped_files,
        "devices": [],
    }

    for base_name in sorted(devices.keys()):
        entry = devices[base_name]
        safe_name = _safe_stem(base_name)
        record = {
            "device": base_name,
            "dark_csv": str(entry["dark"]) if entry["dark"] else None,
            "light_csv": str(entry["light"]) if entry["light"] else None,
            "status": "ok",
            "plots": {},
        }
        n_seed = _resolve_n_ideality(
            folder,
            entry["dark"],
            entry["light"],
            n_ideality_overrides,
            default_n_ideality,
        )
        record["n_ideality_seed"] = float(n_seed)
        record["n_ideality_source"] = "saturation_slope_over_VT"

        dark_error = None
        light_error = None

        if entry["dark"] is not None:
            try:
                dark_iv = analyze.load_jv_csv(str(entry["dark"]))
                n_ideality, dark_metrics, shunt_fit, series_fit, saturation_fit = _fit_dark_with_self_consistent_n(
                    dark_iv,
                    series_mode,
                    n_seed,
                )
                record["n_ideality"] = float(n_ideality)
                dark_plot = output_dir / f"{safe_name}_dark_fit.png"
                analyze.plot_dark_jv(
                    dark_iv,
                    shunt_fit,
                    series_fit,
                    saturation_fit,
                    dark_plot,
                    n_ideality=n_ideality,
                )
                record["dark_metrics"] = _jsonable(dark_metrics)
                record["plots"]["dark_fit"] = str(dark_plot)
            except Exception as exc:
                dark_error = str(exc)
                record["dark_error"] = dark_error
                record["n_ideality"] = float(n_seed)

        if "n_ideality" not in record:
            record["n_ideality"] = float(n_seed)

        if entry["light"] is not None:
            try:
                light_iv = analyze.load_jv_csv(str(entry["light"]))
                light_metrics, power_fit = _extract_light_metrics(light_iv)
                power_plot = output_dir / f"{safe_name}_light_power.png"
                analyze.plot_light_power(light_iv, power_fit, power_plot)
                record["light_metrics"] = _jsonable(light_metrics)
                record["plots"]["light_power"] = str(power_plot)
            except Exception as exc:
                light_error = str(exc)
                record["light_error"] = light_error

        if dark_error and light_error:
            record["status"] = "error"
        elif dark_error or light_error:
            record["status"] = "partial"

        device_json = output_dir / f"{safe_name}.json"
        with device_json.open("w", encoding="utf-8") as f:
            json.dump(_jsonable(record), f, indent=2)
        record["json"] = str(device_json)
        folder_summary["devices"].append(record)

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(folder_summary), f, indent=2)

    folder_summary["summary_json"] = str(summary_path)
    return folder_summary


def find_data_folders(root: Path):
    folders = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if child.name.startswith("."):
            continue
        if child.name == "output":
            continue
        if any(child.glob("*_JV.csv")):
            folders.append(child)
    return folders


def main():
    parser = argparse.ArgumentParser(
        description="Batch process dark/light JV CSVs into plots + JSON outputs."
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Root directory containing folder datasets (default: current directory).",
    )
    parser.add_argument(
        "--series-mode",
        default="B",
        choices=["A", "B"],
        help="Mode passed into analyze._extract_series (A or B).",
    )
    parser.add_argument(
        "--n-ideality-default",
        type=float,
        default=DEFAULT_N_IDEALITY,
        help=f"Default n_ideality when no override matches (default: {DEFAULT_N_IDEALITY}).",
    )
    parser.add_argument(
        "--n-ideality-overrides",
        default=None,
        help=(
            "Path to JSON dict mapping paths to n_ideality values. "
            "Keys can be folder paths or CSV file paths, relative to --root or absolute."
        ),
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    series_mode = args.series_mode.upper()
    n_ideality_overrides = _load_n_ideality_overrides(root, args.n_ideality_overrides)

    folder_summaries = []
    folders = find_data_folders(root)
    for folder in folders:
        folder_summaries.append(
            process_folder(
                folder,
                series_mode,
                n_ideality_overrides,
                args.n_ideality_default,
            )
        )

    saturation_slope_global = {
        "root": str(root),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": 0,
        "devices": [],
    }
    for folder_summary in folder_summaries:
        for device in folder_summary.get("devices", []):
            dark_metrics = device.get("dark_metrics")
            if not dark_metrics:
                continue
            slope_over_vt = dark_metrics.get("saturation_slope_over_VT")
            if slope_over_vt is None:
                continue
            saturation_slope_global["devices"].append(
                {
                    "folder": folder_summary["folder"],
                    "device": device.get("device"),
                    "dark_csv": device.get("dark_csv"),
                    "n_ideality": device.get("n_ideality"),
                    "saturation_slope_over_VT": slope_over_vt,
                }
            )
    saturation_slope_global["count"] = len(saturation_slope_global["devices"])
    saturation_slope_path = root / "saturation_slope_over_VT_global.json"
    with saturation_slope_path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(saturation_slope_global), f, indent=2)

    batch_summary = {
        "root": str(root),
        "series_mode": series_mode,
        "default_n_ideality": float(args.n_ideality_default),
        "n_ideality_overrides_count": len(n_ideality_overrides),
        "saturation_slope_over_VT_global_json": str(saturation_slope_path),
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "folders_processed": [f["folder"] for f in folder_summaries],
        "folder_count": len(folder_summaries),
        "folders": folder_summaries,
    }
    batch_summary_path = root / "batch_output_summary.json"
    with batch_summary_path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(batch_summary), f, indent=2)

    print(f"Processed {len(folder_summaries)} folders.")
    print(f"Batch summary: {batch_summary_path}")
    print(f"Saturation slopes global JSON: {saturation_slope_path}")
    for folder_summary in folder_summaries:
        print(f"- {folder_summary['folder']}: {folder_summary['summary_json']}")

    dark_errors = []
    light_errors = []
    for folder_summary in folder_summaries:
        for device in folder_summary.get("devices", []):
            folder = folder_summary["folder"]
            name = device.get("device", "?")
            if device.get("dark_error"):
                dark_errors.append((folder, name, device["dark_error"]))
            if device.get("light_error"):
                light_errors.append((folder, name, device["light_error"]))

    if dark_errors or light_errors:
        print()
        print("--- Errors ---")
        if dark_errors:
            print(f"Dark fit errors: {len(dark_errors)}")
            by_msg = {}
            for folder, name, msg in dark_errors:
                by_msg.setdefault(msg, []).append(f"{folder}/{name}")
            for msg, devices in by_msg.items():
                print(f"  [{len(devices)}] {msg}")
                for d in devices[:5]:
                    print(f"      {d}")
                if len(devices) > 5:
                    print(f"      ... and {len(devices) - 5} more")
        if light_errors:
            print(f"Light power errors: {len(light_errors)}")
            by_msg = {}
            for folder, name, msg in light_errors:
                by_msg.setdefault(msg, []).append(f"{folder}/{name}")
            for msg, devices in by_msg.items():
                print(f"  [{len(devices)}] {msg}")
                for d in devices[:5]:
                    print(f"      {d}")
                if len(devices) > 5:
                    print(f"      ... and {len(devices) - 5} more")


if __name__ == "__main__":
    main()
