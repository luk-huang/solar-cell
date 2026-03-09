import argparse
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


METRICS_TO_PLOT = [
    ("dark.R_shunt_ohm", "Shunt resistance (ohm)"),
    ("dark.R_series_ohm", "Series resistance (ohm, corrected)"),
    ("dark.I_s_A", "Saturation current I_s (A)"),
    ("dark.n_ideality", "n_ideality"),
    ("light.P_max_W", "P_max (W)"),
    ("light.efficiency", "Efficiency"),
    ("light.FF", "Fill factor (FF)"),
    ("light.I_sc_A", "I_sc (A)"),
]
R_SERIES_LEAD_CORRECTION_OHM = 0.9


def _extract_d_id(device_name: str) -> str:
    match = re.search(r"(?i)\bD[_-]?(\d+)\b", device_name)
    if match:
        return f"D{int(match.group(1))}"
    trailing = re.search(r"(\d+)(?!.*\d)", device_name)
    if trailing:
        return f"D{int(trailing.group(1))}"
    return "D?"


def _is_finite_number(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _safe_metric_name(metric_name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", metric_name).strip("_")
    return name or "metric"


def _draw_day_connectors(ax, points_by_day: dict, day_color: dict):
    """
    Draw dotted lines connecting points belonging to the same day color.
    """
    for day, pts in points_by_day.items():
        if len(pts) < 2:
            continue
        pts_sorted = sorted(pts, key=lambda p: p[0])
        xs = [p[0] for p in pts_sorted]
        ys = [p[1] for p in pts_sorted]
        ax.plot(
            xs,
            ys,
            linestyle=":",
            lw=1.2,
            alpha=0.65,
            color=day_color.get(day, "gray"),
            zorder=1,
        )


def _parse_device_info(device_info_path: Path):
    """
    Parse DEVICE_INFO.md mapping table line:
    | D0 | 0 | 204 | 20 |
    """
    mapping = {}
    row_re = re.compile(
        r"^\|\s*D(\d+)\s*\|\s*\d+\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
    )
    with device_info_path.open("r", encoding="utf-8") as f:
        for line in f:
            m = row_re.match(line.strip())
            if not m:
                continue
            d_id = f"D{int(m.group(1))}"
            mapping[d_id] = {
                "W_um": float(m.group(2)),
                "N": float(m.group(3)),
            }
    if not mapping:
        raise RuntimeError(f"No D# -> (W,N) mappings found in {device_info_path}")
    return mapping


def _collect_records_from_batch(batch_summary: dict, d_to_wn: dict):
    records = []
    folder_order = []
    for folder_data in batch_summary.get("folders", []):
        day = folder_data.get("folder")
        if day is None:
            continue
        folder_order.append(day)
        for device_data in folder_data.get("devices", []):
            device_name = device_data.get("device", "unknown")

            # Data cleanup: Fri9am folder accidentally contains some Tue2 ("T2") devices.
            if day == "Fri9am" and re.search(r"(?i)\bT2\b", device_name):
                continue

            d_id = _extract_d_id(device_name)
            if d_id not in d_to_wn:
                continue
            rec = {
                "day": day,
                "device": device_name,
                "d_id": d_id,
                "W_um": d_to_wn[d_id]["W_um"],
                "N": d_to_wn[d_id]["N"],
            }
            dark_metrics = device_data.get("dark_metrics") or {}
            light_metrics = device_data.get("light_metrics") or {}
            for key, value in dark_metrics.items():
                if _is_finite_number(value):
                    v = float(value)
                    if key == "R_series_ohm":
                        v -= R_SERIES_LEAD_CORRECTION_OHM
                    rec[f"dark.{key}"] = v
            for key, value in light_metrics.items():
                if _is_finite_number(value):
                    rec[f"light.{key}"] = float(value)
            records.append(rec)
    return records, folder_order


def _plot_metric_vs_wn(
    records: list[dict],
    metric_key: str,
    metric_label: str,
    days: list[str],
    outpath: Path,
):
    day_set = {rec["day"] for rec in records}
    ordered_days = [d for d in days if d in day_set]
    if not ordered_days:
        ordered_days = sorted(day_set)
    cmap = plt.get_cmap("tab10")
    day_color = {day: cmap(i % 10) for i, day in enumerate(ordered_days)}

    if metric_key == "light.efficiency":
        fig = plt.figure(figsize=(12, 8))
        grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
        ax_w = fig.add_subplot(grid[0, 0])
        ax_n = fig.add_subplot(grid[0, 1])
        ax_wn = fig.add_subplot(grid[1, :])
        points_w = {day: [] for day in ordered_days}
        points_n = {day: [] for day in ordered_days}
        points_wn = {day: [] for day in ordered_days}
        any_points = False

        for rec in records:
            if metric_key not in rec:
                continue
            y = rec[metric_key]
            w_val = rec["W_um"]
            n_val = rec["N"]
            wn_val = w_val * n_val
            if (
                (not _is_finite_number(y))
                or (not _is_finite_number(w_val))
                or (not _is_finite_number(n_val))
                or (not _is_finite_number(wn_val))
            ):
                continue

            day = rec["day"]
            color = day_color.get(day, "gray")
            jitter_seed = hash((rec["device"], metric_key, "eff")) % 1000
            jitter = ((jitter_seed / 999.0) - 0.5)

            x_w = w_val + 2.0 * jitter
            x_n = n_val + 4.0 * jitter
            x_wn = wn_val + 8.0 * jitter
            ax_w.scatter(x_w, y, s=36, color=color, alpha=0.9, edgecolors="none", zorder=2)
            ax_n.scatter(x_n, y, s=36, color=color, alpha=0.9, edgecolors="none", zorder=2)
            ax_wn.scatter(x_wn, y, s=36, color=color, alpha=0.9, edgecolors="none", zorder=2)
            points_w[day].append((x_w, y))
            points_n[day].append((x_n, y))
            points_wn[day].append((x_wn, y))
            any_points = True

        if not any_points:
            plt.close(fig)
            return False

        _draw_day_connectors(ax_w, points_w, day_color)
        _draw_day_connectors(ax_n, points_n, day_color)
        _draw_day_connectors(ax_wn, points_wn, day_color)

        ax_w.set_xlabel("W (um)")
        ax_w.set_ylabel(metric_label)
        ax_w.set_title(f"{metric_label} vs W")
        ax_w.grid(True, alpha=0.3)

        ax_n.set_xlabel("N (finger count)")
        ax_n.set_ylabel(metric_label)
        ax_n.set_title(f"{metric_label} vs N")
        ax_n.grid(True, alpha=0.3)

        ax_wn.set_xlabel("W*N")
        ax_wn.set_ylabel(metric_label)
        ax_wn.set_title(f"{metric_label} vs WN")
        ax_wn.grid(True, alpha=0.3)

        handles = [
            Line2D([0], [0], marker="o", color="w", label=day, markerfacecolor=day_color[day], markersize=6)
            for day in ordered_days
        ]
        fig.legend(handles=handles, title="Day", loc="upper right", bbox_to_anchor=(0.995, 0.98))
        fig.tight_layout(rect=(0, 0, 0.97, 1))
        fig.savefig(outpath, dpi=220)
        plt.close(fig)
        return True

    fig, (ax_w, ax_n) = plt.subplots(1, 2, figsize=(12, 5))
    points_w = {day: [] for day in ordered_days}
    points_n = {day: [] for day in ordered_days}
    any_points = False

    for rec in records:
        if metric_key not in rec:
            continue
        y = rec[metric_key]
        if not _is_finite_number(y):
            continue
        day = rec["day"]
        color = day_color.get(day, "gray")

        # Jitter to reduce overlap on repeated W/N values.
        jitter_seed = hash((rec["device"], metric_key)) % 1000
        jitter = ((jitter_seed / 999.0) - 0.5)
        x_w = rec["W_um"] + 2.0 * jitter
        x_n = rec["N"] + 4.0 * jitter
        ax_w.scatter(x_w, y, s=36, color=color, alpha=0.9, edgecolors="none", zorder=2)
        ax_n.scatter(x_n, y, s=36, color=color, alpha=0.9, edgecolors="none", zorder=2)
        points_w[day].append((x_w, y))
        points_n[day].append((x_n, y))
        any_points = True

    if not any_points:
        plt.close(fig)
        return False

    _draw_day_connectors(ax_w, points_w, day_color)
    _draw_day_connectors(ax_n, points_n, day_color)

    ax_w.set_xlabel("W (um)")
    ax_w.set_ylabel(metric_label)
    ax_w.set_title(f"{metric_label} vs W")
    ax_w.grid(True, alpha=0.3)

    ax_n.set_xlabel("N (finger count)")
    ax_n.set_ylabel(metric_label)
    ax_n.set_title(f"{metric_label} vs N")
    ax_n.grid(True, alpha=0.3)

    handles = [
        Line2D([0], [0], marker="o", color="w", label=day, markerfacecolor=day_color[day], markersize=6)
        for day in ordered_days
    ]
    fig.legend(handles=handles, title="Day", loc="upper right", bbox_to_anchor=(0.995, 0.98))
    fig.tight_layout(rect=(0, 0, 0.97, 1))
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
    return True


def _plot_r_series_log_vs_log_nw(records: list[dict], days: list[str], outpath: Path):
    metric_key = "dark.R_series_ohm"
    day_set = {rec["day"] for rec in records}
    ordered_days = [d for d in days if d in day_set]
    if not ordered_days:
        ordered_days = sorted(day_set)
    cmap = plt.get_cmap("tab10")
    day_color = {day: cmap(i % 10) for i, day in enumerate(ordered_days)}

    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    points = {day: [] for day in ordered_days}
    any_points = False
    for rec in records:
        if metric_key not in rec:
            continue
        r_series = rec[metric_key]
        nw = rec["N"] * rec["W_um"]
        if (not _is_finite_number(r_series)) or (not _is_finite_number(nw)):
            continue
        if r_series <= 0 or nw <= 0:
            continue
        day = rec["day"]
        color = day_color.get(day, "gray")
        jitter_seed = hash((rec["device"], "rseries_log_nw")) % 1000
        jitter = ((jitter_seed / 999.0) - 0.5) * 0.03
        x = np.log10(nw) + jitter
        y = np.log10(r_series)
        ax.scatter(
            x,
            y,
            s=40,
            color=color,
            alpha=0.9,
            edgecolors="none",
            zorder=2,
        )
        points[day].append((x, y))
        any_points = True

    if not any_points:
        plt.close(fig)
        return False

    _draw_day_connectors(ax, points, day_color)

    ax.set_xlabel("log10(N*W)")
    ax.set_ylabel("log10(R_series)")
    ax.set_title("log10(R_series) vs log10(N*W)")
    ax.grid(True, alpha=0.3)
    handles = [
        Line2D([0], [0], marker="o", color="w", label=day, markerfacecolor=day_color[day], markersize=6)
        for day in ordered_days
    ]
    ax.legend(handles=handles, title="Day", loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
    return True


def _plot_r_shunt_log_vs_log_nw(records: list[dict], days: list[str], outpath: Path):
    metric_key = "dark.R_shunt_ohm"
    day_set = {rec["day"] for rec in records}
    ordered_days = [d for d in days if d in day_set]
    if not ordered_days:
        ordered_days = sorted(day_set)
    cmap = plt.get_cmap("tab10")
    day_color = {day: cmap(i % 10) for i, day in enumerate(ordered_days)}

    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    points = {day: [] for day in ordered_days}
    any_points = False
    for rec in records:
        if metric_key not in rec:
            continue
        r_shunt = rec[metric_key]
        nw = rec["N"] * rec["W_um"]
        if (not _is_finite_number(r_shunt)) or (not _is_finite_number(nw)):
            continue
        if r_shunt <= 0 or nw <= 0:
            continue
        day = rec["day"]
        color = day_color.get(day, "gray")
        jitter_seed = hash((rec["device"], "rshunt_log_nw")) % 1000
        jitter = ((jitter_seed / 999.0) - 0.5) * 0.03
        x = np.log10(nw) + jitter
        y = np.log10(r_shunt)
        ax.scatter(x, y, s=40, color=color, alpha=0.9, edgecolors="none", zorder=2)
        points[day].append((x, y))
        any_points = True

    if not any_points:
        plt.close(fig)
        return False

    _draw_day_connectors(ax, points, day_color)
    ax.set_xlabel("log10(N*W)")
    ax.set_ylabel("log10(R_shunt)")
    ax.set_title("log10(R_shunt) vs log10(N*W)")
    ax.grid(True, alpha=0.3)
    handles = [
        Line2D([0], [0], marker="o", color="w", label=day, markerfacecolor=day_color[day], markersize=6)
        for day in ordered_days
    ]
    ax.legend(handles=handles, title="Day", loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
    return True


def _plot_efficiency_vs_n_ideality(records: list[dict], days: list[str], outpath: Path):
    day_set = {rec["day"] for rec in records}
    ordered_days = [d for d in days if d in day_set]
    if not ordered_days:
        ordered_days = sorted(day_set)
    cmap = plt.get_cmap("tab10")
    day_color = {day: cmap(i % 10) for i, day in enumerate(ordered_days)}

    fig, ax = plt.subplots(figsize=(7, 5))
    points = {day: [] for day in ordered_days}
    any_points = False
    for rec in records:
        x = rec.get("dark.n_ideality")
        y = rec.get("light.efficiency")
        if (not _is_finite_number(x)) or (not _is_finite_number(y)):
            continue
        x_val = float(rec["dark.n_ideality"])
        y_val = float(rec["light.efficiency"])
        day = rec["day"]
        color = day_color.get(day, "gray")
        jitter_seed = hash((rec["device"], "eff_vs_n")) % 1000
        jitter = ((jitter_seed / 999.0) - 0.5) * 0.03
        x = x_val + jitter
        ax.scatter(x, y_val, s=40, color=color, alpha=0.9, edgecolors="none", zorder=2)
        points[day].append((x, y_val))
        any_points = True

    if not any_points:
        plt.close(fig)
        return False

    _draw_day_connectors(ax, points, day_color)

    ax.set_xlabel("n_ideality")
    ax.set_ylabel("Efficiency")
    ax.set_title("Efficiency vs n_ideality")
    ax.grid(True, alpha=0.3)

    handles = [
        Line2D([0], [0], marker="o", color="w", label=day, markerfacecolor=day_color[day], markersize=6)
        for day in ordered_days
    ]
    ax.legend(handles=handles, title="Day", loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
    return True


def _plot_efficiency_vs_resistance(
    records: list[dict],
    days: list[str],
    x_key: str,
    x_label: str,
    title: str,
    outpath: Path,
):
    day_set = {rec["day"] for rec in records}
    ordered_days = [d for d in days if d in day_set]
    if not ordered_days:
        ordered_days = sorted(day_set)
    cmap = plt.get_cmap("tab10")
    day_color = {day: cmap(i % 10) for i, day in enumerate(ordered_days)}

    fig, ax = plt.subplots(figsize=(7, 5))
    points = {day: [] for day in ordered_days}
    any_points = False
    for rec in records:
        x = rec.get(x_key)
        y = rec.get("light.efficiency")
        if (not _is_finite_number(x)) or (not _is_finite_number(y)):
            continue
        x_val = float(rec[x_key])
        y_val = float(rec["light.efficiency"])
        day = rec["day"]
        color = day_color.get(day, "gray")
        jitter_seed = hash((rec["device"], x_key, "eff_vs_r")) % 1000
        jitter = ((jitter_seed / 999.0) - 0.5) * 0.03
        x_plot = x_val + jitter
        ax.scatter(x_plot, y_val, s=40, color=color, alpha=0.9, edgecolors="none", zorder=2)
        points[day].append((x_plot, y_val))
        any_points = True

    if not any_points:
        plt.close(fig)
        return False

    _draw_day_connectors(ax, points, day_color)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Efficiency")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    handles = [
        Line2D([0], [0], marker="o", color="w", label=day, markerfacecolor=day_color[day], markersize=6)
        for day in ordered_days
    ]
    ax.legend(handles=handles, title="Day", loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
    return True


def _plot_metric_by_day(
    records: list[dict],
    metric_key: str,
    y_label: str,
    title: str,
    days: list[str],
    outpath: Path,
):
    day_set = {rec["day"] for rec in records}
    ordered_days = [d for d in days if d in day_set]
    if not ordered_days:
        ordered_days = sorted(day_set)
    day_to_x = {day: i for i, day in enumerate(ordered_days)}
    d_ids = sorted({rec["d_id"] for rec in records})
    cmap = plt.get_cmap("tab20")
    d_color = {d_id: cmap(i % 20) for i, d_id in enumerate(d_ids)}

    fig, ax = plt.subplots(figsize=(10, 5))
    any_points = False
    for rec in records:
        y = rec.get(metric_key)
        if not _is_finite_number(y):
            continue
        y_val = float(rec[metric_key])
        day = rec["day"]
        if day not in day_to_x:
            continue
        x = day_to_x[day]
        jitter_seed = hash((rec["device"], metric_key, "day")) % 1000
        jitter = ((jitter_seed / 999.0) - 0.5) * 0.22
        ax.scatter(
            x + jitter,
            y_val,
            s=38,
            color=d_color.get(rec["d_id"], "gray"),
            alpha=0.9,
            edgecolors="none",
        )
        any_points = True

    if not any_points:
        plt.close(fig)
        return False

    ax.set_xticks(range(len(ordered_days)))
    ax.set_xticklabels(ordered_days)
    ax.set_xlabel("Day Folder")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    for x in range(len(ordered_days)):
        ax.axvline(x, color="0.92", lw=1, zorder=0)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot selected metrics vs W and N, colored by day."
        )
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Project root containing batch_output_summary.json (default: current directory).",
    )
    parser.add_argument(
        "--batch-summary",
        default="batch_output_summary.json",
        help="Path to batch output summary JSON (default: batch_output_summary.json).",
    )
    parser.add_argument(
        "--device-info",
        default="DEVICE_INFO.md",
        help="Path to DEVICE_INFO.md with D# -> (W,N) mapping.",
    )
    parser.add_argument(
        "--outdir",
        default="aggregate_output",
        help="Directory to write aggregate plots/JSON (default: aggregate_output).",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()

    batch_summary_path = Path(args.batch_summary)
    if not batch_summary_path.is_absolute():
        batch_summary_path = root / batch_summary_path
    if not batch_summary_path.exists():
        raise FileNotFoundError(f"Batch summary not found: {batch_summary_path}")

    device_info_path = Path(args.device_info)
    if not device_info_path.is_absolute():
        device_info_path = root / device_info_path
    if not device_info_path.exists():
        raise FileNotFoundError(f"Device info not found: {device_info_path}")

    with batch_summary_path.open("r", encoding="utf-8") as f:
        batch_summary = json.load(f)
    d_to_wn = _parse_device_info(device_info_path)
    records, folder_order = _collect_records_from_batch(batch_summary, d_to_wn)
    if not records:
        raise RuntimeError("No matching device records with D# mapping found.")

    days = batch_summary.get("folders_processed") or folder_order
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = root / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    plotted = []
    for metric_key, metric_label in METRICS_TO_PLOT:
        outpath = outdir / f"{_safe_metric_name(metric_key)}_vs_WN.png"
        if _plot_metric_vs_wn(records, metric_key, metric_label, days, outpath):
            plotted.append(
                {
                    "metric_key": metric_key,
                    "metric_label": metric_label,
                    "plot": str(outpath),
                }
            )

    r_series_log_nw_path = outdir / "dark.R_series_ohm_log_vs_log_NW.png"
    if _plot_r_series_log_vs_log_nw(records, days, r_series_log_nw_path):
        plotted.append(
            {
                "metric_key": "dark.R_series_ohm_log_vs_log_NW",
                "metric_label": "log10(R_series) vs log10(N*W)",
                "plot": str(r_series_log_nw_path),
            }
        )

    r_shunt_log_nw_path = outdir / "dark.R_shunt_ohm_log_vs_log_NW.png"
    if _plot_r_shunt_log_vs_log_nw(records, days, r_shunt_log_nw_path):
        plotted.append(
            {
                "metric_key": "dark.R_shunt_ohm_log_vs_log_NW",
                "metric_label": "log10(R_shunt) vs log10(N*W)",
                "plot": str(r_shunt_log_nw_path),
            }
        )

    eff_vs_n_path = outdir / "efficiency_vs_n_ideality.png"
    if _plot_efficiency_vs_n_ideality(records, days, eff_vs_n_path):
        plotted.append(
            {
                "metric_key": "light.efficiency_vs_dark.n_ideality",
                "metric_label": "Efficiency vs n_ideality",
                "plot": str(eff_vs_n_path),
            }
        )

    eff_vs_rseries_path = outdir / "efficiency_vs_R_series.png"
    if _plot_efficiency_vs_resistance(
        records,
        days,
        x_key="dark.R_series_ohm",
        x_label="R_series (ohm, corrected)",
        title="Efficiency vs R_series",
        outpath=eff_vs_rseries_path,
    ):
        plotted.append(
            {
                "metric_key": "light.efficiency_vs_dark.R_series_ohm",
                "metric_label": "Efficiency vs R_series",
                "plot": str(eff_vs_rseries_path),
            }
        )

    eff_vs_rshunt_path = outdir / "efficiency_vs_R_shunt.png"
    if _plot_efficiency_vs_resistance(
        records,
        days,
        x_key="dark.R_shunt_ohm",
        x_label="R_shunt (ohm)",
        title="Efficiency vs R_shunt",
        outpath=eff_vs_rshunt_path,
    ):
        plotted.append(
            {
                "metric_key": "light.efficiency_vs_dark.R_shunt_ohm",
                "metric_label": "Efficiency vs R_shunt",
                "plot": str(eff_vs_rshunt_path),
            }
        )

    # Compatibility export requested for existing filename.
    sat_over_vt_path = outdir / "dark.saturation_slope_over_VT.png"
    if _plot_metric_by_day(
        records,
        metric_key="dark.saturation_slope_over_VT",
        y_label=r"$n_{ideality}$",
        title=r"$n_{ideality}$ by Day",
        days=days,
        outpath=sat_over_vt_path,
    ):
        plotted.append(
            {
                "metric_key": "dark.saturation_slope_over_VT",
                "metric_label": r"$n_{ideality}$",
                "plot": str(sat_over_vt_path),
            }
        )

    manifest = {
        "root": str(root),
        "batch_summary": str(batch_summary_path),
        "device_info": str(device_info_path),
        "outdir": str(outdir),
        "days": days,
        "record_count": len(records),
        "plots_written": plotted,
    }
    manifest_path = outdir / "manifest_wn.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote {len(plotted)} W/N plots to: {outdir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
