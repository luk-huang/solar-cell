import argparse
import csv
import importlib
from pathlib import Path
import numpy as np


V_T = 0.02585  # Volts
DEFAULT_N_IDEALITY = 1.85
area = 2.56 / (100 ** 2) # 2.56 cm^2
P_AM = 1000 # 1000 W / m^2

def extract(iv_dark, iv_light=None, n_ideality: float = DEFAULT_N_IDEALITY, series_mode: str = "B"):
    """
    Extract R_sh and R_series with linear regressions on dark JV data.

    I = I_S exp[(V - I R_s)/V_T - 1] + (V - I R_s)/(R_sh) - I_L
    """
    series_fit = _extract_series(iv_dark, mode=series_mode, n_ideality=n_ideality)
    shunt_fit = _extract_shunt(iv_dark)
    saturation_fit = _extract_saturation(
        iv_dark,
        series_fit["R_series_ohm"],
        shunt_fit["R_shunt_ohm"],
        n_ideality=n_ideality,
    )

    result = {
        "n_ideality": float(n_ideality),
        "R_series_ohm": series_fit["R_series_ohm"],
        "R_shunt_ohm": shunt_fit["R_shunt_ohm"],
        "I_s_A": saturation_fit["I_s_A"],
        "saturation_slope_V": saturation_fit["slope_V"],
        "saturation_slope_over_VT": saturation_fit["slope_V"] / V_T,
        "series_points_used": series_fit["points_used"],
        "shunt_points_used": shunt_fit["points_used"],
        "saturation_points_used": saturation_fit["points_used"],
        "series_intercept_v": series_fit["intercept_v"],
        "shunt_intercept_v": shunt_fit["intercept_v"],
        "saturation_intercept_lnA": saturation_fit["intercept_lnA"],
    }

    if iv_light is not None:
        power_fit = _extract_power(iv_light)
        result.update(power_fit)

    return result


def _extract_shunt(iv_dark):
    """
    Extract R_sh by linear regression of V onto I for V < -15 V_T for dark data.

    I - V_j / R_sh_guess > 5 n_ideality * V_T / R_s_guess 

    R_s_guess ~ 2.15 Ohms
    R_sh_guess ~ 30K Ohms
    """
    voltage, current = iv_dark
    mask = (voltage < (-5 * V_T)) & (voltage > -0.70 + 5 * V_T)
    selected_current = current[mask]
    selected_voltage = voltage[mask]

    if selected_current.size < 2:
        raise ValueError("Not enough points in shunt region (V < -15*V_T).")

    slope, intercept = np.polyfit(selected_current, selected_voltage, 1)
    return {
        "R_shunt_ohm": float(slope),
        "intercept_v": float(intercept),
        "points_used": int(selected_current.size),
        "mask": mask,
    }


def _extract_series(iv_dark, mode: str = "B", n_ideality: float = DEFAULT_N_IDEALITY):
    """
    Extract R_series by linear regression of V onto I.

    mode A:
        I_d_guess = I - V_j_guess / R_sh_guess > 5 * n_ideality * V_T / R_s_guess
    mode B:
        V in [V_max - 4*V_T, V_max]

    where:
        V_j_guess = V - I * R_s_guess, R_s_guess = 2.15 Ohms, R_sh_guess = 30k Ohms.
    """
    voltage, current = iv_dark
    mode_key = mode.upper()

    r_s_guess = 2.15
    r_sh_guess = 30_000.0
    v_j_guess = voltage - (current * r_s_guess)
    i_d_guess = current - (v_j_guess / r_sh_guess)
    threshold = 1.0 * n_ideality * V_T / r_s_guess

    v_max = np.max(voltage)
    v_min = v_max - (4 * V_T)
    mode_a = i_d_guess > threshold
    mode_b = (voltage >= v_min) & (voltage <= v_max)
    if mode_key == "A":
        mask = mode_a
    elif mode_key == "B":
        mask = mode_b
    else:
        raise ValueError("Invalid series mode. Use 'A' or 'B'.")
    selected_current = current[mask]
    selected_voltage = voltage[mask]

    if selected_current.size < 2:
        raise ValueError(
            f"Not enough points in series region for mode {mode_key}."
        )

    slope, intercept = np.polyfit(selected_current, selected_voltage, 1)
    return {
        "R_series_ohm": float(slope),
        "intercept_v": float(intercept),
        "points_used": int(selected_current.size),
        "mask": mask,
    }

def _extract_saturation(
    iv_dark,
    R_series: float,
    R_shunt: float,
    n_ideality: float = DEFAULT_N_IDEALITY,
):
    """
    Extracts I_s by linear regression of ln [I - (V - I R_s)/R_sh] onto V - I * R_s on the following range of datapoints

    Conditions:
        - [V - I R_s]/(n V_T) > m
        - m I R_s < n V_T
    where m is tried in order: 5.0, then 0.5, then 0.25.
    """
    voltage, current = iv_dark

    # Apply saturation-region conditions plus log-domain validity.
    x_all = voltage - (current * R_series)
    log_arg_all = current - (x_all / R_shunt)
    multipliers = (5.0, 1.0, 0.0)
    selected_mask = None
    selected_multiplier = multipliers[0]
    for m in multipliers:
        cond_1 = (x_all / (n_ideality * V_T)) > m
        cond_2 = (m * current * R_series) < (n_ideality * V_T)
        candidate_mask = cond_1 & cond_2 & (log_arg_all > 0)
        if x_all[candidate_mask].size >= 2:
            selected_mask = candidate_mask
            selected_multiplier = m
            break

    if selected_mask is None:
        raise ValueError(
            "Not enough points in saturation region with "
            "(V-I*R_s)/(nV_T) > m, m*I*R_s < nV_T, and I-(V-I*R_s)/R_sh > 0 "
            "for m in [5.0, 0.5, 0.25]."
        )

    mask = selected_mask
    x = x_all[mask]
    log_arg = log_arg_all[mask]
    y = np.log(log_arg)
    slope, intercept = np.polyfit(x, y, 1)
    if np.isclose(slope, 0.0):
        raise ValueError("Saturation fit slope is zero; cannot take inverse slope.")
    inverse_slope_v = 1.0 / slope

    return {
        "I_s_A": float(np.exp(intercept)),
        "intercept_lnA": float(intercept),
        "slope_V": float(inverse_slope_v),
        "points_used": int(x.size),
        "threshold_multiplier": float(selected_multiplier),
        "mask": mask,
    }

def _extract_power(iv_light):
    """
    Calculates the following
    - V_oc (voltage at 0 current)
    - I_sc (current at 0 voltage)
    - V_max, I_max, P_max: Maximum overwhen P = - I * V

    And then computes
    eff = P_max / (area * P_AM)
    FF = V_max * I_max / (V_oc * I_sc)
    """
    voltage, current = iv_light

    def _interp_x_at_y0(x, y):
        # Find x where y crosses zero using linear interpolation.
        zero_idx = np.where(np.isclose(y, 0.0))[0]
        if zero_idx.size > 0:
            return float(x[zero_idx[0]])

        crossings = np.where(np.signbit(y[:-1]) != np.signbit(y[1:]))[0]
        if crossings.size == 0:
            nearest = int(np.argmin(np.abs(y)))
            return float(x[nearest])

        i = int(crossings[0])
        x0, x1 = x[i], x[i + 1]
        y0, y1 = y[i], y[i + 1]
        if np.isclose(y1, y0):
            return float(0.5 * (x0 + x1))
        return float(x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0))

    power = -current * voltage
    idx_pmax = int(np.argmax(power))

    v_oc = _interp_x_at_y0(voltage, current)
    i_sc = _interp_x_at_y0(current, voltage)
    v_max = float(voltage[idx_pmax])
    i_max = float(current[idx_pmax])
    p_max = float(power[idx_pmax])

    denom = v_oc * i_sc
    ff = float((v_max * i_max) / denom) if not np.isclose(denom, 0.0) else float("nan")
    eff = float(p_max / (area * P_AM))

    return {
        "V_oc_V": float(v_oc),
        "I_sc_A": float(i_sc),
        "V_max_V": v_max,
        "I_max_A": i_max,
        "P_max_W": p_max,
        "FF": ff,
        "efficiency": eff,
        "power_curve_W": power,
    }


def _dark_iv_theory(
    V,
    I_s,
    R_s,
    R_sh,
    I_L: float = 0.0,
    n_ideality: float = DEFAULT_N_IDEALITY,
):
    """
    Theoretical dark IV model solved with Lambert W.
    """
    from scipy.special import lambertw
    V = np.asarray(V, dtype=float)
    a = n_ideality * V_T  # nV_T

    # Handle special cases cleanly
    if R_s == 0:
        return I_s * (np.exp(V / a) - 1.0) + V / R_sh
    if np.isinf(R_sh):
        # No shunt: I = I_s*(exp((V - I*R_s)/a) - 1)
        # => I = (a/R_s) W((I_s*R_s/a) * exp((V + I_s*R_s)/a)) - I_s
        arg = (I_s * R_s / a) * np.exp((V + I_s * R_s) / a)
        return np.real((a / R_s) * lambertw(arg) - I_s)

    denom = (R_s + R_sh)
    A = (I_s * R_s * R_sh) / (a * denom)
    arg = A * np.exp(A + (V * R_sh) / (a * denom))

    I = (a / R_s) * lambertw(arg) + (V - I_s * R_sh) / denom
    return np.real(I)


def plot_light_power(iv_light, power_fit, output_path):
    """
    Plot light JV power curve P = -I*V and mark the maximum-power point.
    """
    import matplotlib.pyplot as plt

    voltage, _current = iv_light
    power = power_fit["power_curve_W"]
    v_max = power_fit["V_max_V"]
    p_max = power_fit["P_max_W"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(voltage, power, color="tab:orange", lw=2, label="P = -I*V")
    ax.scatter([v_max], [p_max], color="black", s=40, zorder=3, label="MPP")
    ax.axvline(v_max, color="0.4", linestyle="--", lw=1)
    ax.axhline(p_max, color="0.4", linestyle="--", lw=1)

    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Power (W)")
    ax.set_title("Light JV Power Curve")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.text(
        0.03,
        0.97,
        f"Voc={power_fit['V_oc_V']:.4f} V\n"
        f"Isc={power_fit['I_sc_A']:.4e} A\n"
        f"Pmax={power_fit['P_max_W']:.4e} W\n"
        f"FF={power_fit['FF']:.4f}\n"
        f"Eff={power_fit['efficiency']:.4%}",
        transform=ax.transAxes,
        va="top",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_dark_jv(
    iv_dark,
    shunt_fit,
    series_fit,
    saturation_fit,
    output_path,
    n_ideality: float = DEFAULT_N_IDEALITY,
):
    """
    Plot dark JV data with:
    - global JV fits,
    - linearized saturation fit,
    - zoomed series-fit region with measured scatter points,
    - zoomed shunt-fit region with measured scatter points.
    """
    import matplotlib.pyplot as plt

    voltage, current = iv_dark

    fig = plt.figure(figsize=(13, 10))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.2, 1], height_ratios=[1, 1])
    ax_jv = fig.add_subplot(grid[0, 0])
    ax_semilog = fig.add_subplot(grid[1, 0], sharex=ax_jv)
    right_grid = grid[:, 1].subgridspec(3, 1, height_ratios=[1, 1, 1])
    ax_sat = fig.add_subplot(right_grid[0, 0])
    ax_series_zoom = fig.add_subplot(right_grid[1, 0])
    ax_shunt_zoom = fig.add_subplot(right_grid[2, 0])
    ax_jv.plot(voltage, current, color="black", lw=1.5, label="Dark JV")

    shunt_mask = shunt_fit["mask"]
    shunt_current = current[shunt_mask]
    shunt_fit_voltage = shunt_fit["R_shunt_ohm"] * shunt_current + shunt_fit["intercept_v"]
    ax_jv.plot(shunt_fit_voltage, shunt_current, color="tab:blue", lw=3.2, label="Shunt fit")

    series_mask = series_fit["mask"]
    series_current = current[series_mask]
    series_fit_voltage = series_fit["R_series_ohm"] * series_current + series_fit["intercept_v"]
    ax_jv.plot(series_fit_voltage, series_current, color="tab:red", lw=2, label="Series fit")

    sat_mask = saturation_fit["mask"]
    sat_current = current[sat_mask]
    sat_voltage = voltage[sat_mask]
    sat_x = sat_voltage - (sat_current * series_fit["R_series_ohm"])
    sat_log_arg = sat_current - (sat_x / shunt_fit["R_shunt_ohm"])
    sat_ln_log_arg = np.log(sat_log_arg)
    sat_slope_inv_v = 1.0 / saturation_fit["slope_V"]
    sat_ln_log_arg_fit = sat_slope_inv_v * sat_x + saturation_fit["intercept_lnA"]
    sat_log_arg_fit = np.exp(sat_ln_log_arg_fit)
    sat_current_fit = sat_log_arg_fit + (sat_x / shunt_fit["R_shunt_ohm"])
    ax_jv.plot(sat_voltage, sat_current_fit, color="tab:green", lw=3.2, label="Saturation fit")
    theory_current = _dark_iv_theory(
        voltage,
        saturation_fit["I_s_A"],
        series_fit["R_series_ohm"],
        shunt_fit["R_shunt_ohm"],
        n_ideality=n_ideality,
    )
    ax_jv.plot(voltage, theory_current, color="tab:orange", lw=2.0, linestyle="--", label="Dark-IV theory")

    # Reference family: (V - I*R_s)/V_T = m for m = -10..25.
    rs = series_fit["R_series_ohm"]
    v_line = np.linspace(np.min(voltage), np.max(voltage), 400)
    i_min = np.min(current)
    i_max = np.max(current)
    i_pad = 0.1 * (i_max - i_min)
    i_low = i_min - i_pad
    i_high = i_max + i_pad
    showed_ref_legend = False
    m0_endpoint = None
    for m in range(-10, 26):
        i_line = (v_line - (m * V_T)) / rs
        mask = (i_line >= i_low) & (i_line <= i_high)
        if np.count_nonzero(mask) < 2:
            continue
        x_masked = v_line[mask]
        y_masked = i_line[mask]
        label = "(V - I*R_s)/V_T = m, m=-10..25" if not showed_ref_legend else None
        if m == 0:
            ax_jv.plot(x_masked, y_masked, linestyle=":", color="0.25", lw=2.2, alpha=0.95, label=label)
            m0_endpoint = (x_masked[-1], y_masked[-1])
        else:
            ax_jv.plot(x_masked, y_masked, linestyle=":", color="0.5", lw=1.0, alpha=0.7, label=label)
        showed_ref_legend = True

    if m0_endpoint is not None:
        ax_jv.text(
            m0_endpoint[0] - 0.06,
            m0_endpoint[1] + 0.0015,
            "m = 0",
            color="0.2",
            fontsize=8,
            weight="bold",
        )

    ax_jv.set_xlabel("Voltage (V)")
    ax_jv.set_ylabel("Current (A)")
    ax_jv.set_title("Dark JV with Fits")
    ax_jv.grid(True, alpha=0.3)
    ax_jv.legend()

    # Semi-log panel below JV: ln|I| vs V.
    nonzero_mask = np.abs(current) > 0
    semilog_voltage = voltage[nonzero_mask]
    semilog_ln_abs_current = np.log(np.abs(current[nonzero_mask]))
    ax_semilog.scatter(
        semilog_voltage,
        semilog_ln_abs_current,
        color="tab:purple",
        s=18,
        label="Data",
    )
    theory_semilog_mask = np.isfinite(theory_current) & (np.abs(theory_current) > 0)
    theory_voltage = voltage[theory_semilog_mask]
    theory_ln_abs_current = np.log(np.abs(theory_current[theory_semilog_mask]))
    ax_semilog.plot(
        theory_voltage,
        theory_ln_abs_current,
        color="tab:orange",
        lw=2.0,
        linestyle="--",
        label="Theory",
    )
    for fit_voltage, fit_current, fit_color, fit_label, fit_lw in (
        (shunt_fit_voltage, shunt_current, "tab:blue", "Shunt fit", 2.2),
        (series_fit_voltage, series_current, "tab:red", "Series fit", 2.2),
        (sat_voltage, sat_current_fit, "tab:green", "Saturation fit", 2.6),
    ):
        fit_mask = np.isfinite(fit_voltage) & np.isfinite(fit_current) & (np.abs(fit_current) > 0)
        if np.count_nonzero(fit_mask) < 2:
            continue
        fit_v = fit_voltage[fit_mask]
        fit_i = fit_current[fit_mask]
        order = np.argsort(fit_v)
        ax_semilog.plot(
            fit_v[order],
            np.log(np.abs(fit_i[order])),
            color=fit_color,
            lw=fit_lw,
            label=fit_label,
        )
    ax_semilog.set_xlabel("Voltage (V)")
    ax_semilog.set_ylabel("ln|I|")
    ax_semilog.set_title("Semi-log: ln|I| vs V")
    ax_semilog.set_ylim(bottom=-20)
    ax_semilog.grid(True, alpha=0.3)
    ax_semilog.legend()

    ax_sat.scatter(sat_x, sat_ln_log_arg, color="tab:green", s=18, label="ln(arg) data")
    x_line = np.linspace(np.min(sat_x), np.max(sat_x), 100)
    y_line = sat_slope_inv_v * x_line + saturation_fit["intercept_lnA"]
    ax_sat.plot(x_line, y_line, color="tab:green", lw=2, label="Linear fit")
    ax_sat.set_xlabel("V - I*R_s (V)")
    ax_sat.set_ylabel("ln[I - (V - I*R_s)/R_sh]")
    ax_sat.set_title("Saturation Linearized Fit")
    ax_sat.grid(True, alpha=0.3)
    ax_sat.legend()
    ax_sat.text(
        0.04,
        0.96,
        f"Inverse slope: {saturation_fit['slope_V']:.4f} V",
        transform=ax_sat.transAxes,
        va="top",
    )

    # Series-fit zoom panel (actual points as scatter + fitted line).
    series_voltage = voltage[series_mask]
    series_current = current[series_mask]
    order = np.argsort(series_voltage)
    series_voltage_sorted = series_voltage[order]
    series_current_sorted = series_current[order]

    series_current_fit = (series_voltage_sorted - series_fit["intercept_v"]) / series_fit["R_series_ohm"]
    ax_series_zoom.scatter(
        series_voltage_sorted,
        series_current_sorted,
        color="tab:red",
        s=28,
        label="Series-region data",
    )
    ax_series_zoom.plot(
        series_voltage_sorted,
        series_current_fit,
        color="black",
        lw=1.8,
        label="Series linear fit",
    )

    v_pad = max(0.005, 0.08 * (np.max(series_voltage_sorted) - np.min(series_voltage_sorted)))
    i_pad = max(1e-7, 0.12 * (np.max(series_current_sorted) - np.min(series_current_sorted)))
    ax_series_zoom.set_xlim(np.min(series_voltage_sorted) - v_pad, np.max(series_voltage_sorted) + v_pad)
    ax_series_zoom.set_ylim(np.min(series_current_sorted) - i_pad, np.max(series_current_sorted) + i_pad)
    ax_series_zoom.set_xlabel("Voltage (V)")
    ax_series_zoom.set_ylabel("Current (A)")
    # ax_series_zoom.set_title("Series Fit Zoom")
    ax_series_zoom.grid(True, alpha=0.3)
    ax_series_zoom.legend()

    # Shunt-fit zoom panel (actual points as scatter + fitted line).
    shunt_voltage = voltage[shunt_mask]
    shunt_current = current[shunt_mask]
    shunt_order = np.argsort(shunt_voltage)
    shunt_voltage_sorted = shunt_voltage[shunt_order]
    shunt_current_sorted = shunt_current[shunt_order]

    shunt_current_fit = (shunt_voltage_sorted - shunt_fit["intercept_v"]) / shunt_fit["R_shunt_ohm"]
    ax_shunt_zoom.scatter(
        shunt_voltage_sorted,
        shunt_current_sorted,
        color="tab:blue",
        s=24,
        label="Shunt-region data",
    )
    ax_shunt_zoom.plot(
        shunt_voltage_sorted,
        shunt_current_fit,
        color="black",
        lw=1.8,
        label="Shunt linear fit",
    )

    v_pad_shunt = max(0.005, 0.08 * (np.max(shunt_voltage_sorted) - np.min(shunt_voltage_sorted)))
    i_pad_shunt = max(1e-8, 0.12 * (np.max(shunt_current_sorted) - np.min(shunt_current_sorted)))
    ax_shunt_zoom.set_xlim(np.min(shunt_voltage_sorted) - v_pad_shunt, np.max(shunt_voltage_sorted) + v_pad_shunt)
    ax_shunt_zoom.set_ylim(np.min(shunt_current_sorted) - i_pad_shunt, np.max(shunt_current_sorted) + i_pad_shunt)
    ax_shunt_zoom.set_xlabel("Voltage (V)")
    ax_shunt_zoom.set_ylabel("Current (A)")
    # ax_shunt_zoom.set_title("Shunt Fit Zoom")
    ax_shunt_zoom.grid(True, alpha=0.3)
    ax_shunt_zoom.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def load_jv_csv(path):
    """
    Load a JV CSV with metadata rows and a final data table:
    Voltage (V),Current (A)
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    header_idx = None
    for idx, row in enumerate(rows):
        if len(row) >= 2 and row[0].strip() == "Voltage (V)" and row[1].strip() == "Current (A)":
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError(f"Could not find Voltage/Current header in {path}.")

    data = []
    for row in rows[header_idx + 1 :]:
        if len(row) < 2:
            continue
        left = row[0].strip()
        right = row[1].strip()
        if not left or not right:
            continue
        try:
            data.append((float(left), float(right)))
        except ValueError:
            continue

    if not data:
        raise ValueError(f"No numeric JV rows found in {path}.")

    array = np.asarray(data, dtype=float)
    voltage = array[:, 0]
    current = array[:, 1]
    return voltage, current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract shunt and series resistance from dark JV CSV.")
    parser.add_argument("dark_csv", help="Path to dark JV CSV file")
    parser.add_argument("--light_csv", help="Optional path to light JV CSV file", default=None)
    parser.add_argument(
        "--n_ideality",
        type=float,
        default=DEFAULT_N_IDEALITY,
        help=f"Ideality factor n (default: {DEFAULT_N_IDEALITY})",
    )
    args = parser.parse_args()

    dark_iv = load_jv_csv(args.dark_csv)
    series_fit = _extract_series(dark_iv, n_ideality=args.n_ideality)
    shunt_fit = _extract_shunt(dark_iv)
    saturation_fit = _extract_saturation(
        dark_iv,
        series_fit["R_series_ohm"],
        shunt_fit["R_shunt_ohm"],
        n_ideality=args.n_ideality,
    )
    result = extract(dark_iv, n_ideality=args.n_ideality)
    plot_path = Path(args.dark_csv).with_name(Path(args.dark_csv).stem + "_fit.png")
    plot_dark_jv(
        dark_iv,
        shunt_fit,
        series_fit,
        saturation_fit,
        plot_path,
        n_ideality=args.n_ideality,
    )

    print(f"n_ideality: {result['n_ideality']:.6f}")
    print(f"R_shunt (ohm):  {result['R_shunt_ohm']:.6f}")
    print(f"R_series (ohm): {result['R_series_ohm']:.6f}")
    print(f"Saturation inverse slope (V): {result['saturation_slope_V']:.6f}")
    print(f"Saturation inverse slope / V_T: {result['saturation_slope_over_VT']:.6f}")
    print(
        "Points used -> "
        f"shunt: {result['shunt_points_used']}, "
        f"series: {result['series_points_used']}, "
        f"saturation: {result['saturation_points_used']}"
    )
    print(f"Saved plot: {plot_path}")

    if args.light_csv is not None:
        light_iv = load_jv_csv(args.light_csv)
        power_fit = _extract_power(light_iv)
        power_plot_path = Path(args.light_csv).with_name(Path(args.light_csv).stem + "_power.png")
        plot_light_power(light_iv, power_fit, power_plot_path)
        print(f"Voc (V): {power_fit['V_oc_V']:.6f}")
        print(f"Isc (A): {power_fit['I_sc_A']:.6e}")
        print(f"Pmax (W): {power_fit['P_max_W']:.6e}")
        print(f"FF: {power_fit['FF']:.6f}")
        print(f"Efficiency: {power_fit['efficiency']:.6%}")
        print(f"Saved power plot: {power_plot_path}")