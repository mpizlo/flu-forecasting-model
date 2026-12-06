"""Discrete-time non-Markovian SIR point process model estimated via EM.

Supports offline structural parameter estimation across historical seasons
and fast 1D online intercept adaptation with L2 shrinkage for short-window forecasting.
"""

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import patsy
from scipy import optimize, stats


def build_survival_kernel(recovery_dist, max_lag_days: int, dt: float = 1.0) -> np.ndarray:
    """Compute discrete survival kernel G[tau] = P(U > (tau - 0.5) * dt)."""
    lags = (np.arange(1, max_lag_days + 1) - 0.5) * dt
    if hasattr(recovery_dist, "sf"):
        kernel = np.asarray(recovery_dist.sf(lags), dtype=float)
    elif callable(recovery_dist):
        kernel = np.asarray(recovery_dist(lags), dtype=float)
    else:
        raise TypeError("`recovery_dist` must provide `.sf()` or be callable.")
    return np.clip(kernel, 0.0, 1.0)


def build_design_matrix(formula: str, data_dict: dict) -> tuple[np.ndarray, list[str], patsy.DesignInfo]:
    """Build daily design matrix X_daily from a Patsy formula."""
    design_matrix = patsy.dmatrix(formula, data=data_dict, return_type="dataframe")
    return np.asarray(design_matrix, dtype=float), list(design_matrix.columns), design_matrix.design_info


def make_daily_covariates(is_ferie_weekly: np.ndarray, is_xmas_weekly: np.ndarray) -> dict[str, np.ndarray]:
    """Expand weekly calendar indicators (school holidays, Christmas) to daily resolution."""
    return {
        "is_ferie": np.repeat(np.asarray(is_ferie_weekly, dtype=float), 7),
        "is_xmas": np.repeat(np.asarray(is_xmas_weekly, dtype=float), 7),
    }


def reconstruct_daily_states(
    weekly_infections: np.ndarray,
    S0: float,
    I0: float,
    survival_kernel: np.ndarray,
    daily_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """E-step: reconstruct daily latent infections Z_d, susceptible pool S_d, and effective infectious pool I_eff_d."""
    weekly_infections = np.asarray(weekly_infections, dtype=float)
    n_weeks = len(weekly_infections)
    n_days = n_weeks * 7

    if daily_weights is None:
        Z_daily = np.repeat(weekly_infections / 7.0, 7)
    else:
        w_mat = np.asarray(daily_weights, dtype=float).reshape(n_weeks, 7)
        w_sum = np.sum(w_mat, axis=1, keepdims=True)
        w_norm = np.where(w_sum > 0.0, w_mat / w_sum, 1.0 / 7.0)
        Z_daily = (weekly_infections[:, None] * w_norm).ravel()

    cum_inf_before = np.concatenate([[0.0], np.cumsum(Z_daily[:-1])])
    S_daily = np.maximum(S0 - cum_inf_before, 0.0)

    I_eff_daily = np.zeros(n_days, dtype=float)
    max_lag = len(survival_kernel)
    for d in range(n_days):
        init_contrib = I0 * survival_kernel[d] if d < max_lag else 0.0
        max_tau = min(d, max_lag)
        past_contrib = (
            np.dot(Z_daily[d - max_tau : d][::-1], survival_kernel[:max_tau]) if max_tau > 0 else 0.0
        )
        I_eff_daily[d] = init_contrib + past_contrib

    return Z_daily, S_daily, I_eff_daily


def _neg_loglik_and_grad(
    theta_vec: np.ndarray,
    X_daily: np.ndarray,
    weekly_infections: np.ndarray,
    S_daily: np.ndarray,
    I_eff_daily: np.ndarray,
    N: float,
    beta_link_fn: Callable | None = None,
    l2_penalty: float = 1e-4,
) -> tuple[float, np.ndarray]:
    """M-step objective: negative weekly Poisson log-likelihood and analytical gradient."""
    n_weeks = len(weekly_infections)

    if beta_link_fn is None:
        eta = np.clip(X_daily @ theta_vec, -20.0, 10.0)
        beta_daily = np.exp(eta)

        hazard_daily = (beta_daily / N) * I_eff_daily
        p_inf_daily = 1.0 - np.exp(-hazard_daily)
        m_daily = S_daily * p_inf_daily

        mu_weekly = np.maximum(m_daily.reshape(n_weeks, 7).sum(axis=1), 1e-12)
        ll = np.sum(weekly_infections * np.log(mu_weekly) - mu_weekly)
        reg = 0.5 * l2_penalty * np.sum(theta_vec[1:] ** 2)
        neg_ll = -(ll - reg)

        week_resid = (weekly_infections / mu_weekly) - 1.0
        daily_resid = np.repeat(week_resid, 7)
        dm_deta = (S_daily - m_daily) * hazard_daily

        grad_ll = X_daily.T @ (daily_resid * dm_deta)
        grad_reg = np.concatenate([[0.0], l2_penalty * theta_vec[1:]])
        return float(neg_ll), -(grad_ll - grad_reg)

    def eval_nll(th: np.ndarray) -> float:
        beta_d = np.maximum(beta_link_fn(X_daily, th), 1e-12)
        hazard = (beta_d / N) * I_eff_daily
        m_d = S_daily * (1.0 - np.exp(-hazard))
        mu_w = np.maximum(m_d.reshape(n_weeks, 7).sum(axis=1), 1e-12)
        ll_val = np.sum(weekly_infections * np.log(mu_w) - mu_w)
        reg_val = 0.5 * l2_penalty * np.sum(th[1:] ** 2)
        return float(-(ll_val - reg_val))

    neg_ll = eval_nll(theta_vec)
    eps = 1e-6
    neg_grad = np.zeros_like(theta_vec)
    for j in range(len(theta_vec)):
        th_plus, th_minus = theta_vec.copy(), theta_vec.copy()
        th_plus[j] += eps
        th_minus[j] -= eps
        neg_grad[j] = (eval_nll(th_plus) - eval_nll(th_minus)) / (2.0 * eps)
    return neg_ll, neg_grad


def fit_sir_point_process(
    weekly_infections: np.ndarray,
    daily_covariates: dict,
    beta_formula: str,
    S0: float,
    I0: float,
    R0: float = 0.0,
    recovery_dist=None,
    beta_link_fn: Callable | None = None,
    init_theta: dict | list | np.ndarray | None = None,
    n_em_iters: int = 10,
    l2_penalty: float = 1e-2,
    tol: float = 1e-6,
) -> dict:
    """Fit the weekly-aggregated non-Markovian SIR point process via EM."""
    if recovery_dist is None:
        recovery_dist = stats.gamma(a=5.0, scale=1.1)

    weekly_infections = np.asarray(weekly_infections, dtype=float)
    n_weeks = len(weekly_infections)
    n_days = n_weeks * 7
    N = float(S0 + I0 + R0)

    X_daily, param_names, design_info = build_design_matrix(beta_formula, daily_covariates)
    p = len(param_names)
    survival_kernel = build_survival_kernel(recovery_dist, max_lag_days=max(n_days + 120, 200))

    if init_theta is None:
        theta_vec = np.zeros(p, dtype=float)
        if "Intercept" in param_names:
            theta_vec[param_names.index("Intercept")] = np.log(0.25)
    elif isinstance(init_theta, dict):
        theta_vec = np.array([init_theta.get(name, 0.0) for name in param_names], dtype=float)
    else:
        theta_vec = np.asarray(init_theta, dtype=float).copy()

    Z_daily, S_daily, I_eff_daily = reconstruct_daily_states(
        weekly_infections, S0, I0, survival_kernel, daily_weights=None
    )

    opt_res = None
    for _ in range(n_em_iters):
        theta_prev = theta_vec.copy()
        opt_res = optimize.minimize(
            fun=_neg_loglik_and_grad,
            x0=theta_vec,
            args=(X_daily, weekly_infections, S_daily, I_eff_daily, N, beta_link_fn, l2_penalty),
            method="BFGS",
            jac=True,
        )
        theta_vec = opt_res.x

        daily_beta_curr = (
            np.exp(np.clip(X_daily @ theta_vec, -20.0, 10.0))
            if beta_link_fn is None
            else np.maximum(beta_link_fn(X_daily, theta_vec), 1e-12)
        )
        m_daily = S_daily * (1.0 - np.exp(-(daily_beta_curr / N) * I_eff_daily))
        daily_weights = np.where(m_daily > 1e-12, m_daily, 1.0)

        Z_daily, S_daily, I_eff_daily = reconstruct_daily_states(
            weekly_infections, S0, I0, survival_kernel, daily_weights=daily_weights
        )
        if np.max(np.abs(theta_vec - theta_prev)) < tol:
            break

    cov_theta = np.asarray(opt_res.hess_inv, dtype=float)
    se_vec = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
    final_nll, _ = _neg_loglik_and_grad(
        theta_vec, X_daily, weekly_infections, S_daily, I_eff_daily, N, beta_link_fn, l2_penalty=0.0
    )

    return {
        "theta": dict(zip(param_names, theta_vec)),
        "theta_se": dict(zip(param_names, se_vec)),
        "param_names": param_names,
        "theta_vec": theta_vec,
        "cov_theta": cov_theta,
        "beta_formula": beta_formula,
        "design_info": design_info,
        "beta_link_fn": beta_link_fn,
        "N": N,
        "S0": float(S0),
        "I0": float(I0),
        "R0": float(R0),
        "recovery_dist": recovery_dist,
        "survival_kernel": survival_kernel,
        "Z_daily": Z_daily,
        "S_daily": S_daily,
        "I_eff_daily": I_eff_daily,
        "log_likelihood": -final_nll,
    }


def predict_sir_weekly(model: dict, future_covariates: dict) -> dict:
    """Deterministic forward forecast of weekly infections from a fitted SIR model."""
    X_future = np.asarray(
        patsy.build_design_matrices([model["design_info"]], future_covariates)[0], dtype=float
    )
    n_future_days = X_future.shape[0]
    n_future_weeks = n_future_days // 7

    N = model["N"]
    I0 = model["I0"]
    survival_kernel = model["survival_kernel"]
    max_lag = len(survival_kernel)
    beta_link_fn = model["beta_link_fn"]
    Z_hist = model["Z_daily"]
    n_hist_days = len(Z_hist)
    S_curr = max(float(model["S_daily"][-1] - Z_hist[-1]), 0.0)

    beta_future = (
        np.exp(np.clip(X_future @ model["theta_vec"], -20.0, 10.0))
        if beta_link_fn is None
        else np.maximum(beta_link_fn(X_future, model["theta_vec"]), 1e-12)
    )

    Z_all = np.concatenate([Z_hist, np.zeros(n_future_days)])
    Z_future = np.zeros(n_future_days)

    for h in range(n_future_days):
        d = n_hist_days + h
        init_contrib = I0 * survival_kernel[d] if d < max_lag else 0.0
        max_tau = min(d, max_lag)
        past_Z = Z_all[d - max_tau : d][::-1]
        I_eff = init_contrib + np.dot(past_Z, survival_kernel[:max_tau])

        expected_Z = S_curr * (1.0 - np.exp(-(beta_future[h] / N) * I_eff))
        Z_future[h] = expected_Z
        Z_all[d] = expected_Z
        S_curr = max(S_curr - expected_Z, 0.0)

    return {
        "expected_weekly_infections": Z_future.reshape(n_future_weeks, 7).sum(axis=1),
        "future_daily_beta": beta_future,
    }


def fit_sir_offline(
    seasons_list: list[dict],
    S0_eff: float = 8000.0,
    recovery_dist=None,
    l2_penalty: float = 1e-2,
) -> dict:
    """Offline stage: estimate average structural parameters (Intercept, is_ferie, is_xmas) across historical seasons."""
    if recovery_dist is None:
        recovery_dist = stats.gamma(a=5.0, scale=1.1)

    mean_inf_days = float(recovery_dist.mean())
    formula = "1 + is_ferie + is_xmas"
    N = 100_000.0

    thetas = []
    for s in seasons_list:
        y = np.asarray(s["weekly_infections"], dtype=float)
        I0 = max(float(y[0]) * (mean_inf_days / 7.0), 0.5)
        R0 = max(N - S0_eff - I0, 0.0)
        covs = make_daily_covariates(s["is_ferie"], s["is_xmas"])

        m = fit_sir_point_process(
            weekly_infections=y,
            daily_covariates=covs,
            beta_formula=formula,
            S0=S0_eff,
            I0=I0,
            R0=R0,
            recovery_dist=recovery_dist,
            n_em_iters=10,
            l2_penalty=l2_penalty,
        )
        thetas.append(m["theta"])

    avg_theta = {
        k: float(np.mean([th[k] for th in thetas]))
        for k in ["Intercept", "is_ferie", "is_xmas"]
    }
    return {
        "theta_hist": avg_theta,
        "beta_formula": formula,
        "S0_eff": float(S0_eff),
        "N": N,
        "recovery_dist": recovery_dist,
    }


def predict_sir_online(
    offline_artifacts: dict,
    dec_weekly_infections: np.ndarray,
    dec_is_ferie: np.ndarray,
    dec_is_xmas: np.ndarray,
    future_is_ferie: np.ndarray,
    future_is_xmas: np.ndarray,
    l2_intercept: float = 1000.0,
    n_em_iters: int = 4,
) -> dict:
    """Online stage: freeze calendar effects and adapt 1D intercept on 4 December weeks with L2 shrinkage."""
    th_hist = offline_artifacts["theta_hist"]
    S0_eff = offline_artifacts["S0_eff"]
    N = offline_artifacts["N"]
    recovery_dist = offline_artifacts["recovery_dist"]
    formula = offline_artifacts["beta_formula"]

    y_dec = np.asarray(dec_weekly_infections, dtype=float)
    I0 = max(float(y_dec[0]) * (float(recovery_dist.mean()) / 7.0), 0.5)

    X_dec, _, design_info = build_design_matrix(formula, make_daily_covariates(dec_is_ferie, dec_is_xmas))
    survival_kernel = build_survival_kernel(
        recovery_dist, max_lag_days=(len(y_dec) + len(future_is_ferie)) * 7 + 60
    )

    Z_daily, S_daily, I_eff_daily = reconstruct_daily_states(
        y_dec, S0=S0_eff, I0=I0, survival_kernel=survival_kernel, daily_weights=None
    )

    intercept_hist = th_hist["Intercept"]
    fixed_effects = np.array([0.0, th_hist["is_ferie"], th_hist["is_xmas"]], dtype=float)
    intercept_curr = intercept_hist

    def obj_1d(intercept_val: float) -> float:
        th_vec = fixed_effects.copy()
        th_vec[0] = intercept_val
        nll, _ = _neg_loglik_and_grad(th_vec, X_dec, y_dec, S_daily, I_eff_daily, N=N, l2_penalty=0.0)
        return float(nll + 0.5 * l2_intercept * ((intercept_val - intercept_hist) ** 2))

    for _ in range(n_em_iters):
        res = optimize.minimize_scalar(
            obj_1d, bounds=(intercept_hist - 1.5, intercept_hist + 1.5), method="bounded"
        )
        intercept_curr = float(res.x)
        th_curr = fixed_effects.copy()
        th_curr[0] = intercept_curr
        beta_d = np.exp(np.clip(X_dec @ th_curr, -20.0, 10.0))
        m_daily = S_daily * (1.0 - np.exp(-(beta_d / N) * I_eff_daily))
        weights = np.where(m_daily > 1e-12, m_daily, 1.0)
        Z_daily, S_daily, I_eff_daily = reconstruct_daily_states(
            y_dec, S0=S0_eff, I0=I0, survival_kernel=survival_kernel, daily_weights=weights
        )

    th_final = fixed_effects.copy()
    th_final[0] = intercept_curr
    model_online = {
        "theta_vec": th_final,
        "design_info": design_info,
        "beta_link_fn": None,
        "N": N,
        "I0": I0,
        "survival_kernel": survival_kernel,
        "Z_daily": Z_daily,
        "S_daily": S_daily,
    }

    forecast = predict_sir_weekly(model_online, make_daily_covariates(future_is_ferie, future_is_xmas))
    return {
        "sir_pred": forecast["expected_weekly_infections"][-5:],
        "all_future_pred": forecast["expected_weekly_infections"],
        "intercept": intercept_curr,
    }


def generate_oof_sir_predictions(data_dir: Path) -> pd.DataFrame:
    """Generate leak-free Leave-One-Year-Out (LOYO) out-of-fold SIR predictions for 2025 & 2026."""
    df = pd.read_csv(data_dir / "infected_full.csv").sort_values(["region", "year", "week"])
    train_feat = pd.read_csv(data_dir / "train_features.csv")

    ferie_map = train_feat[["year", "region", "target_week", "is_ferie"]].rename(
        columns={"target_week": "week"}
    )
    df = df.merge(ferie_map, on=["year", "region", "week"], how="left")
    df["is_ferie"] = df["is_ferie"].fillna(0.0).astype(float)
    df["is_xmas"] = (df["week"] == 52).astype(float)
    df["season"] = np.where(df["week"] >= 49, df["year"] + 1, df["year"])
    seasons_df = df[(df["week"] >= 49) | (df["week"] <= 12)]

    rows = []
    for val_year in [2025, 2026]:
        tr_year = 2026 if val_year == 2025 else 2025
        train_seasons = [
            {
                "weekly_infections": g["cases_per_100k"].to_numpy(float),
                "is_ferie": g["is_ferie"].to_numpy(float),
                "is_xmas": g["is_xmas"].to_numpy(float),
            }
            for (yr, _), g in seasons_df.groupby(["season", "region"])
            if yr == tr_year and len(g) >= 11
        ]
        artifacts = fit_sir_offline(train_seasons, S0_eff=8000.0)

        for reg, g in seasons_df[seasons_df["season"] == val_year].groupby("region"):
            dec = g[g["week"] >= 49]
            fut = g[g["week"].between(1, 7)]
            if len(dec) != 4 or len(fut) != 7:
                continue

            out = predict_sir_online(
                artifacts,
                dec["cases_per_100k"].to_numpy(float),
                dec["is_ferie"].to_numpy(float),
                dec["is_xmas"].to_numpy(float),
                fut["is_ferie"].to_numpy(float),
                fut["is_xmas"].to_numpy(float),
                l2_intercept=1000.0,
            )
            for w, p in zip(range(3, 8), out["sir_pred"]):
                rows.append({
                    "year": val_year,
                    "region": reg,
                    "target_week": w,
                    "sir_pred": float(p),
                    "log_sir": float(np.log1p(max(p, 0.0))),
                    "sir_intercept": float(out["intercept"]),
                })

    sir_preds_df = pd.DataFrame(rows)
    out_path = data_dir / "sir_preds.csv"
    sir_preds_df.to_csv(out_path, index=False)
    print(f"Saved OOF SIR predictions to {out_path}: shape={sir_preds_df.shape}")
    return sir_preds_df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    generate_oof_sir_predictions(project_root / "Data")