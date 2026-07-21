"""Export SCM fits (treated + placebo) from pickle to long-format CSVs.

Reads output/scm_fits.pkl and output/placebo_fits.pkl and writes three
tables into ../data_release/scm_results/:

  scm_counterfactuals.csv       — treated: monthly actual vs synthetic series
  scm_donor_weights.csv         — treated: non-zero donor weights per place
  placebo_counterfactuals.csv   — placebo: monthly actual vs synthetic series

The pickle files are Python-specific; these CSVs let non-Python users
reproduce the paper's per-event trajectories, donor compositions, and
placebo distributions from portable, tabular data.

Run from the code/ directory:
    python export_data_release.py
"""

from pathlib import Path
import pickle

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
FITS_PATH = CODE_DIR / "output" / "scm_fits.pkl"
PLACEBO_PATH = CODE_DIR / "output" / "placebo_fits.pkl"
OUT_DIR = CODE_DIR.parent / "data_release" / "scm_results"


def counterfactuals_long(fit_dict, key_cols):
    """Turn a {label: fit} dict into a long-format DataFrame.

    fit_dict values must have `actual`, `actual_ma`, `synthetic`,
    `synthetic_ma` Series indexed by date, plus a `pre_end` Timestamp.
    key_cols maps label -> dict of identifier columns prepended to each row.
    """
    rows = []
    for label, fit in fit_dict.items():
        ident = key_cols[label]
        idx = fit["synthetic"].index
        df = pd.DataFrame({
            "date": idx,
            "actual": fit["actual"].reindex(idx),
            "actual_ma12": fit["actual_ma"].reindex(idx),
            "synthetic": fit["synthetic"].values,
            "synthetic_ma12": fit["synthetic_ma"].values,
        })
        df["pre_end"] = fit["pre_end"]
        for col, val in ident.items():
            df.insert(0, col, val)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def donor_weights_long(fit_dict, key_cols, min_weight=1e-8):
    """Emit one row per (treated place, donor) with weight > min_weight."""
    rows = []
    for label, fit in fit_dict.items():
        ident = key_cols[label]
        w = fit["weights"]
        for donor_id, donor_name, weight in zip(fit["donor_ids"], fit["donor_names"], w):
            if weight <= min_weight:
                continue
            row = {**ident, "donor_id": donor_id, "donor_name": donor_name,
                   "weight": float(weight)}
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(FITS_PATH, "rb") as f:
        fits = pickle.load(f)
    with open(PLACEBO_PATH, "rb") as f:
        placebo = pickle.load(f)

    treated_keys = {name: {"place_name": name} for name in fits}
    cf_treated = counterfactuals_long(fits, treated_keys)
    dw_treated = donor_weights_long(fits, treated_keys)

    placebo_results = placebo["placebo_results"]
    placebo_inner = {k: v["result"] for k, v in placebo_results.items()}
    placebo_keys = {
        k: {
            "state_fips": k[0],
            "place_id": k[1],
            "place_name": v["place_name"],
            "reference_date": v["treatment_date"],
        }
        for k, v in placebo_results.items()
    }
    cf_placebo = counterfactuals_long(placebo_inner, placebo_keys)

    cf_treated.to_csv(OUT_DIR / "scm_counterfactuals.csv", index=False)
    dw_treated.to_csv(OUT_DIR / "scm_donor_weights.csv", index=False)
    cf_placebo.to_csv(OUT_DIR / "placebo_counterfactuals.csv", index=False)

    print(f"Wrote {len(cf_treated):>7d} rows -> scm_counterfactuals.csv "
          f"({cf_treated['place_name'].nunique()} treated places)")
    print(f"Wrote {len(dw_treated):>7d} rows -> scm_donor_weights.csv "
          f"({dw_treated['place_name'].nunique()} treated places, weight > 1e-8)")
    print(f"Wrote {len(cf_placebo):>7d} rows -> placebo_counterfactuals.csv "
          f"({cf_placebo['place_id'].nunique()} placebo places)")


if __name__ == "__main__":
    main()
