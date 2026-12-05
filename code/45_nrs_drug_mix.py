"""Scotland's drug deaths by the drugs named at death, from National Records of Scotland's tables: Drug-related deaths in Scotland in
2024, data tables, table 3, published 2 September 2025 under the Open Government Licence v3.0. Appendix A5 compares Scotland with
the USA in WHO's file for 2019-20; these counts give the drugs behind Scotland's rate in those years. NRS counts drug misuse deaths by
year of registration, on its own definition, and a death can name several drugs, so the shares do not sum to one. NRS's fentanyls
column covers fentanyl and its analogues (its note 15).

Writes out/scotland_nrs_drugs.csv: counts and shares by year, 2017-2021, and for 2019-20 together.

  python3 code/45_nrs_drug_mix.py <out folder> <folder holding nrs_drug-related-deaths-data.xlsx>
"""
import pathlib
import sys

import pandas as pd

COLS = {"All drug misuse deaths": "all", "Heroin / morphine": "heroin_morphine", "Methadone": "methadone",
        "Any Street benzodiazepine": "street_benzodiazepine", "Fentanyls": "fentanyls"}


def main(out, folder):
    x = pd.read_excel(pathlib.Path(folder) / "nrs_drug-related-deaths-data.xlsx", sheet_name="Table_3", header=None)
    head = next(i for i in range(20) if str(x.iloc[i, 0]).strip() == "Year")
    names = [" ".join(str(v).split()) for v in x.iloc[head]]
    pick = {}
    for j, n in enumerate(names):
        for label, col in COLS.items():
            if n.startswith(label) and col not in pick.values():
                pick[j] = col
    assert sorted(pick.values()) == sorted(COLS.values()), f"table 3's columns have changed: {names}"
    t = x.iloc[head + 1:, [0] + list(pick)].copy()
    t.columns = ["year"] + list(pick.values())
    t = t[pd.to_numeric(t.year, errors="coerce").between(2017, 2021)].apply(pd.to_numeric).astype(int)
    assert len(t) == 5, "table 3 should hold 2017 to 2021"
    rows = [{"years": str(r["year"]), **{c: int(r[c]) for c in COLS.values()}} for _, r in t.iterrows()]
    both = t[t.year.isin([2019, 2020])]
    rows.append({"years": "2019-20", **{c: int(both[c].sum()) for c in COLS.values()}})
    r = pd.DataFrame(rows)
    for c in list(COLS.values())[1:]:
        r[f"share_{c}"] = r[c] / r["all"]
    r.to_csv(pathlib.Path(out) / "scotland_nrs_drugs.csv", index=False, float_format="%.4f")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
