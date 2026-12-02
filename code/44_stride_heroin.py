"""Heroin markets before fentanyl, from DEA's STRIDE exhibit records, 1981-2007, as deposited with Galenianos and Gavazza (2017),
openICPSR 113059 V2 (data CC BY 4.0, American Economic Association). Set after the paper's results were seen; every variant fitted is
written out. The records are read from the deposit's raw files; nothing is changed in them, and only aggregates are written.

  A  The origin codes. Heroin exhibits carry a signature code for their source region. The deposit has no legend, so the codes are
     read against DEA's Domestic Monitor Program reports, which name each origin in words: by city and year, the share of DMP
     exhibits (drug code 9DMP.000) in each code family is set beside the reports' share for each origin. SA is read as South
     America, HM* as Mexico, HW* as Southwest Asia and HE* as Southeast Asia; HUN and INS, and the reports' unknown and inconclusive
     rows, are left out as unclassified.
  B  The heroin market before fentanyl. By state, the share of origin-coded heroin exhibits of South American origin in 2000-07, and
     heroin's price per pure gram and purity in DEA purchases, each against its year's national median. Questions: does the South
     American share match the paper's white-powder coding; does dispensing in 2009-11 relate to the market of 2000-07; does that
     market predict the synthetic-opioid rate in the three years after arrival, with dispensing and arrival held; does it predict
     heroin deaths before arrival.
  C  The 2005-07 fentanyl-in-heroin episode. Fentanyl (DEA code 9801) as a secondary drug in exhibits, by year and state, and the
     states it reached against dispensing, the white-powder coding and the paper's arrival date.

Writes out/stride_codes.csv, out/stride_market.csv and out/stride_fentanyl.csv.

  python3 code/44_stride_heroin.py <out> <galenianos_gavazza_2017_stride date folder> <folder holding dmp_city_origin.tsv>
      <wonder_state_year_t404 date folder> <wonder_state_year_t401_t402 date folder>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, spearmanr

HERE = pathlib.Path(__file__).resolve().parent
COLS = ["date", "city", "state", "country", "offcode", "offname", "agency", "methacq", "monflag", "strideid", "drugcat", "drugcode",
        "drug", "signature", "num_pkgs", "amount", "unit", "tcost", "potency", "potency_code", "lab_num", "inv_num", "date_analysed",
        "sdrugcat", "sdrugcode"]
HEROIN = {"9200.000", "9200.005", "9DMP.000", "9HSS.000"}  # heroin base, heroin HCl, DMP and signature program, as the authors keep
FAMILIES = ("SA", "MEX", "SWA", "SEA")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_stride(folder):
    """Every record of files 1.txt to 10.txt: 25 named fields, then the further secondary drugs joined."""
    rows = []
    for i in range(1, 11):
        with open(pathlib.Path(folder) / "20150540_data" / "STRIDE" / f"{i}.txt", encoding="latin-1") as f:
            for line in f:
                v = [x.strip() for x in line.rstrip("\r\n").split("~")]
                v += [""] * (25 - len(v))
                rows.append(v[:25] + [" ".join(x for x in v[25:] if x)])
    d = pd.DataFrame(rows, columns=COLS + ["secondary"]).replace("", np.nan)
    d["state"] = d.state.replace({"NB": "NE"})
    d["year"] = pd.to_numeric(d.date.str[:4], errors="coerce")
    d["heroin"] = d.drugcode.isin(HEROIN)
    return d


def family(code):
    if pd.isna(code) or code in ("HUN", "INS"):
        return None
    return "SA" if code == "SA" else {"HM": "MEX", "HW": "SWA", "HE": "SEA"}.get(code[:2])


def codes(d, dmp_tsv):
    x = d[d.drugcode.eq("9DMP.000")].assign(fam=lambda t: t.signature.map(family), cityk=lambda t: t.city.str.upper())
    s = x.dropna(subset=["fam"]).groupby(["year", "cityk", "fam"]).size().unstack(fill_value=0)
    r = pd.read_csv(dmp_tsv, sep="\t", comment="#", dtype=str)
    r = r[r.year.notna() & r.city.notna() & ~r.city.fillna("").str.startswith("[")].copy()
    r["year"], r["n"] = pd.to_numeric(r.year, errors="coerce"), pd.to_numeric(r.n_samples, errors="coerce")

    def rfam(o):
        o = str(o).lower()
        if any(k in o for k in ("inconclusive", "unkn", "unknown")) or o.startswith("all"):
            return None
        if o.startswith("south american") or o.startswith("sa "):
            return "SA"
        return "MEX" if "mex" in o else "SWA" if "southwest" in o else "SEA" if "southeast" in o else None

    r["fam"], r["cityk"] = r.origin.map(rfam), r.city.str.strip().str.upper()
    r = r.dropna(subset=["fam", "n"]).drop_duplicates(["year", "cityk", "origin"])
    rep = r.groupby(["year", "cityk", "fam"]).n.sum().unstack(fill_value=0)
    b = s.join(rep, lsuffix="_s", rsuffix="_r", how="inner")
    for f in FAMILIES:
        for side in ("_s", "_r"):
            b[f + side] = b.get(f + side, 0)
    b["tot_s"], b["tot_r"] = b[[f + "_s" for f in FAMILIES]].sum(axis=1), b[[f + "_r" for f in FAMILIES]].sum(axis=1)
    b = b[(b.tot_s >= 5) & (b.tot_r >= 5)]
    out = []
    for f in FAMILIES:
        a = b[f + "_s"] / b.tot_s
        row = dict(family=f, city_years=len(b), years=" ".join(str(int(y)) for y in sorted(b.index.get_level_values(0).unique())),
                   exhibits_stride=int(b.tot_s.sum()), exhibits_reports=int(b.tot_r.sum()), share_stride=b[f + "_s"].sum() / b.tot_s.sum(),
                   share_reports=b[f + "_r"].sum() / b.tot_r.sum(), mean_gap=float(np.mean(np.abs(a - b[f + "_r"] / b.tot_r))))
        for g in FAMILIES:
            row[f"rho_{g}"] = spearmanr(a, b[g + "_r"] / b.tot_r)[0]
        out.append(row)
    dmp_coded = int(x.signature.notna().sum())
    t = pd.DataFrame(out).assign(dmp_exhibits=len(x), dmp_coded=dmp_coded)
    return t


def market(d, s, her):
    h = d[d.heroin & d.country.isna() & d.year.between(2000, 2007) & d.state.isin(s.state)]
    cls = h[h.signature.notna() & ~h.signature.isin(["HUN", "INS"])]
    og = pd.DataFrame({"classified": cls.groupby("state").size(), "sa_share": cls.groupby("state").signature.apply(lambda v: v.eq("SA").mean())})
    p = h[h.methacq.eq("P") & h.unit.eq("GMS") & ~h.agency.eq("SP")].copy()
    p["g"], p["cost"], p["pur"] = (pd.to_numeric(p[c], errors="coerce") for c in ("amount", "tcost", "potency"))
    p = p[(p.g >= 0.01) & (p.g <= 1000) & (p.cost > 0) & (p.pur > 0) & (p.pur <= 100)]
    p["ppg"] = p.cost / (p.g * p.pur / 100)
    p = p[(p.ppg >= 1) & (p.ppg <= 100000)]
    p["lp_rel"] = np.log(p.ppg) - np.log(p.ppg).groupby(p.year).transform("median")
    p["pur_rel"] = p.pur - p.groupby("year").pur.transform("median")
    pg = p.groupby("state").agg(purchases=("lp_rel", "size"), lp_rel=("lp_rel", "median"), pur_rel=("pur_rel", "median"))
    m = s.reset_index().merge(og, left_on="state", right_index=True, how="left").merge(pg, left_on="state", right_index=True, how="left")
    m.loc[m.classified.fillna(0) < 10, "sa_share"] = np.nan
    m.loc[m.purchases.fillna(0) < 20, ["lp_rel", "pur_rel"]] = np.nan
    m["lher_pre"] = np.log(her)
    res = [dict(question="coverage", model="states with 10 or more classified exhibits; with 20 or more priced purchases", term="n",
                b=m.sa_share.notna().sum(), lo=m.lp_rel.notna().sum(), hi=np.nan, p=np.nan, n=len(m))]
    for w in (1, 0):
        res.append(dict(question="coding", model=f"median South American share, white-powder coding {w}", term="median",
                        b=m.loc[m.white == w, "sa_share"].median(), n=int(m.loc[m.white == w, "sa_share"].notna().sum())))

    def rho(a, b, q):
        k = m[[a, b]].dropna()
        r, pv = spearmanr(k[a], k[b])
        res.append(dict(question=q, model=f"Spearman {a} with {b}", term="rho", b=r, p=pv, n=len(k)))

    def ols(f, data, term, q):
        k = data.dropna(subset=[c for c in ("lrate13", "lrx", "za", "white", "sa_share", "lp_rel", "pur_rel", "lher_pre") if c in f])
        r = smf.ols(f, data=k).fit(cov_type="HC3")
        ci = r.conf_int().loc[term]
        res.append(dict(question=q, model=f, term=term, b=r.params[term], lo=ci[0], hi=ci[1], p=r.pvalues[term], n=int(r.nobs)))

    rho("sa_share", "white", "coding")
    for v in ("sa_share", "lp_rel", "pur_rel"):
        rho("lrx", v, "dispensing")
    for f, t in (("lrate13 ~ lrx + za + white", "white"), ("lrate13 ~ lrx + za + sa_share", "sa_share"),
                 ("lrate13 ~ lrx + za + sa_share", "lrx"), ("lrate13 ~ lrx + za + white + sa_share", "sa_share"),
                 ("lrate13 ~ lrx + za + lp_rel", "lp_rel"), ("lrate13 ~ lrx + za + pur_rel", "pur_rel")):
        ols(f, m, t, "after arrival")
        ols(f, m[m.state != "DC"], t, "after arrival, without DC")
    for f, t in (("lher_pre ~ sa_share", "sa_share"), ("lher_pre ~ white", "white")):
        ols(f, m, t, "heroin deaths before arrival")
    return pd.DataFrame(res)


def fentanyl(d, s):
    sec = d.sdrugcode.fillna("") + " " + d.secondary.fillna("")
    f = d[sec.str.contains(r"\b9801", regex=True)]
    res = [dict(question="records", model="exhibits with fentanyl as a secondary drug", value=len(f),
                note="by year: " + ", ".join(f"{int(k)} {v}" for k, v in f.year.value_counts().sort_index().items()))]
    res.append(dict(question="records", model="share whose primary drug is heroin", value=f.drugcat.isin(["610", "904", "905"]).mean()))
    m = s.reset_index()
    for label, yrs in (("2005-07", (2005, 2007)), ("2006", (2006, 2006))):
        e = f[f.year.between(*yrs) & f.country.isna()]
        reached = sorted(set(e.state) & set(m.state))
        k = m.state.isin(reached)
        res.append(dict(question=label, model="states reached", value=len(reached), note=" ".join(reached)))
        res.append(dict(question=label, model="of them white-powder", value=int(m.loc[k, "white"].sum()), note=f"of {int(m.white.sum())} white-powder states"))
        for v, lab in (("rx", "dispensing 2009-11 per 100"), ("arrival", "arrival date")):
            res.append(dict(question=label, model=f"{lab}, median reached against not", value=m.loc[k, v].median(), other=m.loc[~k, v].median(),
                            p=mannwhitneyu(m.loc[k, v], m.loc[~k, v]).pvalue))
        res.append(dict(question=label, model="dispensing rank among the 49, median of the states reached", value=m.rx.rank(ascending=False)[k].median()))
        if label == "2005-07":
            r = smf.ols("lrate13 ~ lrx + za + reached", data=m.assign(reached=k.astype(int))).fit(cov_type="HC3")
            ci = r.conf_int().loc["reached"]
            res.append(dict(question=label, model="synthetic-opioid rate after arrival, dispensing and arrival held: reached", value=r.params.reached,
                            lo=ci[0], hi=ci[1], p=r.pvalues.reached))
    return pd.DataFrame(res)


def main(out, stride, dmp, d77, dnew):
    out = pathlib.Path(out)
    c39, c41 = load("c39", "39_further_checks.py"), load("c41", "41_heroin_rx_deaths.py")
    syn = c39.state_rates(d77)
    s = pd.read_csv(out / "alpert_rerun_frame.csv").set_index("st")
    s["Y"] = np.floor(s.arrival).astype(int)
    s["lrate13"] = np.log([c39.span_rate(syn, st, r.Y + 1, r.Y + 3) for st, r in s.iterrows()])
    assert abs(smf.ols("lrate13 ~ lrx + za", data=s).fit().params.lrx - 0.369) < 0.001, "the paper's main state estimate is not rebuilt"
    her = c41.read(pathlib.Path(dnew) / "wonder_t401_state_year_1999_2020.tsv", 5)
    her_pre = [c41.span(her, st, r.Y - 3, r.Y - 1)[0] for st, r in s.iterrows()]
    d = read_stride(stride)
    print(f"records {len(d)}; heroin {int(d.heroin.sum())}")
    c = codes(d, pathlib.Path(dmp) / "dmp_city_origin.tsv")
    c.to_csv(out / "stride_codes.csv", index=False)
    mk = market(d, s, np.array(her_pre))
    mk.to_csv(out / "stride_market.csv", index=False)
    fe = fentanyl(d, s)
    fe.to_csv(out / "stride_fentanyl.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(c.round(3).to_string(index=False))
        print(mk.round(3).to_string(index=False))
        print(fe.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(*sys.argv[1:])
