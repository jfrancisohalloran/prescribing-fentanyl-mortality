"""Checks asked for by an outside replication and review of version 47. Set after the paper's results were seen; every variant fitted is
written out. Only estimates are written, never a count of deaths from CDC WONDER.

  A  Countries. The interaction of prescribing with illicit supply, for narcotic poisoning, suicide and assault: without the five
     eastern European supply countries; with a post-communist term and its interaction with prescribing; weighted by population; on
     the absolute change; leaving one supply country out; by randomisation of the supply labels; and by the constant added before
     logging. The smallest p-value a two-against-13 rank test can give. The prescribing gradient in 2019-21 levels among the 51
     countries without a market, with GDP held, on the paper's outcomes and on code/29's outcomes with the F codes for drug use. The
     ranking on IQVIA's sales of every opioid analgesic, tramadol and tilidine included, from Ju and colleagues 2022.
  B  States. The estimate after arrival against the gradient before fentanyl, on the paper's outcomes and on all drug poisoning for
     both; the interval of the correlation of prescribing with arrival; deaths around the arrival year; dates moved three years
     earlier; mediation through the growth of heroin deaths; the triplicate gaps on one scale; drug deaths with no drug named.
  C  Counties. The main model without dispensing-by-window effects; on the states reached by 2017; the within-state gradient by
     window; a stacked design whose only controls are states not reached within the panel; the main, 2017 and stacked models with
     hidden counts multiply imputed, from the model alone and summing to each state's hidden deaths; the unweighted change in deaths.

Writes out/review_checks.csv.

  python3 code/46_review_checks.py <out> <1a_out> <arcos county file> <wonder_pooled date folder> <wonder_state_year_t404 date folder>
      <wonder_state_year_t401_t402 date folder> <wonder_state_year_unspecified date folder> <iqvia_published_mme date folder>
      [Alpert, Powell and Pacula's replication files, openICPSR 114713, unzipped; or out/review_checks_alpert.csv as computed from them]
"""
import importlib.util
import pathlib
import sys
from math import atanh, comb, sqrt, tanh

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, norm, spearmanr
from scipy.stats import t as tdist

HERE = pathlib.Path(__file__).resolve().parent
EAST = ["Estonia", "Latvia", "Lithuania", "Bulgaria", "Slovakia"]  # the supply countries of eastern Europe
POSTCOM = set(EAST) | {"Czechia", "Hungary", "Poland", "Romania", "Slovenia", "Croatia", "Serbia", "North Macedonia",
                       "Republic of Moldova", "Georgia", "Kyrgyzstan", "Uzbekistan"}
T = "lrx_pre:anyill"
RES = []


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add(part, check, sample, term="", b=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=np.nan, note=""):
    RES.append(dict(part=part, check=check, sample=sample, term=term, b=b, lo=lo, hi=hi, p=p, n=n, note=note))


def ols(part, check, sample, formula, data, term, cov="HC3", note="", **kw):
    r = (smf.wls(formula, data=data, **kw) if "weights" in kw else smf.ols(formula, data=data)).fit(cov_type=cov)
    ci = r.conf_int().loc[term]
    add(part, check, sample, term, r.params[term], ci[0], ci[1], r.pvalues[term], int(r.nobs), note)
    return r


# ------------------------------------------------------------------------------------------------------------------ A countries
def fcode_rates(out):
    """Window rates from code/29's WHO file, by code/06's rule (mean of the annual rates, two years at least), for narcotics with
    Selection B's F codes and all drug poisoning with the UK's F codes; the paper's narcotic rates come from the same file as a check."""
    t6 = load("t6", "06_tests.py")
    w = pd.read_csv(out / "who_drug_deaths_fcodes.csv")
    w["key"] = w.country_name.map(t6.key).replace(t6.WHO_ALIAS)
    w["Year"] = pd.to_numeric(w.Year, errors="coerce")

    def win(col, a, b):
        k = w[w.Year.between(a, b)].groupby("key")[col].agg(["mean", "count"])
        return k["mean"].where(k["count"] >= 2)

    r = pd.DataFrame({f"{s}_{y}": win(c, a, b) for s, c in (("narcchk", "narcotics_per_100k"), ("narcf", "narcotics_f_per_100k"),
                                                             ("drugf", "drug_f_per_100k"))
                      for y, a, b in (("1012", 2010, 2012), ("1921", 2019, 2021))})
    m = pd.read_csv(out / "tests_countries.csv").set_index("key")
    for y in ("1012", "1921"):
        gap = (r[f"narcchk_{y}"].reindex(m.index) - m[f"narc_{y}"]).abs().max()
        assert gap < 1e-9, (y, gap)
    return r.drop(columns=["narcchk_1012", "narcchk_1921"])


def countries(out):
    m = pd.read_csv(out / "tests_countries.csv")
    x = pd.read_csv(out / "external_countries.csv")[["country", "selfharm_chg", "assault_chg"]]
    m = m.merge(x, on="country", how="left", validate="1:1")
    m["postcom"] = m.country.isin(POSTCOM).astype(int)
    assert set(EAST) <= set(m.country[m.anyill == 1]) and int(m.anyill.sum()) == 9
    m["narc_abs"] = m.narc_1921 - m.narc_1012
    f = "{y} ~ lrx_pre * anyill + lgdp"
    for y, lab in (("narc_change", "narcotic poisoning"), ("selfharm_chg", "suicide"), ("assault_chg", "assault")):
        d = m.dropna(subset=[y])
        chk = f"interaction of log prescribing with illicit supply, change in {lab}"
        ols("A", chk, "all countries", f.format(y=y), d, T)
        ols("A", chk, "without the five eastern European supply countries", f.format(y=y), d[~d.country.isin(EAST)], T)
        ols("A", chk, "post-communist term and its interaction with prescribing added", f"{y} ~ lrx_pre * anyill + lrx_pre * postcom + lgdp", d, T)
        ols("A", chk, "without the 17 post-communist countries", f.format(y=y), d[d.postcom == 0], T)
        ols("A", chk, "weighted by population", f.format(y=y), d, T, weights=d.pop_1012)
    r0 = smf.ols(f.format(y="narc_change"), data=m).fit()
    assert abs(r0.params[T] - 0.275) < 0.001, r0.params[T]
    chk = "interaction of log prescribing with illicit supply, absolute change in narcotic poisoning per 100 000"
    ols("A", chk, "all countries", "narc_abs ~ lrx_pre * anyill + lgdp", m, T)
    ols("A", chk, "without the five eastern European supply countries", "narc_abs ~ lrx_pre * anyill + lgdp", m[~m.country.isin(EAST)], T)
    loo = {c: smf.ols(f.format(y="narc_change"), data=m[m.country != c]).fit(cov_type="HC3") for c in m.country[m.anyill == 1]}
    b = {c: r.params[T] for c, r in loo.items()}
    lows = {c: r.conf_int().loc[T, 0] for c, r in loo.items()}
    add("A", "interaction, change in narcotic poisoning, leaving one supply country out", "nine fits", "range of estimates", lo=min(b.values()),
        hi=max(b.values()), n=9, note=f"lowest without {min(b, key=b.get)}, highest without {max(b, key=b.get)}; lower limit below zero without "
        + ", ".join(sorted(c for c, v in lows.items() if v < 0)))
    # randomisation: the nine supply labels shuffled across the 60 countries
    rng = np.random.default_rng(20261204)
    y, lrx, lg, lab = (m[c].to_numpy(float) for c in ("narc_change", "lrx_pre", "lgdp", "anyill"))
    draws = np.empty(20000)
    for i in range(len(draws)):
        a = rng.permutation(lab)
        X = np.column_stack([np.ones(len(y)), lrx, a, lg, lrx * a])
        draws[i] = np.linalg.lstsq(X, y, rcond=None)[0][4]
    add("A", "interaction, change in narcotic poisoning, randomisation of the nine supply labels, 20 000 shuffles", "all countries", T,
        b=r0.params[T], p=float(np.mean(np.abs(draws) >= abs(r0.params[T]))), n=60)
    h = m.sort_values("rx_pre", ascending=False).head(15)
    na = h.country.isin(["United States of America", "Canada"])
    add("A", "level contrast among the 15 heaviest prescribers, two countries against 13: exact p, and the smallest p the design allows",
        "15 heaviest", "p", b=mannwhitneyu(h[na].narc_1921, h[~na].narc_1921, method="exact").pvalue, lo=2 / comb(15, 2), n=15,
        note="b is the paper's p, lo the smallest attainable")
    for k in (0, 0.01, 0.05, 0.1, 0.25):
        c = np.log((m.narc_1921 + k) / (m.narc_1012 + k))
        d = m.assign(c=c)
        r = smf.ols("c ~ lrx_pre * anyill + lgdp", data=d).fit(cov_type="HC3")
        hh = d.loc[h.index]
        add("A", "constant added to each rate before logging: the interaction, and the change contrast among the 15 heaviest", f"constant {k}",
            T, r.params[T], *r.conf_int().loc[T], p=mannwhitneyu(hh[hh.anyill == 1].c, hh[hh.anyill == 0].c, method="exact").pvalue, n=60,
            note="p is the exact Mann-Whitney p of the change contrast, four against 11")
    # the gradient without a market, on the paper's outcomes and on code/29's two outcomes with the F codes for drug use
    m = m.join(fcode_rates(out), on="key", validate="1:1")
    nm = m[m.anyill == 0].copy()
    for col, lab in (("narc_1921", "narcotic poisoning 2019-21"), ("narc_1012", "narcotic poisoning 2010-12"), ("drug_1921", "all drug poisoning 2019-21"),
                     ("narcf_1921", "narcotics with Selection B's F codes 2019-21"), ("narcf_1012", "narcotics with Selection B's F codes 2010-12"),
                     ("drugf_1921", "drug poisoning with the UK's F codes 2019-21"), ("drugf_1012", "drug poisoning with the UK's F codes 2010-12")):
        if nm[col].isna().any():
            raise SystemExit(f"{col}: {nm[col].isna().sum()} countries without a rate")
        rho, p = spearmanr(nm.rx_pre, nm[col])
        add("A", f"countries without a market: Spearman of prescribing with {lab}", "51 countries", "rho", rho, p=p, n=len(nm))
        nm["ly"] = np.log(nm[col] + 0.05)
        r = ols("A", f"countries without a market: log {lab} on log prescribing, GDP held", "51 countries", "ly ~ lrx_pre + lgdp", nm, "lrx_pre")
        ols("A", f"countries without a market: log {lab} on log prescribing, GDP held", "51 countries", "ly ~ lrx_pre + lgdp", nm, "lgdp")
        q25, q75 = np.percentile(nm.rx_pre, [25, 75])
        add("A", f"countries without a market: {lab}, ratio at the 75th against the 25th percentile of prescribing, GDP held", "51 countries",
            "ratio", np.exp(r.params.lrx_pre * np.log(q75 / q25)), np.exp(r.conf_int().loc["lrx_pre", 0] * np.log(q75 / q25)),
            np.exp(r.conf_int().loc["lrx_pre", 1] * np.log(q75 / q25)), n=len(nm), note=f"percentiles {q25:.0f} and {q75:.0f} S-DDD")
    top = nm.sort_values("rx_pre", ascending=False).head(13)
    add("A", "narcotic poisoning per 100 000, 2019-21: the 13 heaviest prescribers without a market, median and range; USA and Canada in the note",
        "13 countries", "rate", top.narc_1921.median(), top.narc_1921.min(), top.narc_1921.max(), n=13,
        note="; ".join(f"{c} {v:.1f}" for c, v in m[m.country.isin(['United States of America', 'Canada'])][["country", "narc_1921"]].to_numpy()))
    w = pd.read_csv(out / "who_drug_deaths_country_year.csv")
    name = next(c for c in w.columns if w[c].astype(str).str.contains("United Kingdom").any())
    uk = w[w[name].astype(str).str.fullmatch("United Kingdom") & w.Year.between(2018, 2021)]
    ncol = next(c for c in w.columns if c.lower().startswith("narc") and "per" not in c.lower())
    dcol = next(c for c in w.columns if c.lower().startswith("drug") and "per" not in c.lower())
    for r in uk.itertuples():
        add("A", "United Kingdom, WHO file: narcotic-coded deaths, all drug poisoning, and the narcotic share", str(r.Year), "deaths",
            getattr(r, ncol), getattr(r, dcol), getattr(r, ncol) / getattr(r, dcol), note="b narcotic-coded, lo all drug poisoning, hi share")
    return m


JU = {"Czech Republic": "Czechia", "Netherlands": "Netherlands (Kingdom of the)", "South Korea": "Republic of Korea", "Turkey": "Türkiye",
      "UK": "United Kingdom", "USA": "United States of America"}


def all_opioids(out, iqvia):
    """The ranking with tramadol and tilidine: Ju and colleagues' IQVIA sales of every opioid analgesic, MME per 1000 a day in 2015."""
    m = pd.read_csv(out / "tests_countries.csv")
    j = pd.read_csv(pathlib.Path(iqvia) / "ju2022_national_mme.csv")
    j["country"] = j.country.replace(JU)
    k = m.merge(j, on="country", how="inner", validate="1:1")
    assert len(k) == 44, len(k)
    paper15 = set(m.nlargest(15, "rx_pre").country)
    top = k.nlargest(15, "mme_tid_2015")
    rank = k.mme_tid_2015.rank(ascending=False).astype(int)
    out_ = sorted(paper15 - set(top.country))
    lab = "IQVIA sales of all opioid analgesics, tramadol and tilidine included, MME per 1000 a day in 2015 (Ju and colleagues)"
    add("A", f"ranking on {lab}: the paper's 15 heaviest among the 15 heaviest of the countries both cover", "44 countries", "count",
        len(paper15 & set(top.country)), n=len(k), note="in: " + ", ".join(sorted(set(top.country) - paper15)) + "; out: "
        + ", ".join(f"{c} {'not covered' if c not in set(k.country) else 'ranked ' + str(rank[k.country == c].iloc[0])}" for c in out_))
    rho, p = spearmanr(k.rx_pre, k.mme_tid_2015)
    add("A", f"ranking on {lab}: Spearman with the paper's INCB prescribing, 2000-11", "44 countries", "rho", rho, p=p, n=len(k))
    w, wo = top[top.anyill == 1], top[top.anyill == 0]
    add("A", f"15 heaviest on {lab}: countries with a market by 2019", "15 countries", "count", len(w), n=15, note=", ".join(sorted(w.country)))
    na = top.country.isin(["United States of America", "Canada"])
    add("A", f"15 heaviest on {lab}: narcotic-poisoning mortality per 100 000 in 2019-21, USA and Canada against the rest", "15 countries",
        "Mann-Whitney", b=top[na].narc_1921.min(), lo=top[~na].narc_1921.min(), hi=top[~na].narc_1921.max(),
        p=mannwhitneyu(top[na].narc_1921, top[~na].narc_1921, method="exact").pvalue, n=15, note="b the lower of the two, lo and hi the range of the rest")
    add("A", f"15 heaviest on {lab}: median change in narcotic-poisoning mortality (log ratio), with a market by 2019 against without", "15 countries",
        "Mann-Whitney", b=w.narc_change.median(), lo=wo.narc_change.median(), p=mannwhitneyu(w.narc_change, wo.narc_change, method="exact").pvalue,
        n=15, note="b the median with a market, lo without")


# -------------------------------------------------------------------------------------------------------------------- B states
def read_export(path):
    """A CDC WONDER export by state and year, as saved from the results page."""
    a = pd.read_csv(path, sep="\t", dtype=str)
    a.columns = [c.strip('"') for c in a.columns]
    code = next(c for c in a.columns if c.endswith("State Code") or c.endswith("Code") and "State" in c)
    a = a[a[code].notna() & a["Year Code"].notna()]
    k = pd.DataFrame(dict(st=a[code].str.strip('"').astype(int), year=a["Year Code"].str.strip('"').str[:4].astype(int),
                          d=pd.to_numeric(a.Deaths.str.replace(",", ""), errors="coerce"),
                          pop=pd.to_numeric(a.Population.str.replace(",", ""), errors="coerce")))
    return k


def all_overdose(folder, kind):
    a = read_export(folder / f"wonder_overdose_{kind}_state_year_1999_2020.tsv")
    b = read_export(folder / f"wonder_overdose_{kind}_state_year_2018_2024.tsv")
    return pd.concat([a[a.year <= 2020], b[b.year >= 2021]]).set_index(["st", "year"]).sort_index()


def rate(p, st, y0, y1, col="d"):
    k = p.loc[(st, slice(y0, y1)), :]
    if len(k) < y1 - y0 + 1 or k[col].isna().any():
        return np.nan
    return k[col].sum() / k["pop"].sum() * 1e5


def stacked_gap(s, y_before, y_after, label, sample):
    """The prescribing slope after arrival less the slope before fentanyl, both estimated, errors clustered by state."""
    a = s[["st", "lrx", "za"]].assign(y=s[y_before], post=0)
    b = s[["st", "lrx", "za"]].assign(y=s[y_after], post=1)
    d = pd.concat([a, b]).dropna(subset=["y"])
    r = smf.ols("y ~ post + lrx + post:lrx + post:za", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.st})
    ci = r.conf_int().loc["post:lrx"]
    add("B", label, sample, "slope after less slope before", r.params["post:lrx"], ci[0], ci[1], r.pvalues["post:lrx"], int(d.st.nunique()),
        note=f"slope before {r.params['lrx']:.2f}; slope after, arrival held, {r.params['lrx'] + r.params['post:lrx']:.2f}")


def states(out, d77, dnew, dall, alpert=None):
    c39, c41 = load("c39", "39_further_checks.py"), load("c41", "41_heroin_rx_deaths.py")
    syn = c39.state_rates(d77)
    s = pd.read_csv(out / "alpert_rerun_frame.csv")
    s["Y"] = np.floor(s.arrival).astype(int)
    s["lrate13"] = np.log([c39.span_rate(syn, r.st, r.Y + 1, r.Y + 3) for r in s.itertuples()])
    main = smf.ols("lrate13 ~ lrx + za", data=s).fit(cov_type="HC3")
    assert abs(main.params.lrx - 0.369) < 0.001
    s["lod0810"] = np.log(s["od_2008-10"])
    g = smf.ols("lod0810 ~ lrx", data=s).fit(cov_type="HC3")
    assert abs(g.params.lrx - 0.64) < 0.01, g.params.lrx
    q25, q75 = np.percentile(s.rx, [25, 75])
    iqr = np.log(q75 / q25)
    stacked_gap(s, "lod0810", "lrate13", "synthetic-opioid rate in years 1-3 after arrival against all drug poisoning in 2008-10: difference of the prescribing slopes",
                "49 states")
    stacked_gap(s[s.state != "DC"], "lod0810", "lrate13",
                "synthetic-opioid rate in years 1-3 after arrival against all drug poisoning in 2008-10: difference of the prescribing slopes", "without DC")
    od = all_overdose(dall, "all")
    s["lod13"] = np.log([rate(od, r.st, r.Y + 1, r.Y + 3) for r in s.itertuples()])
    s["lod0810s"] = np.log([rate(od, r.st, 2008, 2010) for r in s.itertuples()])
    s["lodpre"] = np.log([rate(od, r.st, r.Y - 3, r.Y - 1) for r in s.itertuples()])
    for sm, lab in ((s, "49 states"), (s[s.state != "DC"], "without DC")):
        stacked_gap(sm, "lod0810s", "lod13", "all drug poisoning in years 1-3 after arrival against 2008-10, state counts: difference of the prescribing slopes", lab)
        d = sm.assign(ch=sm.lod13 - sm.lodpre)
        ols("B", "all drug poisoning, log change from the three years before arrival to years 1-3 after it, on log dispensing with arrival held; "
            "zero is a rise in proportion to the earlier level", lab, "ch ~ lrx + za", d, "lrx")
        ols("B", "all drug poisoning, log rate in years 1-3 after arrival, on log dispensing with arrival held", lab, "lod13 ~ lrx + za", d, "lrx")
    add("B", "mortality ratio, 75th against 25th percentile of state dispensing, if the slope after arrival equalled the slope before fentanyl",
        "49 states", "ratio", np.exp(g.params.lrx * iqr), note=f"slope before {g.params.lrx:.2f}; the paper's interval for the ratio after arrival is "
        f"{np.exp(main.conf_int().loc['lrx', 0] * iqr):.2f} to {np.exp(main.conf_int().loc['lrx', 1] * iqr):.2f}")
    s["pw"] = [syn.loc[(st, slice(2014, 2020)), "pop"].mean() for st in s.st]
    ols("B", "synthetic-opioid rate in years 1-3 after arrival on log dispensing, arrival held, weighted by population", "49 states",
        "lrate13 ~ lrx + za", s, "lrx", weights=s.pw)
    loo = pd.read_csv(out / "state_leave_one_out.csv")
    loo = loo[(loo.bound == 1) & (loo.left_out != "none")]
    add("B", "synthetic-opioid rate in years 1-3 after arrival on log dispensing, arrival held, leaving one state out", "49 fits", "range of estimates",
        lo=loo.b.min(), hi=loo.b.max(), n=len(loo), note=f"lowest without {loo.loc[loo.b.idxmin(), 'left_out']}, highest without {loo.loc[loo.b.idxmax(), 'left_out']}")
    rho, p = spearmanr(s.rx, s.arrival)
    z, se = atanh(rho), 1.06 / sqrt(len(s) - 3)
    add("B", "Spearman of dispensing with arrival date, with a Fisher interval", "49 states", "rho", rho, tanh(z - 1.96 * se), tanh(z + 1.96 * se), p, len(s))
    # deaths around the arrival year: do they rise before the laboratories' date?
    for a0, b0, lab in ((-2, -1, "year before arrival against two years before"), (-1, 0, "arrival year against the year before"),
                        (0, 1, "year after arrival against the arrival year")):
        v = np.array([c39.span_rate(syn, r.st, r.Y + b0, r.Y + b0, strict=False) / c39.span_rate(syn, r.st, r.Y + a0, r.Y + a0, strict=False)
                      for r in s.itertuples()])
        add("B", "synthetic-opioid death rate around the arrival year, ratio of one year to the year before: median and quartiles across states", lab,
            "ratio", np.median(v), np.percentile(v, 25), np.percentile(v, 75), n=len(v), note="hidden counts at five")
    rho, p = spearmanr([c39.span_rate(syn, st, 2011, 2013, strict=False) for st in s.st], s.arrival)
    add("B", "Spearman of the synthetic-opioid rate in 2011-13 with arrival date", "49 states", "rho", rho, p=p, n=len(s), note="hidden counts at five")
    # dates moved three years earlier
    s["lrate_pl"] = np.log([c39.span_rate(syn, r.st, r.Y - 2, r.Y, strict=False) for r in s.itertuples()])
    for f, t in (("lrate_pl ~ lrx + za", "lrx"), ("lrate_pl ~ lrx + za", "za"), ("lrate_pl ~ lrx + za + white", "white")):
        ols("B", "dates moved three years earlier: log synthetic-opioid rate over the three years ending in the arrival year", "49 states", f, s, t,
            note="hidden counts at five")
    for f, t in (("lrate13 ~ lrx + za", "za"), ("lrate13 ~ lrx + za + white", "white")):
        ols("B", "the paper's dates: log synthetic-opioid rate in years 1-3 after arrival", "49 states", f, s, t)
    # mediation through the growth of heroin deaths before arrival
    rng = np.random.default_rng(20261204)
    for bound in (1, 9):
        her = c41.read(pathlib.Path(dnew) / "wonder_t401_state_year_1999_2020.tsv", bound)
        k = s.copy()
        k["her_pre"] = [c41.span(her, r.st, r.Y - 3, r.Y - 1)[0] for r in k.itertuples()]
        k["her_base"] = [c41.span(her, r.st, 2009, 2011)[0] for r in k.itertuples()]
        k["hg"], k["lhp"] = np.log(k.her_pre / k.her_base), np.log(k.her_pre)
        k = k.dropna(subset=["hg"])
        for med, lab in (("hg", "growth of heroin deaths, 2009-11 to the three years before arrival"), ("lhp", "level of heroin deaths in the three years before arrival")):
            def parts(d):
                a = smf.ols(f"{med} ~ lrx", data=d).fit().params.lrx
                r = smf.ols(f"lrate13 ~ lrx + za + {med}", data=d).fit()
                return a, r.params[med], a * r.params[med], r.params.lrx
            a, b, ind, direct = parts(k)
            bs = np.array([parts(k.iloc[rng.integers(0, len(k), len(k))]) for _ in range(2000)])
            chk = f"mediation: prescribing to the {lab}, to the synthetic-opioid rate in years 1-3 after arrival, arrival held"
            for nm, v, j in (("prescribing to mediator", a, 0), ("mediator to rate", b, 1), ("indirect", ind, 2), ("direct", direct, 3)):
                add("B", chk, f"hidden counts at {bound}", nm, v, *np.percentile(bs[:, j], [2.5, 97.5]), n=len(k), note="percentile bootstrap of states, 2000 draws")
    # the triplicate gaps on one scale: levels of log all drug poisoning by window, and the synthetic-opioid rate after arrival
    for wdw in ("od_2008-10", "od_2011-13", "od_2017-19"):
        d = s.assign(y=np.log(s[wdw]))
        ols("B", "triplicate states against the rest, difference in log level", f"all drug poisoning, {wdw[3:]}", "y ~ triplicate", d, "triplicate")
    ols("B", "triplicate states against the rest, difference in log level", "synthetic-opioid rate, years 1-3 after arrival, arrival held",
        "lrate13 ~ triplicate + za", s, "triplicate")
    ols("B", "triplicate states against the rest, difference in log level", "all drug poisoning, years 1-3 after arrival, arrival held",
        "lod13 ~ triplicate + za", s, "triplicate")
    # drug deaths with no drug named
    nmd = all_overdose(dall, "drug_named")
    s["named"] = [nmd.loc[(st, slice(2014, 2020)), "d"].sum() / od.loc[(st, slice(2014, 2020)), "d"].sum() for st in s.st]
    add("B", "share of drug deaths that name a drug, 2014-20: median and range across states", "49 states", "share", s.named.median(), s.named.min(), s.named.max(), n=len(s))
    for col, lab in (("rx", "dispensing"), ("arrival", "arrival date")):
        rho, p = spearmanr(s.named, s[col])
        add("B", f"share of drug deaths that name a drug, 2014-20: Spearman with {lab}", "49 states", "rho", rho, p=p, n=len(s))
    ols("B", "synthetic-opioid rate in years 1-3 after arrival on log dispensing, arrival and the share naming a drug held", "49 states",
        "lrate13 ~ lrx + za + named", s, "lrx")
    ols("B", "synthetic-opioid rate in years 1-3 after arrival on log dispensing, arrival and the share naming a drug held", "49 states",
        "lrate13 ~ lrx + za + named", s, "named")
    # exposure to OxyContin's reformulation of 2010: oxycodone shipped per person in 2008-09, Evans, Lieber and Power's measure
    c07 = load("c07", "07_us_states.py")
    a = pd.read_csv(out / "arcos_retail_state_year_drug.csv")
    a = a[a.year.between(2008, 2009) & a.drug.str.match(r"^OXYCODONE")]
    a["st"] = a.state.map(c07.FIPS)
    oxy = a.dropna(subset=["st"]).groupby(["st", "year"]).grams_per_100k.sum().groupby("st").mean()
    s["loxy"] = np.log(s.st.map(oxy))
    assert s.loxy.notna().all(), s.state[s.loxy.isna()].tolist()
    lab = "exposure to OxyContin's reformulation, log oxycodone grams shipped per person in 2008-09"
    for col, nm in (("lrx", "dispensing"), ("arrival", "arrival date")):
        rho, p = spearmanr(s.loxy, s[col])
        add("B", f"{lab}: Spearman with {nm}", "49 states", "rho", rho, p=p, n=len(s))
    # the drug mix and arrival: oxycodone and hydrocodone apart, and together
    a2 = pd.read_csv(out / "arcos_retail_state_year_drug.csv")
    a2 = a2[a2.year.between(2008, 2009)].assign(st=lambda x: x.state.map(c07.FIPS)).dropna(subset=["st"])
    for pat, nm in ((r"^HYDROCODONE", "hydrocodone"), (r"^OXYCODONE|^HYDROCODONE", "oxycodone and hydrocodone together")):
        v = s.st.map(a2[a2.drug.str.match(pat)].groupby(["st", "year"]).grams_per_100k.sum().groupby("st").mean())
        rho, p = spearmanr(v, s.arrival)
        add("B", f"log {nm} grams shipped per person in 2008-09: Spearman with arrival date", "49 states", "rho", rho, p=p, n=len(s))
        if nm == "hydrocodone":
            s["lhyd"] = np.log(v)
    ols("B", f"arrival date on {lab}, white-powder market held", "49 states", "arrival ~ loxy + white", s, "loxy", note="years per log unit")
    ols("B", f"arrival date on {lab}, white-powder market held", "49 states", "arrival ~ loxy + white", s, "white", note="years")
    hl = "log hydrocodone grams shipped per person in 2008-09"
    ols("B", f"arrival date on {hl}, white-powder market held", "49 states", "arrival ~ lhyd + white", s, "lhyd", note="years per log unit")
    for w, smp in ((1, "27 white-powder states"), (0, "22 other states")):
        q = s[s.white == w]
        assert len(q) == int(smp.split()[0]), (smp, len(q))
        for col, nm in (("loxy", "log oxycodone"), ("lhyd", "log hydrocodone")):
            rho, p = spearmanr(q[col], q.arrival)
            add("B", f"{nm} grams shipped per person in 2008-09: Spearman with arrival date within each form of heroin market", smp, "rho", rho, p=p,
                n=len(q))
    for sm, smp in ((s, "49 states"), (s[s.state != "DC"], "without DC")):
        for t in ("lrx", "loxy"):
            ols("B", f"synthetic-opioid rate in years 1-3 after arrival on log dispensing, arrival and {lab} held", smp, "lrate13 ~ lrx + za + loxy", sm, t)
    ols("B", f"synthetic-opioid rate in years 1-3 after arrival on {lab} in place of dispensing, arrival held", "49 states", "lrate13 ~ loxy + za", s, "loxy")
    for t in ("lrx", "loxy"):
        ols("B", f"all drug poisoning, log rate in years 1-3 after arrival, on log dispensing with arrival and {lab} held", "49 states",
            "lod13 ~ lrx + za + loxy", s, t)
    if alpert is not None:
        alpert_rival(s, pathlib.Path(alpert), out)


AL = "Alpert, Powell and Pacula's exposure to the reformulation, log OxyContin misuse rate 2004-09 (NSDUH)"


def alpert_rival(s, src, out):
    """Alpert, Powell and Pacula's measure of exposure to the reformulation: each state's OxyContin misuse rate in 2004-09 from the NSDUH,
    in their replication files (openICPSR 114713, a free sign-in). Given those files, the rows are computed and also written to
    out/review_checks_alpert.csv; given that CSV instead, as the replication package ships it, its rows are used as they are."""
    n0 = len(RES)
    if src.suffix == ".csv":
        RES.extend(pd.read_csv(src).to_dict("records"))
        return
    d = pd.read_stata(next(src.rglob("oxycontindata_final.dta")), convert_categoricals=False)
    m = d.dropna(subset=["initial_oxy"]).groupby("stfips").initial_oxy.agg(["min", "max"])
    assert len(m) == 51 and (m["min"] == m["max"]).all(), "the 2004-09 rate should be one value per state"
    m.index = m.index.astype(int)
    s = s.copy()
    s["lalp"] = np.log(s.st.astype(int).map(m["min"]))
    assert s.lalp.notna().all(), s.state[s.lalp.isna()].tolist()
    for col, nm in (("lrx", "dispensing"), ("arrival", "arrival date"), ("loxy", "oxycodone shipped per person in 2008-09")):
        rho, p = spearmanr(s.lalp, s[col])
        add("B", f"{AL}: Spearman with {nm}", "49 states", "rho", rho, p=p, n=len(s))
    ols("B", f"arrival date on {AL}, white-powder market held", "49 states", "arrival ~ lalp + white", s, "lalp", note="years per log unit")
    for sm, smp in ((s, "49 states"), (s[s.state != "DC"], "without DC")):
        for t in ("lrx", "lalp"):
            ols("B", f"synthetic-opioid rate in years 1-3 after arrival on log dispensing, arrival and {AL} held", smp, "lrate13 ~ lrx + za + lalp", sm, t)
    ols("B", f"synthetic-opioid rate in years 1-3 after arrival on {AL} in place of dispensing, arrival held", "49 states", "lrate13 ~ lalp + za", s, "lalp")
    for t in ("lrx", "lalp"):
        ols("B", f"all drug poisoning, log rate in years 1-3 after arrival, on log dispensing with arrival and {AL} held", "49 states",
            "lod13 ~ lrx + za + lalp", s, t)
    pd.DataFrame(RES[n0:]).to_csv(out / "review_checks_alpert.csv", index=False, float_format="%.6g")


# ------------------------------------------------------------------------------------------------------------------ C counties
def county_fit(c33, p, X, names, label, sample, iqr, group=None, keep_prefix=("lrx_x_after",)):
    protect = {n for n in names if n.startswith(keep_prefix)}
    grp = p.fips.to_numpy() if group is None else group
    keep, lost = c33.independent_columns(X, grp, names, protect)
    X, names = X[:, keep], [names[j] for j in keep]
    y, off = p.deaths.to_numpy(float), np.log(p.population.to_numpy(float))
    b, V, it, conv, G = c33.fit_ppml(y, off, X, grp, p.cl.to_numpy())
    assert conv, label
    for j, nm in enumerate(names):
        if nm.startswith("fe_") or not nm.startswith(keep_prefix):
            continue
        se = np.sqrt(V[j, j])
        add("C", label, sample, nm, b[j], b[j] - 1.96 * se, b[j] + 1.96 * se, 2 * norm.sf(abs(b[j] / se)), p.fips.nunique(),
            note=f"ratio at the 75th against the 25th percentile of dispensing {np.exp(b[j] * iqr):.3f} ({np.exp((b[j] - 1.96 * se) * iqr):.3f} to "
                 f"{np.exp((b[j] + 1.96 * se) * iqr):.3f}); states {G}")
    return dict(zip(names, b))


def imputation_designs(c33, p):
    """(label, frame, X, names, group, cluster) for the paper's model, the states reached by 2017 and the stacked design; each frame's
    column `row` points into p, so a completed set of counts can be laid on any of them."""
    out = []
    X, n = c33.design(p, "lrx", [("lrx_x_after", p.lrx * p.after)])
    out.append(("the paper's model", p, X, n, p.fips.to_numpy(), p.cl.to_numpy()))
    e = p[p.A <= 2017]
    X, n = c33.design(e, "lrx", [("lrx_x_after", e.lrx * e.after)])
    out.append(("states reached by 2017", e, X, n, e.fips.to_numpy(), e.cl.to_numpy()))
    never = p[p.c == 6]
    d = pd.concat([pd.concat([p[p.c == c], never]).assign(stk=k) for k, c in enumerate((4, 5), start=1)], ignore_index=True)
    cl = d.cl.to_numpy()
    d["st"] = d.st + 100 * d.stk
    for k in (1, 2):
        d[f"lrx_s{k}"] = d.lrx * (d.stk == k)
    X, n = c33.design(d, "lrx_s1", [("lrx_x_after", d.lrx * d.after)], fe_extra=("lrx_s2",))
    out.append(("stacked: both cohorts, each against states reached in 2020-21 only", d, X, n, (d.fips.astype(int) + 100000 * d.stk).to_numpy(), cl))
    return out


def ppml_after(c33, X, names, y, off, group, cluster):
    """The paper's estimator on one completed set of counts: the after term, its variance, and every fitted mean."""
    keep, _ = c33.independent_columns(X, group, names, {"lrx_x_after"})
    X, names = X[:, keep], [names[j] for j in keep]
    b, V, it, conv, G = c33.fit_ppml(y, off, X, group, cluster)
    assert conv
    j = names.index("lrx_x_after")
    eta = off + X @ b
    s = pd.Series(np.exp(eta)).groupby(group).transform("sum").to_numpy()
    t = pd.Series(y).groupby(group).transform("sum").to_numpy()
    return b[j], V[j, j], np.exp(eta) * t / s


K19 = np.arange(1, 10)


def trunc_pmf(mu):
    """Rows: a Poisson with mean mu, truncated to 1-9."""
    lw = K19[None, :] * np.log(mu)[:, None] - np.cumsum(np.log(K19))[None, :]
    w = np.exp(lw - lw.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def draw_fixed_sum(P, total, rng):
    """One draw of counts in 1-9, row j from P[j], conditioned on their sum being `total`: backward sums of the shifted counts, then
    forward sampling. Exact."""
    n = len(P)
    S = int(total) - n
    B = np.zeros((n + 1, S + 1))
    B[n, 0] = 1.0
    for j in range(n - 1, -1, -1):
        acc = np.zeros(S + 1)
        for kk in range(9):
            if kk <= S:
                acc[kk:] += P[j, kk] * B[j + 1, :S + 1 - kk]
        B[j] = acc / acc.max()
    out, r = np.empty(n, dtype=int), S
    for j in range(n):
        kk = np.arange(min(8, r) + 1)
        w = P[j, kk] * B[j + 1, r - kk]
        x = rng.choice(kk, p=w / w.sum())
        out[j], r = x + 1, r - x
    return out


def state_hidden(c33, wonder, dall):
    """For each window: every county in WONDER's file, with its state, hidden flag and population, and each state's hidden deaths,
    its total from the state-year file (same causes, D1-D4) less its visible counties."""
    st = read_export(pathlib.Path(dall) / "wonder_overdose_all_state_year_1999_2020.tsv").set_index(["st", "year"])
    out = {}
    for w, y0 in c33.WINDOWS.items():
        d = c33.read_wonder(pathlib.Path(wonder) / f"{c33.WFILE[w]}_county.tsv", 0)[["fips", "deaths", "population", "hidden"]].copy()
        d["st"] = d.fips.str[:2].astype(int)
        tot = st.loc[(slice(None), slice(y0, y0 + 2)), "d"].groupby("st").sum()
        g = d.groupby("st").agg(vis=("deaths", "sum"), nh=("hidden", "sum"), pop=("population", "sum"))
        g["H"] = tot.reindex(g.index) - g.vis
        g["rate"] = tot.reindex(g.index) / g["pop"]
        ok = (g.nh == 0) | ((g.H >= g.nh) & (g.H <= 9 * g.nh))
        assert ok.all(), (w, int((~ok).sum()))
        out[w] = (d, g)
    return out


def impute(c33, p, iqr, totals=None, m=20, burn=2, seed=20261204):
    """Multiple imputation of WONDER's hidden county counts. Data augmentation: from the counts filled at five, each step fits the
    paper's model, draws every hidden count from a Poisson with its fitted mean truncated to 1-9, and refits; after `burn` steps each
    step's completed counts are one imputation. With `totals`, each state's hidden counts in a window are drawn jointly so that they sum
    to the state's hidden deaths; hidden counties outside the panel enter the draw at the state's rate. Each design is fitted on each
    imputation and the estimates are pooled by Rubin's rules."""
    p = p.reset_index(drop=True).copy()
    p["row"] = np.arange(len(p))
    hid = p.hidden.to_numpy(bool)
    off = np.log(p.population.to_numpy(float))
    X0, n0 = c33.design(p, "lrx", [("lrx_x_after", p.lrx * p.after)])
    rng = np.random.default_rng(seed)
    y = p.deaths.to_numpy(float).copy()
    ds = imputation_designs(c33, p)
    est = {lab: [] for lab, *_ in ds}
    for step in range(burn + m):
        mu = ppml_after(c33, X0, n0, y, off, p.fips.to_numpy(), p.cl.to_numpy())[2]
        y = y.copy()
        if totals is None:
            cdf = np.cumsum(trunc_pmf(mu[hid]), axis=1)
            y[hid] = 1 + (rng.random(hid.sum())[:, None] > cdf).sum(axis=1)
        else:
            for w, (d, g) in totals.items():
                pw = p[p.window == w]
                prow = dict(zip(pw.fips, pw.row))
                h = d[d.hidden].copy()
                h["row"] = h.fips.map(prow)
                h["mu"] = np.where(h.row.notna(), mu[h.row.fillna(0).astype(int)], h.population * h.st.map(g.rate))
                for s_, k in h.groupby("st"):
                    x = draw_fixed_sum(trunc_pmf(k.mu.to_numpy(float)), g.loc[s_, "H"], rng)
                    inp = k.row.notna().to_numpy()
                    y[k.row[inp].astype(int).to_numpy()] = x[inp]
        if step < burn:
            continue
        for lab, d, X, n, g, cl in ds:
            b, v, _ = ppml_after(c33, X, n, y[d.row.to_numpy()], np.log(d.population.to_numpy(float)), g, cl)
            est[lab].append((b, v))
    how = "from the model, truncated Poisson on 1-9" if totals is None else "to the state totals, truncated Poisson on 1-9 summing to each state's hidden deaths"
    chk = (f"county overdose deaths by window, Poisson, hidden counts multiply imputed {how}, "
           f"{m} imputations pooled by Rubin's rules: log dispensing by the share of the window after arrival")
    for lab, d, *_ in ds:
        b, v = np.array(est[lab]).T
        qb, u, bb = b.mean(), v.mean(), b.var(ddof=1)
        tv = u + (1 + 1 / m) * bb
        r = (1 + 1 / m) * bb / u
        df = (m - 1) * (1 + 1 / r) ** 2
        h = tdist.ppf(0.975, df) * np.sqrt(tv)
        add("C", chk, lab, "lrx_x_after", qb, qb - h, qb + h, 2 * tdist.sf(abs(qb) / np.sqrt(tv), df), d.fips.nunique(),
            note=f"ratio at the 75th against the 25th percentile of dispensing {np.exp(qb * iqr):.3f} ({np.exp((qb - h) * iqr):.3f} to "
                 f"{np.exp((qb + h) * iqr):.3f}); share of the variance from imputation {(1 + 1 / m) * bb / tv:.3f}; "
                 f"estimates across imputations {b.min():.4f} to {b.max():.4f}; hidden county-windows {hid.mean():.3f}")


def counties(onea, arcos, wonder, dall):
    c33 = load("c33", "33_county_arrival.py")
    cb = c33.counties(onea, arcos)
    cb = cb[cb.rx_missing == 0].copy()
    p25, p75 = np.percentile(cb.rx, [25, 75])
    iqr = np.log(p75 / p25)
    p, _ = c33.informative(c33.panel(cb, pathlib.Path(wonder), 5))
    p["cl"] = p.st
    chk = "county overdose deaths by window, Poisson, hidden counts at five: log dispensing by the share of the window after arrival"
    X, names = c33.design(p, "lrx", [("lrx_x_after", p.lrx * p.after)])
    b = county_fit(c33, p, X, names, chk, "the paper's model", iqr)
    assert abs(np.exp(b["lrx_x_after"] * iqr) - 0.975) < 0.002, b["lrx_x_after"]
    drop = [j for j, n in enumerate(names) if n.startswith("lrx_x_20")]
    keep = [j for j in range(len(names)) if j not in drop]
    county_fit(c33, p, X[:, keep], [names[j] for j in keep], chk, "without dispensing-by-window effects", iqr)
    e = p[p.A <= 2017].copy()
    Xe, ne = c33.design(e, "lrx", [("lrx_x_after", e.lrx * e.after)])
    county_fit(c33, e, Xe, ne, chk, "states reached by 2017", iqr)
    Xg, ng = c33.design(p, "lrx", [])
    county_fit(c33, p, Xg, ng, "county overdose deaths by window, Poisson, hidden counts at five: the within-state dispensing gradient by window, "
               "against 2005-07", "all states, without the arrival term", iqr, keep_prefix=("lrx_x_20",))
    # stacked: each cohort of states reached within the panel against the states reached in 2020-21, which the panel never sees reached
    never = p[p.c == 6]
    stacks = []
    for k, c in enumerate((4, 5), start=1):
        d = pd.concat([p[p.c == c], never]).copy()
        d["stk"] = k
        stacks.append(d)
        Xs, ns = c33.design(d, "lrx", [("lrx_x_after", d.lrx * d.after)])
        county_fit(c33, d, Xs, ns, chk, f"states reached in {'2014-16' if c == 4 else '2017-19'} against states reached in 2020-21 only", iqr)
    d = pd.concat(stacks, ignore_index=True)
    d["cl"] = d.st
    d["st"] = d.st + 100 * d.stk
    for k in (1, 2):
        d[f"lrx_s{k}"] = d.lrx * (d.stk == k)
    Xs, ns = c33.design(d, "lrx_s1", [("lrx_x_after", d.lrx * d.after)], fe_extra=("lrx_s2",))
    county_fit(c33, d, Xs, ns, chk, "stacked: both cohorts, each against states reached in 2020-21 only, with its own effects", iqr,
               group=(d.fips.astype(int) + 100000 * d.stk).to_numpy())
    impute(c33, p, iqr)
    impute(c33, p, iqr, totals=state_hidden(c33, wonder, dall))
    # the additive gap, unweighted
    w = {}
    for win in ("2008-10", "2017-19"):
        q = c33.read_wonder(pathlib.Path(wonder) / f"{c33.WFILE[win]}_county.tsv", 5)[["fips", "deaths", "population"]]
        w[win] = q.assign(rate=q.deaths / q.population * 1e5).set_index("fips")
    k = cb[["fips", "st", "lrx"]].copy()
    k["change"] = k.fips.map(w["2017-19"].rate) - k.fips.map(w["2008-10"].rate)
    k["pw"] = k.fips.map(w["2017-19"].population)
    k = k.dropna(subset=["change", "pw"])
    for lab, kw in (("weighted by population, as the paper reports", dict(weights=k.pw)), ("unweighted", {})):
        r = (smf.wls("change ~ lrx + C(st)", data=k, **kw) if kw else smf.ols("change ~ lrx + C(st)", data=k)).fit(
            cov_type="cluster", cov_kwds={"groups": k.st})
        ci = r.conf_int().loc["lrx"]
        add("C", "counties within states: change in all drug poisoning per 100 000 a year, 2008-10 to 2017-19, 75th against 25th percentile of dispensing",
            lab, "difference", r.params.lrx * iqr, ci[0] * iqr, ci[1] * iqr, r.pvalues.lrx, len(k), note="hidden counts at five")


def main(out, onea, arcos, wonder, d77, dnew, dall, iqvia, alpert=None):
    out = pathlib.Path(out)
    countries(out)
    all_opioids(out, iqvia)
    states(out, pathlib.Path(d77), pathlib.Path(dnew), pathlib.Path(dall), alpert)
    counties(onea, arcos, wonder, dall)
    r = pd.DataFrame(RES)
    r.to_csv(out / "review_checks.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 260, "display.max_colwidth", 95, "display.max_rows", 400):
        print(r.drop(columns="note").round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) not in (9, 10):
        sys.exit(__doc__)
    main(*sys.argv[1:])
