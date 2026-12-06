"""Tables for the appendix from the checks added after review (code/39, 40 and 41), in plain words. code/16 calls `sections(out)` and
places each block at the end of the appendix section it belongs to. No number is retyped: every cell comes from an output file.

Outputs read: further_checks.csv, scotland_who.csv, composition_mme.csv, composition_contrasts.csv, heroin_rx_deaths.csv and the
three dose_range files of code/43, and the three stride files of code/44.
"""
import math
import pathlib

import pandas as pd


def md(df):
    d = df.fillna("").astype(str)
    widths = [min(40, max(4, len(col), *(len(v) for v in d[col].head(200)))) for col in d.columns]
    head = "| " + " | ".join(d.columns) + " |\n|" + "|".join("-" * w for w in widths) + "|\n"
    return head + "\n".join("| " + " | ".join(v.replace("|", "/") for v in row) + " |" for row in d.values) + "\n"


def ci(b, lo, hi, nd=2):
    return f"{b:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})".replace("-", "–")


def pv(p):
    return "" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def pct(v):
    return f"{100 * (math.exp(v) - 1):+.0f}%".replace("-", "–")


def one(k, what):
    assert len(k) == 1, f"{what}: {len(k)} rows"
    return k.iloc[0]


def scotland(out):
    t = pd.read_csv(out / "scotland_who.csv")
    t = t[~((t.place == "Scotland") & (t.window == "2019-21"))]
    order = ["Scotland", "England and Wales", "United Kingdom", "USA", "Canada"]
    t = t.assign(o=t.place.map(order.index)).sort_values(["window", "o"])
    years = t.window.str.replace("-", "–")
    tab = pd.DataFrame({"Place": t.place, "Years": years, "Narcotic poisoning per 100 000": t.narcotics_per_100k.map("{:.1f}".format),
                        "All drug poisoning per 100 000": t.drug_poisoning_per_100k.map("{:.1f}".format),
                        "Coded to narcotics": t.narcotic_share.map("{:.0%}".format), "Coded to unspecified drugs": t.unspecified_share.map("{:.0%}".format)})
    e = t[t.window == "2019-20"].set_index("place")
    s, u = e.loc["Scotland"], e.loc["USA"]
    u21 = t[(t.window == "2019-21") & (t.place == "USA")].iloc[0]
    n = pd.read_csv(out / "scotland_nrs_drugs.csv", dtype={"years": str}).set_index("years").loc["2019-20"]  # code/45
    return ["The WHO file lists Scotland separately, and the table sets it beside the USA, Canada and the rest of the UK on this paper's "
            "two definitions. A death that names several drugs is coded to an unspecified-drug category in some countries and to the "
            f"narcotic category in others: the narcotic codes hold {s.narcotic_share:.0%} of Scotland's drug poisonings and "
            f"{u.narcotic_share:.0%} of the USA's, where the unspecified codes hold {u.unspecified_share:.0%}. On the narcotic codes "
            f"Scotland's rate in 2019–20, {s.narcotics_per_100k:.1f} per 100 000, is above the USA's {u.narcotics_per_100k:.1f}; on all "
            f"drug poisoning the two are close, {s.drug_poisoning_per_100k:.1f} against {u.drug_poisoning_per_100k:.1f}, and the USA's "
            f"rate over 2019–21 was {u21.drug_poisoning_per_100k:.1f}. The file holds Scotland to 2020. National Records of Scotland's own "
            f"tables, which name each drug found at death, give the mix in 2019–20: of {int(n['all'])} drug misuse deaths, "
            f"{n.share_heroin_morphine:.0%} named heroin or morphine, {n.share_methadone:.0%} methadone, {n.share_street_benzodiazepine:.0%} "
            f"street benzodiazepines and {n.share_fentanyls:.0%} fentanyls, {int(n.fentanyls)} deaths (National Records of Scotland 2025).",
            "", md(tab), ""]


def countries(out, r):
    k15, k20 = r[r.item == "15"], r[r.item == "20"]
    rows = []

    def contrast(k, lab):
        c = one(k[k.check.str.contains(lab, regex=False) & k.check.str.contains("median change")], lab)
        lv = one(k[k.check.str.contains(lab, regex=False) & k.check.str.contains("at the end window")], lab)
        return f"{pct(c.b)} against {pct(c.lo)} (p={c.p:.3f})", f"p={lv.p:.3f}"

    for lab, plain in (("2000-11 and 2012-14, five windows", "Prescribing 2000–14, deaths to 2019–21"),
                       ("2009-11 and 2012-14", "Prescribing 2009–14, deaths to 2019–21"), ("2012-14 alone", "Prescribing 2012–14, deaths to 2019–21")):
        i = one(k15[k15.check.str.startswith("interaction") & k15.check.str.endswith(lab)], lab)
        ch, lv = contrast(k15, f"prescribing in {lab}:")
        rows.append({"Prescribing and deaths": plain, "Countries": int(i.n), "Interaction (95% CI)": ci(i.b, i.lo, i.hi),
                     "Heaviest quarter, median change with a market against without": ch, "Heaviest quarter, level contrast": lv})
    i = one(k20[k20.check.str.contains("2010-12 to 2017-19")], "2017-19")
    ch, lv = contrast(k20, "end window 2017-19:")
    rows.append({"Prescribing and deaths": "Prescribing 2000–11, deaths to 2017–19", "Countries": int(i.n), "Interaction (95% CI)": ci(i.b, i.lo, i.hi),
                 "Heaviest quarter, median change with a market against without": ch, "Heaviest quarter, level contrast": lv})
    i = one(k20[k20.check.str.contains("on the same countries")], "same countries")
    rows.append({"Prescribing and deaths": "Prescribing 2000–11, deaths to 2019–21, the same countries", "Countries": int(i.n),
                 "Interaction (95% CI)": ci(i.b, i.lo, i.hi), "Heaviest quarter, median change with a market against without": "",
                 "Heaviest quarter, level contrast": ""})
    miss = one(k20[k20.term == "n"], "missing").note.replace("missing: ", "")
    L = ["Two checks on the windows. Prescribing was measured to 2011 and deaths to 2019–21, so the first three rows extend the "
         "prescribing average to 2014, the last INCB edition extracted. The fourth row ends the deaths in 2017–19, before the pandemic "
         f"years; five of the 60 countries lack two years of deaths in that window ({miss}), and the last row gives the paper's "
         "interaction on the remaining 55. The level contrast compares the USA and Canada with the rest of the heaviest quarter.", "",
         md(pd.DataFrame(rows)), ""]

    c = pd.read_csv(out / "composition_mme.csv")
    comp = pd.DataFrame({"Country": c.country.replace({"United States of America": "USA", "United Kingdom": "UK", "Netherlands (Kingdom of the)": "Netherlands"}),
                         "Market by 2019": c.status, "Rank, S-DDD": c.rank_sddd.astype(int), "Rank, MME": c.rank_mme.astype(int),
                         "S-DDD, share of USA": c.sddd_of_usa.map("{:.0%}".format), "MME, share of USA": c.mme_of_usa.map("{:.0%}".format),
                         "Oxycodone, hydrocodone": c.sddd_share_oxy_hydro.map("{:.0%}".format),
                         "Fentanyl": c.sddd_share_fentanyl.map("{:.0%}".format), "Without a factor": c.left_out_share.map("{:.0%}".format)})
    cc = pd.read_csv(out / "composition_contrasts.csv")
    RANK = {"all opioid analgesics, the paper's ranking": "All opioid analgesics in S-DDD, as in the paper", "oxycodone plus hydrocodone": "Oxycodone and hydrocodone",
            "morphine": "Morphine", "all opioid analgesics but fentanyl": "All but fentanyl", "morphine milligram equivalents": "Morphine milligram equivalents"}
    rows = []
    for key, plain in RANK.items():
        ch = one(cc[cc.check.str.contains(f"15 heaviest on {key}:", regex=False) & cc.check.str.contains("median change")], key)
        lv = one(cc[cc.check.str.contains(f"15 heaviest on {key}:", regex=False) & cc.check.str.contains("at the end window")], key)
        rows.append({"Countries ranked on": plain, "Median change with a market against without": f"{pct(ch.b)} against {pct(ch.lo)}",
                     "p": pv(ch.p), "Level contrast, p": pv(lv.p)})
    g, ca = c.set_index("country").loc["Germany"], c.set_index("country").loc["Canada"]
    L += ["What the heaviest prescribers consumed differed. The table gives each country's consumption in 2000–11 in INCB's defined daily "
          "doses and in morphine milligram equivalents, converting each substance's defined dose with the factors of the CDC's 2022 "
          "prescribing guideline; fentanyl's defined dose, 0.6 mg, is a 25 microgram-an-hour patch for a day. Pethidine, tilidine and "
          "INCB's residual category lack a factor and are left out, which lowers Germany, Belgium and Switzerland. In defined doses "
          f"Germany consumed {g.sddd_of_canada:.0%} of Canada's level and in morphine equivalents {g.mme_of_canada:.0%}; Canada consumed "
          f"{ca.sddd_of_usa:.0%} and {ca.mme_of_usa:.0%} of the USA's. In the table MME is morphine milligram equivalents, and the last "
          "three columns are shares of each country's defined doses: from oxycodone and hydrocodone, from fentanyl, and from the "
          "substances without a conversion factor.", "", md(comp), "",
          "The contrasts in the heaviest quarter with countries ranked on each measure. The level contrast compares the USA and Canada "
          "with the other 13 in 2019–21.", "", md(pd.DataFrame(rows)), ""]
    return L


def states_absolute(r):
    k = r[(r.item == "1") & r["sample"].isin(["49 states", "48 states, without DC"])]
    rows = []
    for x in k.itertuples():
        what = ("Synthetic-opioid deaths over the three years after arrival, arrival held" if x.check.startswith("synthetic")
                else "All drug poisoning in 2008–10, before fentanyl")
        rows.append({"Outcome, deaths per 100 000 a year": what, "States": x.sample.replace("48 states, without DC", "48, without the District of Columbia").replace("49 states", "49"),
                     "Difference, 75th against 25th percentile of dispensing (95% CI)": ci(x.diff, x.diff_lo, x.diff_hi, 1),
                     "Mean": f"{x.mean_outcome:.1f}"})
    return ["Every state model above is on the logarithmic scale. The table gives the main state estimate on the absolute scale: the "
            "difference in deaths per 100 000 a year between states at the 75th and the 25th percentile of dispensing, from a linear "
            "regression with heteroskedasticity-robust errors.", "", md(pd.DataFrame(rows)), ""]


def arrival_dates(r):
    k = r[r.item == "6"]
    LAB = [("one fentanyl report per 100 000 residents", "First year with one fentanyl report per 100 000 residents"),
           ("fentanyl 5% of heroin plus fentanyl reports", "First year fentanyl was 5% of heroin and fentanyl reports"),
           ("fentanyl 10% of heroin plus fentanyl reports", "First year fentanyl was 10% of heroin and fentanyl reports"),
           ("fentanyl 20% of heroin plus fentanyl reports", "First year fentanyl was 20% of heroin and fentanyl reports")]
    base = one(k[k.check.str.startswith("the paper's half-year date") & k.check.str.endswith("+ za")], "paper's date")
    rows = [{"Arrival dated as": "The paper's date: 1% of the 50 most reported drugs, by half-year", "Years": "2014–21",
             "Agreement with the paper's date, Spearman": "", "Dispensing 2009–11, Spearman (p)": "",
             "Triplicate states later by, years (95% CI)": "", "Triplicate growth gap with the date held (95% CI)": ci(base.b, base.lo, base.hi)}]
    for key, plain in LAB:
        g = k[k.check.str.contains(key, regex=False)]
        rng = one(g[g.term == "range"], key)
        agree, disp = one(g[g.check.str.contains("Spearman with the paper")], key), one(g[g.check.str.contains("Spearman with dispensing")], key)
        late, gap = one(g[g.check.str.contains("mean date, triplicate")], key), one(g[g.check.str.endswith("+ zalt")], key)
        rows.append({"Arrival dated as": plain, "Years": f"{int(rng.lo)}–{str(int(rng.hi))[2:]}",
                     "Agreement with the paper's date, Spearman": f"{agree.b:.2f}".replace("-", "–"),
                     "Dispensing 2009–11, Spearman (p)": f"{disp.b:.2f} ({disp.p:.2f})".replace("-", "–"),
                     "Triplicate states later by, years (95% CI)": ci(late.b, late.lo, late.hi, 1),
                     "Triplicate growth gap with the date held (95% CI)": ci(gap.b, gap.lo, gap.hi)})
    return ["The triplicate gap is adjusted for when fentanyl arrived, so the date matters. The table dates arrival four more ways from "
            "the same laboratory reports, by year and without the 50-drug denominator, each required to hold the next year, and gives for "
            "each how far it agrees with the paper's date, whether dispensing predicts it, how much later the triplicate states were, and "
            "the triplicate gap in overdose growth from 1995–98 to 2017–19 with that date held; unadjusted, the gap is –0.45. Dispensing "
            "does not predict any of the dates. The 5% date does not agree with the others and is shown for completeness.", "", md(pd.DataFrame(rows)), ""]


def counties(r):
    k = r[r.item == "3b"].copy()
    k["bin"] = k.term.str.replace("lrx_x_since_", "", regex=False)
    k["how"] = k.bound.astype(str).map({"1": "Entered at one", "1.0": "Entered at one", "5": "Entered at five", "5.0": "Entered at five",
                                        "9": "Entered at nine", "9.0": "Entered at nine", "censored 1-9": "Modelled as between one and nine"})
    assert k.how.notna().all(), sorted(k.bound.astype(str).unique())
    rows = []
    for how in ("Modelled as between one and nine", "Entered at one", "Entered at five", "Entered at nine"):
        g = k[k.how == how].set_index("bin")
        rows.append({"Hidden counts": how, "Arrival year": ci(g.loc["0"].ratio, g.loc["0"].ratio_lo, g.loc["0"].ratio_hi),
                     "1–2 years after": ci(g.loc["1-2"].ratio, g.loc["1-2"].ratio_lo, g.loc["1-2"].ratio_hi),
                     "3–4 years after": ci(g.loc["3-4"].ratio, g.loc["3-4"].ratio_lo, g.loc["3-4"].ratio_hi),
                     "5–6 years after": ci(g.loc["5-6"].ratio, g.loc["5-6"].ratio_lo, g.loc["5-6"].ratio_hi)})
    L = ["The model of synthetic-opioid deaths by county and year starts in 2018, so only the 15 states reached from 2019 supply its "
         "years before arrival. Half of those states' county-years are hidden. Fitted on those states alone, the estimate turns on the "
         "hidden counts as it does in all states. Each cell is mortality "
         "at the 75th against the 25th percentile of dispensing, relative to the years before arrival.", "", md(pd.DataFrame(rows)), ""]
    k = r[(r.item == "1") & r.check.str.contains("counties within states")]
    rows = []
    for x in k.itertuples():
        what = ("Synthetic-opioid deaths, 2014–20" if "synthetic" in x.check else
                "All drug poisoning in 2008–10, before fentanyl" if x.check.startswith("context") else "Change in all drug poisoning, 2008–10 to 2017–19")
        rows.append({"Outcome, deaths per 100 000 a year": what, "States": "All 49" if x.sample == "all states" else "The 31 reached by 2017",
                     "Hidden counts at": str(int(float(x.bound))), "Difference, 75th against 25th percentile of dispensing (95% CI)": ci(x.diff, x.diff_lo, x.diff_hi, 1),
                     "Mean": f"{x.mean_outcome:.1f}", "Counties": int(x.n)})
    t = pd.DataFrame(rows).sort_values(["Outcome, deaths per 100 000 a year", "States", "Hidden counts at"], kind="stable")
    L += ["The county test above is on the ratio scale: counties that prescribed more rose in proportion to where they started. Because "
          "they started higher, the same proportional rise is a larger rise in deaths. The table gives the difference in deaths per "
          "100 000 a year between counties at the 75th and the 25th percentile of dispensing within the same state, from "
          "population-weighted least squares with state effects and errors clustered by state.", "", md(t), ""]
    return L


def heroin(out):
    h = pd.read_csv(out / "heroin_rx_deaths.csv")
    SPEC = [("Heroin deaths, growth from 2009–11 to the three years before arrival, on log dispensing", "heroin deaths: growth", "49 states", "her_growth ~ lrx", "lrx"),
            ("Heroin deaths in the three years before arrival, on log dispensing", "heroin deaths: level", "49 states", "lher_pre ~ lrx", "lrx"),
            ("Synthetic-opioid rate after arrival on heroin deaths before it, arrival held", "synthetic-opioid rate, years 1-3 after arrival (log), heroin deaths alone",
             "49 states", "lrate13 ~ za + lher_pre", "lher_pre"),
            ("Synthetic-opioid rate after arrival on log dispensing, arrival and heroin deaths held", "heroin deaths before arrival held", "49 states",
             "lrate13 ~ lrx + za + lher_pre", "lrx"),
            ("The same, without the District of Columbia", "heroin deaths before arrival held", "without DC", "lrate13 ~ lrx + za + lher_pre", "lrx"),
            ("Prescription-opioid deaths in 2008–10, on log dispensing", "prescription-opioid deaths: level 2008-10", "49 states", "np.log(rxo_0810) ~ lrx", "lrx"),
            ("Prescription-opioid deaths, change from the three years before arrival to the three after, on log dispensing",
             "prescription-opioid deaths: change, 3 years before", "31 states reached by 2017", "rxo_change ~ lrx", "lrx"),
            ("Heroin deaths, the same change, on log dispensing", "heroin deaths: change, 3 years before", "31 states reached by 2017", "her_change ~ lrx", "lrx")]
    rows = []
    for plain, key, sample, model, term in SPEC:
        g = h[h.check.str.contains(key, regex=False) & (h["sample"] == sample) & (h.model == model) & (h.term == term)]
        a, b = one(g[g.bound == 1], plain), one(g[g.bound == 9], plain)
        rows.append({"Model, logarithmic scale": plain, "States": int(a.n), "Hidden counts at one (95% CI)": ci(a.b, a.lo, a.hi),
                     "Hidden counts at nine (95% CI)": ci(b.b, b.lo, b.hi)})
    return ["If prescribing built the market fentanyl entered, heroin deaths before arrival should be higher where prescribing was "
            "higher. Deaths involving heroin (T40.1) and natural and semisynthetic opioids (T40.2) by state and year, 1999–2020, are from "
            "CDC WONDER, with hidden counts entered at one and at nine; a death naming both drugs is in both series. Heroin deaths grew "
            "faster before arrival where dispensing was higher, but their level in the three years before arrival was unrelated to "
            "dispensing, and that level predicts the synthetic-opioid rate after arrival. Prescription-opioid deaths were higher where "
            "dispensing was higher and did not clearly change across arrival with dispensing; that comparison uses the 31 states with "
            "three years after arrival by 2020.", "", md(pd.DataFrame(rows)), ""]


def dose_range(out):
    b = pd.read_csv(out / "dose_range_bands.csv")
    t = pd.read_csv(out / "dose_range_tests.csv")
    bands = pd.DataFrame({"Prescribing 2000–11, S-DDD per million a day": b.band.str.replace(" to ", "–"), "Countries": b.countries,
                          "With a fentanyl market by 2019": b.with_market, "Median GDP per person, dollars": b.median_gdp.map(lambda v: f"{v:,.0f}".replace(",", " ")),
                          "Without a market": b.no_market_n, "Their median narcotic-poisoning mortality 2019–21, per 100 000": b.narc_1921_median.map("{:.2f}".format),
                          "Their highest": b.narc_1921_max.map("{:.2f}".format)})
    PLAIN = {"prescribing with change in mortality": "Prescribing with change in mortality, 2010–12 to 2019–21",
             "growth of prescribing with change in mortality": "Growth of prescribing, 2000–02 to 2009–11, with change in mortality",
             "prescribing with mortality in 2019-21": "Prescribing with mortality in 2019–21",
             "change in mortality on growth of prescribing, GDP held": "Change in mortality on growth of prescribing, GDP held"}
    rows = []
    for x in t[t.test.isin(PLAIN)].itertuples():
        est = f"{x.estimate:.2f}".replace("-", "–") if pd.isna(x.lo) else ci(x.estimate, x.lo, x.hi)
        rows.append({"Countries": x.sample[0].upper() + x.sample[1:], "Test": PLAIN[x.test], "Method": "Spearman correlation" if x.kind == "Spearman" else "Linear regression",
                     "Estimate (95% CI)": est, "p": pv(x.p), "n": int(x.n)})
    low = t[t["sample"] == "without a market, below the median income"].set_index("test")
    g, r = low.loc["growth of prescribing, 2000-02 to 2009-11, ratio"], low.loc["prescribing 2000-11, S-DDD"]
    return ["Across the 60 countries prescribing and income rise together, and the lower-income countries did not prescribe heavily, so "
            "the comparison cannot say what heavy prescribing does in a poorer country. It can say what happened across the range a "
            "country would move through in raising low use. The first table gives the countries in bands of prescribing; Berterame and "
            "colleagues call 101 to 200 S-DDD low use. The second asks, among countries without an illicit fentanyl market, whether "
            "the change in narcotic-poisoning mortality followed prescribing or its growth. In the "
            f"{int(r.n)} such countries below the 60 countries' median income, prescribing ranged from {r.lo:.0f} to {r.hi:.0f} S-DDD and "
            f"grew by a median of {g.estimate:.1f} times, at most {g.hi:.1f} times, between 2000–02 and 2009–11. Mortality in 2019–21 was "
            "higher where prescribing was higher, at rates under 2 per 100 000; its change was unrelated to prescribing or to its growth. "
            "Death registration is weaker in poorer countries, and GBD's estimates for them are largely modelled.", "", md(bands), "",
            md(pd.DataFrame(rows)), ""]


def distress_counties(out):
    c = pd.read_csv(out / "dose_range_counties.csv")
    HOW = {1: "one", 5: "five", 9: "nine"}
    rows = []
    for x in c[c.term == "lrx_x_after"].itertuples():
        if x.model == "prescribing times distress":
            continue
        rows.append({"Counties": x.model[0].upper() + x.model[1:], "Hidden counts at": HOW[int(x.bound)],
                     "Mortality after arrival, 75th against 25th percentile of dispensing (95% CI)": ci(x.ratio, x.ratio_lo, x.ratio_hi),
                     "Counties in the model": int(x.counties), "States": int(x.states)})
    i = c[(c.term == "lrx_zx_x_after") & (c.bound == 5)].iloc[0]
    return ["Poverty under one country's regulation. If heavy prescribing did more harm in poorer places, the county test should show a "
            "higher ratio in the most economically distressed counties. The table fits the main county model within thirds of counties by "
            "the economic distress index. A model of all counties with prescribing times distress times the share of the window after "
            f"arrival gives {ci(i.b, i.lo, i.hi)} for that term with hidden counts at five: the ratio was lower, not higher, where "
            "distress was greater.", "", md(pd.DataFrame(rows)), ""]


def stride(out):
    c = pd.read_csv(out / "stride_codes.csv").set_index("family")
    mk = pd.read_csv(out / "stride_market.csv")
    fe = pd.read_csv(out / "stride_fentanyl.csv")
    READ = {"SA": "South America", "MEX": "Mexico", "SWA": "Southwest Asia", "SEA": "Southeast Asia"}
    CODE = {"SA": "SA", "MEX": "HMM, HMT, HMP", "SWA": "HWA, HWB, HWC, HWS", "SEA": "HE3, HE4, HES"}
    t1 = pd.DataFrame([{"Codes": CODE[f], "Read as": READ[f], "Share of exhibits, STRIDE": f"{c.loc[f, 'share_stride']:.0%}",
                        "Share, DEA reports": f"{c.loc[f, 'share_reports']:.0%}", "Spearman with that origin": f"{c.loc[f, 'rho_' + f]:.2f}",
                        "Highest Spearman with another origin": f"{max(c.loc[f, 'rho_' + g] for g in READ if g != f):.2f}".replace("-", "–")}
                       for f in READ])
    first = c.iloc[0]
    one_m = lambda q, model, term: mk[(mk.question == q) & (mk.model == model) & (mk.term == term)].iloc[0]
    cov = mk[mk.question == "coverage"].iloc[0]
    wp, nw = (mk[(mk.question == "coding") & (mk.model == f"median South American share, white-powder coding {w}")].iloc[0] for w in (1, 0))
    rho_c, rho_d = one_m("coding", "Spearman sa_share with white", "rho"), one_m("dispensing", "Spearman lrx with sa_share", "rho")
    PLAIN = {"white": "White-powder coding", "sa_share": "South American share, 2000–07", "lrx": "Log dispensing, 2009–11",
             "lp_rel": "Price per pure gram, 2000–07, log, against the year's median", "pur_rel": "Purity, 2000–07, against the year's median"}
    rows = []
    for x in mk[mk.question.isin(["after arrival", "after arrival, without DC", "heroin deaths before arrival"])].itertuples():
        held = [PLAIN[v.strip()] for v in x.model.split("~")[1].split("+") if v.strip() not in ("za", x.term)]
        out_ = "Log heroin deaths, three years before arrival" if x.question.startswith("heroin") else "Log synthetic-opioid rate, three years after arrival"
        rows.append({"Outcome": out_, "States": f"{int(x.n)}, without DC" if x.question.endswith("without DC") else int(x.n), "Term": PLAIN[x.term],
                     "Held": "; ".join(["arrival date"] * ("za" in x.model) + [h[0].lower() + h[1:] for h in held]) or "nothing",
                     "Estimate (95% CI)": ci(x.b, x.lo, x.hi), "p": pv(x.p)})
    t2 = pd.DataFrame(rows)
    g = lambda q, model: fe[(fe.question == q) & (fe.model == model)].iloc[0]
    n_all, share_h = g("records", "exhibits with fentanyl as a secondary drug"), g("records", "share whose primary drug is heroin")
    rows = []
    for q in ("2006", "2005-07"):
        reach, wpw = g(q, "states reached"), g(q, "of them white-powder")
        disp, arr = g(q, "dispensing 2009-11 per 100, median reached against not"), g(q, "arrival date, median reached against not")
        rank = g(q, "dispensing rank among the 49, median of the states reached")
        rows.append({"Years": q.replace("-", "–"), "States reached": f"{int(reach.value)}: {reach.note}", "White-powder": f"{int(wpw.value)}",
                     "Dispensing per 100, reached against others (p)": f"{disp.value:.0f} against {disp.other:.0f} ({pv(disp.p)})",
                     "Median dispensing rank of 49": f"{rank.value:.0f}",
                     "Arrival, reached against others (p)": f"{arr.value:.2f} against {arr.other:.2f} ({pv(arr.p)})"})
    t3 = pd.DataFrame(rows)
    after = g("2005-07", "synthetic-opioid rate after arrival, dispensing and arrival held: reached")
    by = dict((int(a), int(b)) for a, b in (p.split() for p in n_all.note.replace("by year: ", "").split(", ")))
    early = sum(v for k, v in by.items() if k < 2000)
    years = (f"{early} of them in {min(by)}–{str(max(k for k in by if k < 2000))[2:]}, then {by.get(2005, 0)} in 2005, "
             f"{by.get(2006, 0)} in 2006 and {by.get(2007, 0)} in 2007")
    return ["Heroin markets before fentanyl, from DEA's exhibit records. DEA's System to Retrieve Information from Drug Evidence "
            "(STRIDE) records drug exhibits that DEA and other agencies bought or seized, with the city, the date and the laboratory's "
            "results; Galenianos and Gavazza deposited the records for 1981–2007 with their study of retail drug markets, and we "
            "aggregate them by state. STRIDE records enforcement and is not a sample of the drugs sold. Heroin exhibits carry a code "
            "for the source region whose chemical signature they match, and the deposit gives the codes without a legend. We read the "
            "codes against DEA's Domestic Monitor Program reports, which name each origin in words. Of the program's "
            f"{int(first.dmp_exhibits):,} exhibits in STRIDE, {int(first.dmp_coded):,} carry a code; over {int(first.city_years)} "
            f"cities and years in {first.years.replace(' ', ', ')}, with five or more classified exhibits on each side, each code family "
            "matches one origin in the reports, as the first table shows. Codes HUN and INS, and the reports' unknown and inconclusive "
            "exhibits, are left out as unclassified.", "", md(t1), "",
            "With the codes read, the share of origin-coded heroin exhibits of South American origin in 2000–07 measures each state's "
            f"white-powder market directly, for the {int(cov.b)} states with ten or more such exhibits. The share was a median "
            f"{wp.b:.2f} in the states the paper codes as white-powder markets and {nw.b:.2f} in the others (Spearman "
            f"{rho_c.b:.2f}), and it was unrelated to dispensing in 2009–11 (Spearman {format(rho_d.b, '.2f').replace('-', '–')}). "
            "Price per pure gram and purity "
            f"come from DEA's heroin purchases in the {int(cov.lo)} states with 20 or more, each against its year's national median. "
            "The table relates each measure to the synthetic-opioid rate over the three years after arrival, and the South American "
            "share to heroin deaths before arrival. Each model is a linear regression with robust standard errors.", "", md(t2), "",
            f"Fentanyl appears as a secondary drug in {int(n_all.value)} exhibits, {years}; {share_h.value:.0%} of all of them are "
            "heroin. The exhibits of 2005–07 coincide with the episode CDC reported for April 2005 to March 2007 (CDC 2008; appendix "
            "A3). The table compares the states the episode reached with the other states. With dispensing and arrival held, the "
            "synthetic-opioid rate over the three years after arrival in the states reached in 2005–07 was "
            f"{ci(after.value, after.lo, after.hi)} on the log scale.", "", md(t3), ""]


REVIEW_TERMS = {"lrx_pre:anyill": "Log prescribing × illicit supply", "lrx_pre": "Log prescribing", "lgdp": "Log GDP per capita",
                "lrx": "Log dispensing", "za": "Arrival date", "white": "White-powder heroin market", "triplicate": "Triplicate state",
                "named": "Share of drug deaths naming a drug", "loxy": "Log oxycodone shipped per person, 2008–09", "lhyd": "Log hydrocodone shipped per person, 2008–09", "lalp": "Log OxyContin misuse rate, 2004–09", "rho": "Spearman correlation", "ratio": "Ratio", "rate": "Rate",
                "difference": "Deaths per 100 000 a year", "slope after less slope before": "Slope after arrival less slope before fentanyl",
                "range of estimates": "Range of estimates", "prescribing to mediator": "Log dispensing to the heroin measure",
                "mediator to rate": "Heroin measure to the rate after arrival", "indirect": "Through the heroin measure",
                "direct": "Log dispensing, heroin measure held", "lrx_x_after": "Log dispensing × share after arrival",
                "lrx_x_2008-10": "Log dispensing × 2008–10", "lrx_x_2011-13": "Log dispensing × 2011–13",
                "lrx_x_2014-16": "Log dispensing × 2014–16", "lrx_x_2017-19": "Log dispensing × 2017–19", "share": "Share", "p": "p"}


def review_table(k, ratio=False):
    def est(x):
        if pd.isna(x.b):
            return f"{x.lo:.2f} to {x.hi:.2f}".replace("-", "–")
        if pd.isna(x.lo):
            return f"{x.b:.2f}".replace("-", "–")
        return ci(x.b, x.lo, x.hi) if not pd.isna(x.hi) else f"{x.b:.2f}".replace("-", "–")
    cap = lambda s: s[0].upper() + s[1:]
    t = pd.DataFrame({"Check": [cap(c).replace("-", "–") for c in k.check], "Sample or variant": [cap(str(s)).replace("-", "–") for s in k["sample"]],
                      "Term": [REVIEW_TERMS[x] for x in k.term], "Estimate (95% CI)": [est(x) for x in k.itertuples()],
                      "p": [pv(x) for x in k.p], "n": ["" if pd.isna(x) else str(int(x)) for x in k.n]})
    if ratio:
        t["Mortality ratio, 75th against 25th percentile of dispensing (95% CI)"] = [
            n.split("dispensing ")[1].split(";")[0].replace("-", "–") if isinstance(n, str) and "ratio at" in n else "" for n in k.note]
    return md(t)


def review(out):
    """Blocks from code/46, the checks an outside replication and review of version 47 asked for."""
    r = pd.read_csv(out / "review_checks.csv")
    g = lambda part, text: r[(r.part == part) & r.check.str.contains(text, regex=False)]
    row = lambda part, text, sample, term=None: one(r[(r.part == part) & r.check.str.contains(text, regex=False) & r["sample"].str.contains(sample, regex=False)
                                                      & (True if term is None else r.term.eq(term))], text + sample)
    # A5: the UK's coding
    uk = g("A", "United Kingdom, WHO file").set_index("sample")
    a5 = [f"In the UK's WHO counts, narcotic-coded deaths fell from {int(uk.loc['2019'].b)} in 2019 to {int(uk.loc['2021'].b)} in 2021 while all drug "
          f"poisoning rose from {int(uk.loc['2019'].lo)} to {int(uk.loc['2021'].lo)}, so the share coded to narcotics fell from {uk.loc['2019'].hi:.0%} to "
          f"{uk.loc['2021'].hi:.0%}. The UK's narcotic-poisoning rate in 2019–21 and its change are lower for that shift in coding.", ""]
    # A7: countries
    e = row("A", "supply, change in narcotic poisoning", "without the five eastern")
    pc = row("A", "supply, change in narcotic poisoning", "post-communist term")
    w = row("A", "supply, change in narcotic poisoning", "weighted by population")
    ab, abe = row("A", "absolute change", "all countries"), row("A", "absolute change", "without the five eastern")
    su, asl = row("A", "change in suicide", "without the five eastern"), row("A", "change in assault", "without the five eastern")
    rnd, loo, fl = row("A", "randomisation", "all countries"), row("A", "leaving one supply country out", "nine fits"), row("A", "smallest p the design allows", "15 heaviest")
    kc = g("A", "constant added").set_index("sample")
    k0, k25 = kc.loc["constant 0"], kc.loc["constant 0.25"]
    gn, gd = row("A", "log narcotic poisoning 2019-21 on log prescribing", "51", "lrx_pre"), row("A", "log all drug poisoning 2019-21 on log prescribing", "51", "lrx_pre")
    rn = row("A", "narcotic poisoning 2019-21, ratio at the 75th", "51")
    top = row("A", "the 13 heaviest prescribers without a market", "13")
    sn, sd = row("A", "Spearman of prescribing with narcotic poisoning 2019-21", "51"), row("A", "Spearman of prescribing with all drug poisoning 2019-21", "51")
    fn, fd = row("A", "log narcotics with Selection B's F codes 2019-21", "51", "lrx_pre"), row("A", "log drug poisoning with the UK's F codes 2019-21", "51", "lrx_pre")
    fn0, fd0 = row("A", "log narcotics with Selection B's F codes 2010-12", "51", "lrx_pre"), row("A", "log drug poisoning with the UK's F codes 2010-12", "51", "lrx_pre")
    fr = row("A", "narcotics with Selection B's F codes 2019-21, ratio at the 75th", "51")
    a7 = ["An outside replication and review of this paper asked for the checks that follow. Five of the nine countries with illicit supply are in "
          "eastern Europe, where prescribing was low and deaths from narcotic poisoning, suicide and assault fell or held after 2010. Without "
          f"those five, the interaction of prescribing with illicit supply is {ci(e.b, e.lo, e.hi)} for narcotic poisoning, {ci(su.b, su.lo, su.hi)} for "
          f"suicide and {ci(asl.b, asl.lo, asl.hi)} for assault: four western markets cannot estimate it. With a post-communist term and its "
          f"interaction with prescribing added, it is {ci(pc.b, pc.lo, pc.hi)}; weighted by population, {ci(w.b, w.lo, w.hi)}. On the absolute change "
          f"in deaths per 100 000 it is {ci(ab.b, ab.lo, ab.hi)}, and {ci(abe.b, abe.lo, abe.hi)} without the five. Leaving one supply country out, it "
          f"ranges from {loo.lo:.2f} to {loo.hi:.2f}, and its lower limit falls below zero without "
          f"{loo.note.split('zero without ')[1].replace(', United States of America', ' or the USA')}. Shuffling the nine supply labels across the 60 countries gives "
          f"p={rnd.p:.3f}. Among the 15 heaviest prescribers, the level contrast of two countries against 13 gives p={fl.b:.3f}, which is the smallest "
          "value that design allows: it restates that the USA and Canada rank first and second. The change is a log ratio with 0.05 per 100 000 "
          f"added to each rate; the change contrast gives p={k0.p:.3f} with nothing added and p={k25.p:.3f} with 0.25 added.", "",
          md_cap(review_table(pd.concat([g("A", "interaction"), g("A", "level contrast"), g("A", "constant added")]))), "",
          f"Among the 51 countries without a market, mortality in 2019–21 rose with prescribing: Spearman {sn.b:.2f} for narcotic poisoning and "
          f"{sd.b:.2f} for all drug poisoning. With GDP held, the slope of log mortality on log prescribing is {ci(gn.b, gn.lo, gn.hi)} and "
          f"{ci(gd.b, gd.lo, gd.hi)}, a narcotic-poisoning rate {rn.b:.1f} times as high ({rn.lo:.1f} to {rn.hi:.1f}) at the 75th percentile of "
          f"prescribing as at the 25th. The levels stayed far below North America's: the 13 heaviest prescribers without a market had a median of "
          f"{top.b:.1f} per 100 000, from {top.lo:.2f} to {top.hi:.2f}, against {top.note.split('; ')[1].split()[-1]} in the USA and "
          f"{top.note.split('; ')[0].split()[-1]} in Canada. The gradient holds when the deaths that some countries code to the F codes for drug "
          "use are counted, as in the table of F codes above: with GDP held, the slope is "
          f"{ci(fn.b, fn.lo, fn.hi)} for narcotics with Selection B's F codes and {ci(fd.b, fd.lo, fd.hi)} for all drug poisoning with the UK's F "
          f"codes, a rate {fr.b:.1f} times as high ({fr.lo:.1f} to {fr.hi:.1f}) at the 75th percentile of prescribing as at the 25th on the first. "
          f"In 2010–12 the same slopes were {ci(fn0.b, fn0.lo, fn0.hi)} and {ci(fd0.b, fd0.lo, fd0.hi)}.", "",
          md_cap(review_table(g("A", "countries without a market"))), ""]
    iq = "IQVIA sales of all opioid analgesics"
    ov, isp = row("A", f"ranking on {iq}", "44", "count"), row("A", f"ranking on {iq}", "44", "rho")
    imk = row("A", f"15 heaviest on {iq}", "15", "count")
    ilv = row("A", "in 2019-21, USA and Canada against the rest", "15")
    ich = row("A", "MME per 1000 a day in 2015 (Ju and colleagues): median change", "15")
    came = ov.note.split("; out: ")[0].replace("in: ", "").replace(", ", " and ")
    lux = ov.note.split("Luxembourg ranked ")[1]
    mk = imk.note.replace("United States of America", "the USA").replace("United Kingdom", "the United Kingdom").split(", ")
    a7 += ["INCB's figures leave out tramadol, which is not under international control. The paper's ranking in defined doses counts tilidine, "
           "but the ranking in morphine equivalents leaves it out, since it has no CDC morphine factor. Ju and colleagues (reference 27) give each country's "
           "sales of every opioid analgesic, tramadol and tilidine included, in morphine equivalents for 2015, from IQVIA's pharmaceutical "
           f"sales data. Of the {ov.n:.0f} countries both sources cover, the 15 heaviest on that measure include {ov.b:.0f} of the paper's 15: "
           f"Iceland is not covered and Luxembourg ranks {lux}th, and {came} take their places. The two rankings correlate {isp.b:.2f}. Among "
           f"those 15, the same {['no', 'one', 'two', 'three', 'four', 'five', 'six'][int(imk.b)]} countries had a market by 2019, {', '.join(mk[:-1])} and {mk[-1]}, and the contrasts give the paper's "
           f"p values: p={ilv.p:.3f} for the level in the USA and Canada against the other 13, and p={ich.p:.2f} for the change with a market "
           "against without. With the same sales data, Jayawardana and colleagues (EClinicalMedicine 2021; 42: 101198) put Germany first in 2009, ahead of the USA and Canada.", ""]
    # A8: states
    gs, gsd = row("B", "against all drug poisoning in 2008-10", "49 states"), row("B", "against all drug poisoning in 2008-10", "without DC")
    go, ch = row("B", "against 2008-10, state counts", "49 states"), row("B", "zero is a rise in proportion", "49 states")
    pr, wt, lo1 = row("B", "if the slope after arrival equalled", "49"), row("B", "weighted by population", "49"), row("B", "leaving one state out", "49 fits")
    sp = row("B", "with a Fisher interval", "49")
    y1, y2 = row("B", "around the arrival year", "year before arrival against two"), row("B", "around the arrival year", "arrival year against the year before")
    pz, pw_, tz = row("B", "dates moved three years earlier", "49", "za"), row("B", "dates moved three years earlier", "49", "white"), row("B", "the paper's dates", "49", "za")
    nm_, na_, nl = row("B", "median and range across states", "49"), row("B", "name a drug, 2014-20: Spearman with arrival date", "49"), row("B", "the share naming a drug held", "49", "lrx")
    rf = "exposure to OxyContin's reformulation"
    ox_rx, ox_a = row("B", f"{rf}, log oxycodone grams shipped per person in 2008-09: Spearman with dispensing", "49"), \
        row("B", f"{rf}, log oxycodone grams shipped per person in 2008-09: Spearman with arrival date", "49")
    held = "synthetic-opioid rate in years 1-3 after arrival on log dispensing, arrival and " + rf
    ox_l, ox_ld, ox_o = row("B", held, "49 states", "lrx"), row("B", held, "without DC", "lrx"), row("B", held, "49 states", "loxy")
    ox_od = row("B", "all drug poisoning, log rate in years 1-3 after arrival, on log dispensing with arrival and " + rf, "49", "loxy")
    hy_a = row("B", "log hydrocodone grams shipped per person in 2008-09: Spearman with arrival date", "49")
    to_a = row("B", "log oxycodone and hydrocodone together", "49")
    ox_w, wh_w = row("B", "arrival date on " + rf, "49", "loxy"), row("B", "arrival date on " + rf, "49", "white")
    hy_w = row("B", "arrival date on log hydrocodone", "49", "lhyd")
    wi = "grams shipped per person in 2008-09: Spearman with arrival date within each form of heroin market"
    ox_in, hy_in = row("B", "log oxycodone " + wi, "27 white"), row("B", "log hydrocodone " + wi, "27 white")
    ox_out, hy_out = row("B", "log oxycodone " + wi, "22 other"), row("B", "log hydrocodone " + wi, "22 other")
    al = "Alpert, Powell and Pacula's exposure to the reformulation"
    al_rx, al_a, al_ox = (row("B", f"{al}, log OxyContin misuse rate 2004-09 (NSDUH): Spearman with {x}", "49") for x in
                          ("dispensing", "arrival date", "oxycodone shipped"))
    al_w = row("B", "arrival date on " + al, "49", "lalp")
    alh = "synthetic-opioid rate in years 1-3 after arrival on log dispensing, arrival and " + al
    al_l, al_ld, al_o = row("B", alh, "49 states", "lrx"), row("B", alh, "without DC", "lrx"), row("B", alh, "49 states", "lalp")
    al_od = row("B", "all drug poisoning, log rate in years 1-3 after arrival, on log dispensing with arrival and " + al, "49", "lalp")
    a8 = ["The same review asked what the state estimate rules out. If fentanyl multiplied the deaths of a population that prescribing had "
          "enlarged, the slope of mortality on dispensing after arrival would equal the slope before fentanyl, and mortality at the 75th "
          f"percentile of dispensing would be {pr.b:.2f} times that at the 25th; if supply alone set the rise, the slope would fall towards zero. "
          f"The synthetic-opioid slope after arrival less the 2008–10 slope of all drug poisoning is {ci(gs.b, gs.lo, gs.hi)}, and {ci(gsd.b, gsd.lo, gsd.hi)} "
          f"without the District of Columbia. On all drug poisoning for both periods, from counts by state, the difference is {ci(go.b, go.lo, go.hi)}, "
          f"and the change from the three years before arrival to the three after it has a slope of {ci(ch.b, ch.lo, ch.hi)}, where zero is a rise in "
          "proportion to the earlier level. The state estimates do not separate the two readings. "
          f"Weighted by population the main estimate is {ci(wt.b, wt.lo, wt.hi)}; leaving one state out it ranges from {lo1.lo:.2f} to {lo1.hi:.2f}, "
          f"the highest being the one without the District. The correlation of dispensing with arrival date, {sp.b:.2f}, has an interval of "
          f"{sp.lo:.2f} to {sp.hi:.2f}, so a moderate association is not excluded.".replace("-0.", "–0."), "",
          "Arrival is dated from laboratory reports, which may follow deaths. The synthetic-opioid death rate in the year before the arrival year "
          f"was a median {y1.b:.1f} times that of two years before, and in the arrival year {y2.b:.1f} times that of the year before: deaths were "
          "already rising when the laboratories' share crossed the threshold, so the date marks a point on the rise and not its start. With every "
          f"date moved three years earlier, the arrival term falls from {tz.b:.2f} to {pz.b:.2f}, while the white-powder term stays at "
          f"{ci(pw_.b, pw_.lo, pw_.hi)}: white-powder states had more synthetic-opioid deaths before their dated arrival too. The share of drug deaths "
          f"that name a drug, a median {nm_.b:.0%} in 2014–20 and from {nm_.lo:.0%} to {nm_.hi:.0%}, was higher in states reached earlier "
          f"(Spearman {na_.b:.2f}); with it held, the main estimate is {ci(nl.b, nl.lo, nl.hi)}.".replace("-0.", "–0."), "",
          "The review asked for exposure to OxyContin's reformulation of 2010 as a rival. Measured as Evans, Lieber and Power measured it, by "
          f"oxycodone shipped per person in 2008–09, it correlates {ox_rx.b:.2f} with dispensing. With it held, the main estimate is "
          f"{ci(ox_l.b, ox_l.lo, ox_l.hi)}, and {ci(ox_ld.b, ox_ld.lo, ox_ld.hi)} without the District of Columbia; the oxycodone term is "
          f"{ci(ox_o.b, ox_o.lo, ox_o.hi)}, and on all drug poisoning after arrival {ci(ox_od.b, ox_od.lo, ox_od.hi)}. The amount prescribed did not "
          f"predict arrival, but its mix did: states that shipped more oxycodone were reached earlier, Spearman {ox_a.b:.2f}, and states that shipped "
          f"more hydrocodone later, {hy_a.b:.2f}, while the two together give {to_a.b:.2f}. Oxycodone was heaviest in the East, where heroin was sold "
          f"as white powder; with the market's form held, each log unit of oxycodone brings arrival {abs(ox_w.b):.1f} years earlier, with an "
          f"interval from {abs(ox_w.lo):.1f} years earlier to {ox_w.hi:.2f} later and p={ox_w.p:.3f}, against {abs(wh_w.b):.1f} years earlier for a "
          f"white-powder market, and each log unit of hydrocodone brings it {hy_w.b:.1f} years later, {hy_w.lo:.1f} to {hy_w.hi:.1f}, p={hy_w.p:.3f}. "
          f"The link was clearest within the white-powder markets, where the Spearman correlations are {ox_in.b:.2f} for oxycodone, p={ox_in.p:.3f}, "
          f"and {hy_in.b:.2f} for hydrocodone, p={hy_in.p:.3f}; in the other 22 states they are {ox_out.b:.2f} and {hy_out.b:.2f}, with p of "
          f"{ox_out.p:.2f} and {hy_out.p:.2f}.".replace("-0.", "–0."), "",
          "Alpert, Powell and Pacula measured exposure to the reformulation by each state's rate of OxyContin misuse in 2004–09, from the "
          "National Survey on Drug Use and Health, as their replication files give it (openICPSR project 114713). That rate correlates "
          f"{al_rx.b:.2f} with dispensing and {al_ox.b:.2f} with oxycodone shipped. With it held, the main estimate is {ci(al_l.b, al_l.lo, al_l.hi)}, "
          f"and {ci(al_ld.b, al_ld.lo, al_ld.hi)} without the District of Columbia; the misuse term is {ci(al_o.b, al_o.lo, al_o.hi)}, and on all "
          f"drug poisoning after arrival {ci(al_od.b, al_od.lo, al_od.hi)}. States with more misuse were reached somewhat earlier, Spearman "
          f"{al_a.b:.2f} and p={al_a.p:.3f}; with the market's form held, each log unit of misuse brings arrival {abs(al_w.b):.1f} years earlier, "
          f"with an interval from {abs(al_w.lo):.1f} years earlier to {al_w.hi:.1f} later and p={al_w.p:.2f}.".replace("-0.", "–0."), "",
          md_cap(review_table(r[(r.part == "B") & ~r.check.str.contains("mediation|triplicate")])), ""]
    # A9: the triplicate gaps on one scale
    t08, tsyn, tod = row("B", "triplicate states against the rest", "2008-10"), row("B", "triplicate states against the rest", "synthetic-opioid rate"), \
        row("B", "triplicate states against the rest", "all drug poisoning, years 1-3")
    a9 = ["The triplicate gaps by window are changes against 1995–98, and the difference after arrival is a difference in level, so the two are not on "
          f"one scale. In levels, the triplicate states' log all drug poisoning rate was {ci(t08.b, t08.lo, t08.hi)} against the rest in 2008–10. After "
          f"arrival the difference is {ci(tsyn.b, tsyn.lo, tsyn.hi)} for synthetic opioids and {ci(tod.b, tod.lo, tod.hi)} for all drug poisoning; "
          "neither interval excludes the earlier gap.", "", md_cap(review_table(g("B", "triplicate states against the rest"))), ""]
    # A10: counties
    five = "hidden counts at five: log dispensing by the share of the window after arrival"
    nw, e17, stk = row("C", five, "without dispensing-by-window"), row("C", five, "states reached by 2017"), row("C", five, "stacked")
    main5 = row("C", five, "the paper's model")
    imp = "multiply imputed from the model"
    mn, m17, mst = row("C", imp, "the paper's model"), row("C", imp, "states reached by 2017"), row("C", imp, "stacked")
    imt = "multiply imputed to the state totals"
    tn, t17, tst = row("C", imt, "the paper's model"), row("C", imt, "states reached by 2017"), row("C", imt, "stacked")
    share = lambda x: float(x.note.split("share of the variance from imputation ")[1].split(";")[0])
    rt = lambda x: x.note.split("dispensing ")[1].split(";")[0].replace("-", "–")
    gw = g("C", "within-state dispensing gradient").set_index("term")
    uw, ww = row("C", "change in all drug poisoning", "unweighted"), row("C", "change in all drug poisoning", "weighted by population")
    a10 = ["The review asked how far the county estimate depends on its design. The model holds dispensing-by-window effects fixed, so it is "
           "identified by the different dates at which states were reached, and states already reached serve as controls. Without those effects the "
           f"ratio is {rt(nw)}; on the 31 states reached by 2017 it is {rt(e17)}; and in a stacked design, where each group of states reached within "
           f"the panel is set only against the states reached in 2020–21, it is {rt(stk)}. The review also asked for WONDER's hidden counts to be "
           "imputed rather than filled at five. Each hidden count was drawn from a Poisson with the model's fitted mean, truncated to one to nine, and "
           "the model refitted, twenty times over after two steps to settle. In a second version, each state's hidden counts in a window were drawn "
           "together so that they sum to the state's hidden deaths, its total in WONDER's state file less its visible counties, with hidden counties "
           "outside the panel drawn at the state's rate. Pooled by Rubin's rules, the ratio in the paper's model is "
           f"{rt(mn)} from the model alone and {rt(tn)} with the state totals; on the states reached by 2017, {rt(m17)} and {rt(t17)}; in the stacked "
           f"design, {rt(mst)} and {rt(tst)}; against {rt(main5)}, {rt(e17)} and {rt(stk)} with counts at five. Imputation adds at most "
           f"{max(share(x) for x in (mn, m17, mst, tn, t17, tst)):.0%} to the variance, and the paper's model agrees with the censored Poisson fit above, "
           "in which a hidden count is known only to lie between one and nine. The within-state gradient of overdose mortality on "
           f"dispensing, against 2005–07, was {gw.loc['lrx_x_2008-10'].b:.2f} in 2008–10, {gw.loc['lrx_x_2011-13'].b:.2f} in 2011–13, "
           f"{gw.loc['lrx_x_2014-16'].b:.2f} in 2014–16 and {gw.loc['lrx_x_2017-19'].b:.2f} in 2017–19: it rose before fentanyl and fell back as "
           f"fentanyl spread. The change of {ww.b:.1f} deaths per 100 000 a year is weighted by population; unweighted, it is {ci(uw.b, uw.lo, uw.hi, 1)}.", "",
           md_cap(review_table(r[r.part == "C"], ratio=True)), ""]
    # A12: mediation through heroin
    i1, i9 = row("B", "mediation: prescribing to the growth", "at 1", "indirect"), row("B", "mediation: prescribing to the growth", "at 9", "indirect")
    a12 = ["Prescribing predicted the growth of heroin deaths before arrival, so its effect could run through heroin. With arrival held, the part of "
           f"the prescribing slope that runs through that growth is {ci(i1.b, i1.lo, i1.hi)} with hidden counts at one and {ci(i9.b, i9.lo, i9.hi)} at nine, "
           "by a percentile bootstrap of states: the path is open, and these data neither establish nor exclude it.", "",
           md_cap(review_table(g("B", "mediation"))), ""]
    return {"A5": a5, "A7": a7, "A8": a8, "A9": a9, "A10": a10, "A12": a12}


T_INT = "lrx_pre:anyill"


def md_cap(table):
    return table


def sections(out):
    out = pathlib.Path(out)
    r = pd.read_csv(out / "further_checks.csv", dtype={"item": str})
    s = {"A5": scotland(out), "A7": countries(out, r) + dose_range(out), "A8": states_absolute(r) + stride(out), "A9": arrival_dates(r),
         "A10": counties(r) + distress_counties(out), "A12": heroin(out)}
    for k, block in review(out).items():
        s[k] = s[k] + block
    return s
