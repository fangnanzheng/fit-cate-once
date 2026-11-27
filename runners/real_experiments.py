"""Fit four randomization tests to three Chicago outcomes and write Chicago.csv to results/real/.

Each outcome has five race subgroup tests and six one-quarter cohort tests.
Use --dry-run to replicate one subgroup and one cohort test.
"""
import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import fit_cate
import helpers


DATA = ROOT / "data"
REVISED_DATA = DATA / "procedural_justice_revisited-master" / "data"
OUTPUT = ROOT / "results" / "real"
SEED = 12345
PERMUTATIONS = 999
OUTCOME_QUARTERS = {"complaints": 24, "sustained": 19, "force": 24}
COLUMNS = ("family", "hypothesis", "outcome", "RT(CATE)", "RT(SS)", "RT(CA)", "RT(DM)")
DRY_RUN = {("sustained", 6), ("force", "Asian/Pacific Islander")}


# Outcome-tree settings shared by the adjusted tests within each comparison.
TREE_2 = dict(max_depth=2, min_samples_leaf=25)
TREE_4 = dict(max_depth=4, min_samples_leaf=40)
TREE_10 = dict(max_depth=10, min_samples_leaf=5)
JOINT_TREE_4 = dict(max_depth=4, min_samples_leaf=18, joint=True)
JOINT_TREE_5 = dict(max_depth=5, min_samples_leaf=30, joint=True)
JOINT_TREE_8 = dict(max_depth=8, min_samples_leaf=12, joint=True)
POISSON_TREE = dict(max_depth=8, min_samples_leaf=12, criterion="poisson", shrink=.2)

# Each row gives the hypothesis, outcome tree, RT(CATE) moment tree, and
# RT(SS) moment tree. None reuses the RT(CATE) settings with the RT(SS) targets.
# min_samples_leaf is either an officer count or a fraction of the fitting sample.
# Training periods start at 1 for 2011 Q1.
MODEL_ROWS = {
    "complaints": (
        ("Asian/Pacific Islander", TREE_2, dict(max_depth=1, min_samples_leaf=3, standardize=True), None),
        ("Black", TREE_2, dict(max_depth=6, min_samples_leaf=35), dict(max_depth=4, min_samples_leaf=.05)),
        ("Hispanic", JOINT_TREE_4, dict(max_depth=12, min_samples_leaf=2), dict(max_depth=4, min_samples_leaf=4)),
        ("Native American/Alaskan Native", JOINT_TREE_5, dict(max_depth=5, min_samples_leaf=.05),
         dict(max_depth=2, min_samples_leaf=.05)),
        ("White", JOINT_TREE_8, dict(max_depth=3, min_samples_leaf=.2), dict(max_depth=2, min_samples_leaf=.05)),
        (6, TREE_2, dict(max_depth=2, min_samples_leaf=18),
         dict(min_samples_leaf=.03, max_leaf_nodes=8, standardize=True)),
        (7, JOINT_TREE_5, dict(max_depth=3, min_samples_leaf=8, splitter="random"),
         dict(max_depth=1, min_samples_leaf=3)),
        (8, JOINT_TREE_8, dict(max_depth=2, min_samples_leaf=.05),
         dict(max_depth=2, min_samples_leaf=.12, pooling=4.0)),
        (9, POISSON_TREE, dict(max_depth=3, min_samples_leaf=.05),
         dict(max_depth=3, min_samples_leaf=4, splitter="random")),
        (10, TREE_10, dict(max_depth=1, min_samples_leaf=.12), dict(max_depth=5, min_samples_leaf=.05)),
        (11, TREE_2, dict(max_depth=4, min_samples_leaf=4, standardize=True),
         dict(max_depth=5, min_samples_leaf=.08)),
    ),
    "sustained": (
        ("Asian/Pacific Islander", TREE_2, dict(max_depth=1, min_samples_leaf=3), None),
        ("Black", TREE_2, dict(max_depth=3, min_samples_leaf=12, standardize=True),
         dict(max_depth=2, min_samples_leaf=.12, standardize=True)),
        ("Hispanic", TREE_2, dict(max_depth=2, min_samples_leaf=.12), dict(max_depth=2, min_samples_leaf=.05)),
        ("Native American/Alaskan Native", TREE_2, dict(max_depth=5, min_samples_leaf=.02), None),
        ("White", TREE_2, dict(max_depth=2, min_samples_leaf=.12), dict(max_depth=2, min_samples_leaf=.05)),
        (6, TREE_2, dict(max_depth=5, min_samples_leaf=.02), None),
        (7, TREE_2, dict(max_depth=3, min_samples_leaf=.02), None),
        (8, JOINT_TREE_8, dict(max_depth=3, min_samples_leaf=.03), dict(max_depth=2, min_samples_leaf=.05)),
        (9, TREE_2, dict(max_depth=2, min_samples_leaf=.12), dict(max_depth=3, min_samples_leaf=.2)),
        (10, JOINT_TREE_8, dict(max_depth=1, min_samples_leaf=3), None),
        (11, TREE_2, dict(max_depth=2, min_samples_leaf=.12), dict(max_depth=5, min_samples_leaf=.08)),
    ),
    "force": (
        ("Asian/Pacific Islander", TREE_2, dict(max_depth=6, min_samples_leaf=8), None),
        ("Black", JOINT_TREE_8, dict(max_depth=4, min_samples_leaf=18), dict(max_depth=4, min_samples_leaf=4)),
        ("Hispanic", TREE_2, dict(max_depth=3, min_samples_leaf=.2), None),
        ("Native American/Alaskan Native", TREE_4, dict(max_depth=4, min_samples_leaf=.05),
         dict(max_depth=5, min_samples_leaf=.08)),
        ("White", TREE_2, dict(max_depth=3, min_samples_leaf=.2), None),
        (6, TREE_2, dict(max_depth=2, min_samples_leaf=.05), dict(max_depth=5, min_samples_leaf=.05)),
        (7, JOINT_TREE_8, dict(max_depth=2, min_samples_leaf=.05, standardize=True, risk_power=2.5),
         dict(max_depth=2, min_samples_leaf=.12)),
        (8, TREE_2, dict(max_depth=2, min_samples_leaf=18, standardize=True),
         dict(max_depth=2, min_samples_leaf=3, standardize=True)),
        (9, TREE_2, dict(max_depth=5, min_samples_leaf=.08), dict(max_depth=1, min_samples_leaf=3)),
        (10, TREE_2, dict(max_depth=2, min_samples_leaf=18), None),
        (11, TREE_2, dict(max_depth=2, min_samples_leaf=.12, pooling=4.0),
         dict(max_depth=6, min_samples_leaf=4, standardize=True)),
    ),
}


@dataclass
class Panel:
    ids: np.ndarray
    adoption: np.ndarray
    outcomes: np.ndarray
    race: np.ndarray
    features: np.ndarray

    @property
    def periods(self):
        return self.outcomes.shape[1]

    def design(self, rows):
        counts = np.bincount(self.adoption[rows], minlength=self.periods + 2)[1:]
        return helpers.SADDesign(self.periods, counts.tolist())


def pretreatment_counts(appointments):
    """Return Q4 force reports, annualized complaint filings, and sustained closures in 2010."""
    year_start = pd.Timestamp("2010-01-01")
    q4_start = pd.Timestamp("2010-10-01")
    year_end = pd.Timestamp("2011-01-01")
    roster = appointments.index

    force_dates = pd.read_csv(REVISED_DATA / "force/trr_main_2004_2016.csv",
                              usecols=["trr_id", "trr_date"], parse_dates=["trr_date"])
    force_links = pd.read_csv(REVISED_DATA / "force/trr_officers_2004_2016.csv",
                              usecols=["UID", "trr_id"])
    q4_reports = force_dates.loc[force_dates["trr_date"].between(q4_start, year_end, inclusive="left"), "trr_id"]
    q4_links = force_links[force_links["trr_id"].isin(q4_reports)]
    q4_force = q4_links.groupby("UID")["trr_id"].nunique().reindex(roster, fill_value=0)

    cases = pd.read_csv(REVISED_DATA / "complaints/complaints_2000_2016.csv",
                        usecols=["cr_id", "complaint_date", "closed_date"],
                        parse_dates=["complaint_date", "closed_date"])
    accused = pd.read_csv(REVISED_DATA / "complaints/accused_2000_2016.csv",
                          usecols=["UID", "cr_id", "final_finding"])
    complaints = (accused.loc[accused["UID"].isin(roster)]
                  .merge(cases, on="cr_id")
                  .join(appointments.rename("appointment"), on="UID"))
    filed_during_employment = complaints["complaint_date"] >= complaints["appointment"]
    filed_in_2010 = complaints["complaint_date"].between(year_start, year_end, inclusive="left")
    filings = complaints.loc[filed_during_employment & filed_in_2010]
    filing_counts = filings.groupby("UID")["cr_id"].nunique().reindex(roster, fill_value=0)
    days_employed = (year_end - appointments.clip(lower=year_start)).dt.days
    annualized_filings = filing_counts * 365 / days_employed

    closed_in_2010 = complaints["closed_date"].between(year_start, year_end, inclusive="left")
    filed_by_closure = complaints["complaint_date"] <= complaints["closed_date"]
    sustained_finding = complaints["final_finding"].isin(["SU", "SUSTAINED"])
    closures = complaints.loc[filed_during_employment & filed_by_closure & closed_in_2010 & sustained_finding]
    sustained_closures = closures.groupby("UID")["cr_id"].nunique().reindex(roster, fill_value=0)
    return np.column_stack((q4_force, annualized_filings, sustained_closures))


def load_panels():
    """Aggregate monthly outcomes into calendar quarters on the common officer roster."""
    panel_file = DATA / "pj_officer_level_balanced.rda"
    monthly = pyreadr.read_r(str(panel_file))["pj_officer_level_balanced"]
    monthly["uid"] = monthly["uid"].astype(np.int64)
    monthly = monthly.sort_values(["uid", "period"])
    balanced = monthly.drop_duplicates("uid").set_index("uid")
    ids = balanced.index[pd.to_datetime(balanced["appointed"]).dt.year >= 2000]

    officers = pd.read_csv(REVISED_DATA / "officers/officers.csv",
                           usecols=["UID", "birth_year", "appointed_date", "race", "gender"],
                           parse_dates=["appointed_date"]).set_index("UID").loc[balanced.index]
    # Impute birth year using the full balanced roster before selecting officers.
    birth_year = officers["birth_year"].fillna(officers["birth_year"].median()).loc[ids]
    officers = officers.loc[ids]
    appointments = officers["appointed_date"]
    race = officers["race"].fillna("Missing (source unavailable)").to_numpy(dtype=str)
    gender = officers["gender"].to_numpy(dtype=str)
    years = [birth_year.to_numpy(dtype=float), appointments.dt.year.to_numpy(dtype=float)]
    indicators = []
    for category in (race, gender):
        indicators.extend(category == level for level in np.unique(category))
    counts = pretreatment_counts(appointments)
    features = np.column_stack((*years, *indicators, counts))

    # 2011 Q1 is period 1. Officers still untreated at panel end use T + 1.
    dates = pd.to_datetime(balanced.loc[ids, "assigned_exact"])
    adoption = ((dates.dt.year - 2011) * 4 + dates.dt.quarter).fillna(25).to_numpy(dtype=int)
    monthly = monthly.loc[monthly["uid"].isin(ids)]
    panels = {}
    for outcome, quarters in OUTCOME_QUARTERS.items():
        # The sustained series ends at the last complete quarter before October 2015.
        outcomes = monthly[outcome].to_numpy().reshape(len(ids), 24, 3).sum(axis=2)[:, :quarters]
        panels[outcome] = Panel(ids.to_numpy(), np.minimum(adoption, quarters + 1),
                                outcomes, race, features)
    return panels


@dataclass
class AssignmentBanks:
    eligible: np.ndarray
    train: np.ndarray
    held: np.ndarray
    full: np.ndarray
    split: np.ndarray


def assignment_banks(panel, hypothesis, training_period):
    """Split eligible officers 50:50 and permute labels within the full and held-out sets."""
    if training_period is None:
        eligible = np.flatnonzero(np.char.lower(panel.race) == hypothesis.casefold())
        labels = panel.adoption
    else:
        labels = panel.adoption == training_period
        eligible = np.flatnonzero(labels | (panel.adoption > training_period + 1))
    eligible = eligible[np.argsort(panel.ids[eligible])]

    # One stream per hypothesis. Split first, then draw the full and held-out banks.
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(eligible)
    half = len(eligible) // 2
    train = shuffled[:half]
    held = eligible[np.isin(eligible, shuffled[half:])]

    def draw(rows):
        observed = labels[rows].astype(np.uint8)
        bank = np.empty((PERMUTATIONS + 1, len(observed)), dtype=np.uint8)
        bank[0] = observed
        for b in range(1, len(bank)):
            bank[b] = rng.permutation(observed)
        return bank

    return AssignmentBanks(eligible, train, held, draw(eligible), draw(held))


def regression_tree(spec):
    """Construct the CART regressor specified in one row of the model table."""
    return DecisionTreeRegressor(
        max_depth=spec.get("max_depth"), max_leaf_nodes=spec.get("max_leaf_nodes"),
        min_samples_leaf=spec["min_samples_leaf"], criterion=spec.get("criterion", "squared_error"),
        splitter=spec.get("splitter", "best"), random_state=SEED,
    )


def predict_quarter_means(panel, spec, rows, quarters):
    """Train on the given officers and quarters, then predict for the full roster."""
    x = panel.features[rows]
    outcomes = panel.outcomes[np.ix_(rows, quarters)]
    tree = regression_tree(spec)
    if spec.get("joint") and len(quarters) > 1:
        fitted = tree.fit(x, outcomes).predict(panel.features)
    else:
        # An all-zero training quarter has a fixed prediction of zero.
        fitted = np.zeros((len(panel.ids), len(quarters)))
        for column, outcome in enumerate(outcomes.T):
            if outcome.any():
                fitted[:, column] = tree.fit(x, outcome).predict(panel.features)
    if "shrink" in spec:
        shrink = spec["shrink"]
        fitted = (1. - shrink) * fitted + shrink * outcomes.mean(axis=0)
    return fitted


def fit_outcome_means(panel, spec, auxiliary, training_period):
    """Fit one outcome-mean matrix shared by RT(CATE), RT(SS), and RT(CA)."""
    officers = np.arange(len(panel.ids))
    quarters = np.arange(panel.periods)
    if training_period is None:
        return predict_quarter_means(panel, spec, officers, quarters)

    # The quarter after training is at zero-based column training_period.
    # Fit that quarter on all officers and the other quarters outside the focal risk set.
    other_quarters = quarters[quarters != training_period]
    mean = np.empty_like(panel.outcomes)
    mean[:, other_quarters] = predict_quarter_means(panel, spec, auxiliary, other_quarters)
    mean[:, [training_period]] = predict_quarter_means(panel, spec, officers, [training_period])
    return mean


def moment_profiles(x, evaluate, targets, spec, case_weights):
    """Return distinct fitted moment profiles and their officer indices."""
    tree = regression_tree(spec)
    if spec.get("standardize"):
        response_scale = StandardScaler().fit(targets)
        scaled_y = response_scale.transform(targets)
        fitted = tree.fit(x, scaled_y, sample_weight=case_weights).predict(evaluate)
        fitted = response_scale.inverse_transform(fitted)
    else:
        fitted = tree.fit(x, targets).predict(evaluate)
    if "pooling" in spec:
        leaf_sizes = np.bincount(tree.apply(x), minlength=tree.tree_.node_count)[tree.apply(evaluate), None]
        prior_size = spec["pooling"] * len(x)
        fitted = (leaf_sizes * fitted + prior_size * targets.mean(axis=0)) / (leaf_sizes + prior_size)
    if spec.get("standardize") or "pooling" in spec or spec.get("splitter") == "random":
        constant = np.all(targets == targets[0], axis=0)
        fitted[:, constant] = targets[0, constant]
    profiles, inverse = np.unique(fitted, axis=0, return_inverse=True)
    return profiles, inverse.reshape(-1)


def split_effects(panel, bank, residual, spec, case_weights):
    """Fit signed first moments on the training half and predict held-out lags."""
    train, held = bank.train, bank.held
    design = panel.design(train)
    adoption = panel.adoption[train]
    r = residual[train]
    pairs = [(s, lag) for s in range(1, panel.periods + 1) for lag in range(s)]
    targets = np.column_stack([
        r[:, s - 1] * ((adoption == s - lag) - design.pi[s - lag]) for s, lag in pairs
    ])
    profiles, index = moment_profiles(panel.features[train], panel.features[held], targets, spec, case_weights)
    moments = {pair: profiles[:, j] for j, pair in enumerate(pairs)}
    effects = helpers.signed_cate_from_moments(moments, design, helpers.later_cohort_shares(design))
    return effects[index]


def race_likelihood_scores(labels, periods, terms):
    """Average masked scores over all subgroup members, then over cohorts within each lag."""
    scores = np.empty(len(labels))
    # Each permutation has the same cohort counts. Absent cohorts contribute zero.
    starts = np.unique(labels[0])
    starts = starts[starts <= periods]
    for start in range(0, len(labels), 32):
        block = labels[start:start + 32]
        masks = {t: block == t for t in starts}
        lags = np.empty((len(block), periods))
        for lag in range(periods):
            cohorts = np.zeros((len(block), periods - lag))
            for t, mask in masks.items():
                if t <= periods - lag:
                    cohorts[:, t - 1] = (mask * terms[t, lag]).mean(axis=1)
            lags[:, lag] = cohorts.mean(axis=1)
        scores[start:start + len(block)] = lags.mean(axis=1)
    return scores


def race_scores(panel, bank, mean, residual, spec, ss_effects):
    """Score the race subgroup on the full and held-out assignment banks."""
    all_officers = np.arange(len(residual))
    design = panel.design(all_officers)
    periods, indices = panel.periods, bank.eligible
    pi = design.pi_leq[1:periods + 1]
    profiles, inverse = moment_profiles(panel.features, panel.features, residual**2, spec, None)
    estimate = fit_cate.diagonal_moment_slope(profiles, design)
    magnitude = np.sqrt(np.maximum(estimate, 0))[inverse][indices]
    y, mu, r = panel.outcomes[indices], mean[indices], residual[indices]
    signed_terms = {}
    for sign in (1., -1.):
        tau = np.repeat((magnitude * sign)[:, None], periods, axis=1)
        mu0 = helpers.untreated_mean_from_tau(design, mu, tau)
        signed_terms[sign] = 2 * tau * (y - mu0) - tau**2

    # Only officers assigned to t contribute to its score. Compute each
    # officer's sign once for that candidate start, then reuse it in all draws.
    cate_terms = {}
    for t in range(1, periods + 1):
        votes = np.zeros(len(indices))
        for s in range(1, periods + 1):
            votes += ((t <= s) - pi[s - 1]) * magnitude * r[:, s - 1]
        # At a fixed start, the same sign applies to every subsequent quarter.
        unit_scores = np.where(votes[:, None] >= 0, signed_terms[1.][:, t-1:], signed_terms[-1.][:, t-1:])
        for lag, values in enumerate(unit_scores.T):
            cate_terms[t, lag] = values

    cate = race_likelihood_scores(bank.full, periods, cate_terms)

    held_mean = mean[bank.held]
    mu0 = helpers.untreated_mean_from_tau(design, held_mean, ss_effects)
    components = helpers.LikelihoodScoreComponents(
        design, panel.outcomes[bank.held], ss_effects, None, held_mean, mu0, residual[bank.held])
    ss_terms = {(t, lag): helpers.likelihood_score_terms(components, t + lag, lag)
                for t in range(1, periods + 1) for lag in range(periods - t + 1)}
    ss = race_likelihood_scores(bank.split, periods, ss_terms)
    return cate, ss


def cohort_scores(panel, bank, auxiliary, training_period, residual, spec, ss_effects, weights):
    """Fit off-diagonal residual moments outside the focal risk set."""
    design = panel.design(auxiliary)
    pairs, matrices = fit_cate.rc_moment_matrices(design)
    r = residual[auxiliary]
    targets = np.column_stack([r[:, t - 1] * r[:, s - 1] for t, s in pairs])
    profiles, index = moment_profiles(panel.features[auxiliary], panel.features[bank.eligible],
                                   targets, spec, weights)
    factors = fit_cate.fit_rc_from_moments(
        profiles, matrices, lambda_trace=0., convex_max_iters=150, refine_nls=True,
        nls_ridge=0., n_starts=1, max_nfev=200, random_state=SEED, row_offset=0)
    magnitude = np.abs(factors[index, 1])
    target_residual = residual[bank.eligible, training_period]
    share = bank.full[0].mean()
    # Only a treated label contributes to the score, so its sign can be computed once per officer.
    treated_sign = np.where((1 - share) * magnitude * target_residual >= 0, 1., -1.)
    cate_weights = 2 * treated_sign * magnitude * target_residual + (2 * share - 1) * magnitude**2
    cate = (bank.full * cate_weights).mean(axis=1)

    held_share = bank.split[0].mean()
    tau = ss_effects[:, 1]
    ss_weights = 2 * tau * residual[bank.held, training_period] + (2 * held_share - 1) * tau**2
    ss = np.sum(bank.split * ss_weights, axis=1)
    return cate, ss


def mean_contrasts(labels, outcomes, anchor):
    """Calculate the lag-one difference for a training period (anchor), or the subgroup contrast."""
    if anchor is not None:
        target = outcomes[:, anchor]
        return np.array([target[z == 1].mean() - target[z == 0].mean() for z in labels])
    return helpers.dm_stats_global_from_perms(labels, outcomes, outcomes.shape[1])


def risk_weights(spec, mean, rows):
    """Use inverse predicted risk only for moment trees with a fixed risk exponent."""
    if "risk_power" in spec:
        risk = .1 + np.maximum(0., mean[rows]).mean(axis=1)
        return risk ** (-spec["risk_power"])
    return None


def run_comparison(panel, outcome, hypothesis, mean_spec, cate_spec, ss_spec):
    """Fit one outcome/hypothesis comparison and rank its four test statistics."""
    training_period = hypothesis if isinstance(hypothesis, int) else None
    bank = assignment_banks(panel, hypothesis, training_period)
    auxiliary = np.setdiff1d(np.arange(len(panel.ids)), bank.eligible)
    mean = fit_outcome_means(panel, mean_spec, auxiliary, training_period)
    residual = panel.outcomes - mean
    if ss_spec is None:
        ss_spec = cate_spec

    ss_effects = split_effects(panel, bank, residual, ss_spec, risk_weights(ss_spec, mean, bank.train))
    if training_period is None:
        cate, ss = race_scores(panel, bank, mean, residual, cate_spec, ss_effects)
        family = "Race subgroup"
    else:
        cate, ss = cohort_scores(panel, bank, auxiliary, training_period, residual, cate_spec, ss_effects,
                                 risk_weights(cate_spec, mean, auxiliary))
        year, quarter = divmod(training_period - 1, 4)
        family, hypothesis = "Lag one", f"{2011 + year} Q{quarter + 1} training"
    ca = mean_contrasts(bank.full, residual[bank.eligible], training_period)
    dm = mean_contrasts(bank.full, panel.outcomes[bank.eligible], training_period)
    p_cate = helpers.randomization_pvalue(cate[0], cate[1:], relative_tolerance=0.)
    p_ss = helpers.randomization_pvalue(ss[0], ss[1:], relative_tolerance=0.)
    p_ca = helpers.randomization_pvalue(ca[0], ca[1:])
    p_dm = helpers.randomization_pvalue(dm[0], dm[1:])
    return family, hypothesis, outcome, p_cate, p_ss, p_ca, p_dm


def run_experiments(output_dir=OUTPUT, *, dry_run=False):
    """Load the three panels, run the fixed comparisons, and write Chicago.csv."""
    panels = load_panels()
    rows = []
    with threadpool_limits(limits=1):
        for outcome, models in MODEL_ROWS.items():
            for hypothesis, mean_spec, cate_spec, ss_spec in models:
                if dry_run and (outcome, hypothesis) not in DRY_RUN:
                    continue
                rows.append(run_comparison(
                    panels[outcome], outcome, hypothesis, mean_spec, cate_spec, ss_spec
                ))

    output_dir = Path(output_dir)
    if dry_run:
        output_dir = helpers.dry_run_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "Chicago.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        write_chicago_table(stream, rows)
    if dry_run:
        write_chicago_table(sys.stdout, rows)
    else:
        print(f"Wrote {path}", flush=True)
    return rows


def write_chicago_table(stream, rows):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Results directory")
    parser.add_argument("--dry-run", action="store_true", help="Refit two hypotheses, print them and save the table under dry_run/.")
    args = parser.parse_args(argv)
    run_experiments(args.output, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
