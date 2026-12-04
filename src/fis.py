"""Fuzzy Inference System. Used by 03c and 04.

Owner: Renske
Provides: FIS().fit(X_train) and .score(X) -> PD risk in [0, 1] (see README for the agreed formats).

Knowledge-based Mamdani FIS: every membership function comes from the literature or the
dataset's attribute description (sources in the README), so nothing is learned from the data.
fit() only builds the fixed system; it exists so the FIS fits the shared oof_scores() interface.

Inputs (4) and membership functions, trapezoids [a, b, c, d]:
    MotorSymptomCount (0-4)       None [-1, 0, 0, 1], One [0, 1, 1, 2], Several [1, 2, 4, 5]
    UPDRS (0-199)                 Not_elevated [0, 0, 40, 60], Elevated [40, 60, 199, 199]
    MoCA (0-30)                   Impaired [0, 0, 24, 27], Normal [24, 27, 30, 30]
    FunctionalAssessment (0-10)   Impaired [0, 0, 4.5, 5.5], Normal [4.5, 5.5, 10, 10]
Output PD_Risk (0-1): Low [0, 0, 0.15, 0.5], High [0.3, 0.6, 0.75, 0.9], Very_high [0.75, 0.9, 1, 1]
Inference: AND = min, OR = max, NOT = 1 - mu, centroid defuzzification (scikit-fuzzy defaults).
"""
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl

MOTOR_COLS = ["Tremor", "Rigidity", "Bradykinesia", "PosturalInstability"]

# Fixed scale ranges from the attribute description (not from the data), with the step size.
UNIVERSES = {
    "MotorSymptomCount": (0, 4, 0.1),
    "UPDRS": (0, 199, 0.1),
    "MoCA": (0, 30, 0.01),
    "FunctionalAssessment": (0, 10, 0.01),
}

MEMBERSHIPS = {
    "MotorSymptomCount": {"None": [-1, 0, 0, 1], "One": [0, 1, 1, 2], "Several": [1, 2, 4, 5]},
    "UPDRS": {"Not_elevated": [0, 0, 40, 60], "Elevated": [40, 60, 199, 199]},
    "MoCA": {"Impaired": [0, 0, 24, 27], "Normal": [24, 27, 30, 30]},
    "FunctionalAssessment": {"Impaired": [0, 0, 4.5, 5.5], "Normal": [4.5, 5.5, 10, 10]},
}

OUTPUT = {"Low": [0, 0, 0.15, 0.5], "High": [0.3, 0.6, 0.75, 0.9], "Very_high": [0.75, 0.9, 1, 1]}

# "Concerning" assessments: UPDRS elevated, MoCA impaired, FunctionalAssessment impaired.
RULES_TEXT = [
    "R1: IF no motor signs AND NOT all three assessments concerning THEN risk is Low",
    "R2: IF no motor signs AND all three assessments concerning THEN risk is High",
    "R3: IF one motor sign AND at most one assessment concerning THEN risk is Low",
    "R4: IF one motor sign AND exactly two assessments concerning THEN risk is High",
    "R5: IF one motor sign AND all three assessments concerning THEN risk is Very_high",
    "R6: IF several motor signs AND at most one assessment concerning THEN risk is High",
    "R7: IF several motor signs AND at least two assessments concerning THEN risk is Very_high",
]


def build_system():
    """Build the scikit-fuzzy objects. Returns (antecedents dict, consequent, rules list)."""
    ants = {}
    for name, (lo, hi, step) in UNIVERSES.items():
        ants[name] = ctrl.Antecedent(np.arange(lo, hi + step, step), name)
        for label, abcd in MEMBERSHIPS[name].items():
            ants[name][label] = fuzz.trapmf(ants[name].universe, abcd)

    risk = ctrl.Consequent(np.arange(0, 1.01, 0.01), "PD_Risk")
    for label, abcd in OUTPUT.items():
        risk[label] = fuzz.trapmf(risk.universe, abcd)

    motor = ants["MotorSymptomCount"]
    u, m, f = ants["UPDRS"]["Elevated"], ants["MoCA"]["Impaired"], ants["FunctionalAssessment"]["Impaired"]
    at_least_two = (u & m) | (u & f) | (m & f)
    all_three = u & m & f
    at_most_one = ~at_least_two
    two_not_three = at_least_two & ~all_three

    rules = [
        ctrl.Rule(motor["None"] & ~all_three, risk["Low"]),
        ctrl.Rule(motor["None"] & all_three, risk["High"]),
        ctrl.Rule(motor["One"] & at_most_one, risk["Low"]),
        ctrl.Rule(motor["One"] & two_not_three, risk["High"]),
        ctrl.Rule(motor["One"] & all_three, risk["Very_high"]),
        ctrl.Rule(motor["Several"] & at_most_one, risk["High"]),
        ctrl.Rule(motor["Several"] & at_least_two, risk["Very_high"]),
    ]
    return ants, risk, rules


class FIS:
    """Mamdani FIS with the shared interface: fit(X_train) and score(X) -> risk in [0, 1]."""

    def fit(self, X=None):
        self.antecedents, self.consequent, self.rules = build_system()
        self.system = ctrl.ControlSystem(self.rules)
        return self

    def score(self, X):
        X = X.copy()
        if "MotorSymptomCount" not in X:
            X["MotorSymptomCount"] = X[MOTOR_COLS].sum(axis=1)
        sim = ctrl.ControlSystemSimulation(self.system, cache=False)
        out = []
        for _, row in X.iterrows():
            for name, (lo, hi, _) in UNIVERSES.items():
                sim.input[name] = float(np.clip(row[name], lo, hi))
            sim.compute()
            out.append(sim.output["PD_Risk"])
        return pd.Series(out, index=X.index, name="score").to_numpy()

    def config(self):
        """Full specification, saved to results/models/fis.json for the report and notebook 04."""
        return {"universes": {k: [lo, hi] for k, (lo, hi, _) in UNIVERSES.items()},
                "memberships": MEMBERSHIPS, "output": OUTPUT, "rules": RULES_TEXT,
                "inference": "Mamdani: AND=min, OR=max, NOT=1-mu, centroid defuzzification"}
