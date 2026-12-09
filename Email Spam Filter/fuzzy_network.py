import re
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def caps_ratio(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0

def link_count(text):
    return min(len(re.findall(r"http[s]?://|www\.", text)), 5)

def build_fuzzy():
    p_nn  = ctrl.Antecedent(np.linspace(0, 1, 101), "p_nn")
    caps  = ctrl.Antecedent(np.linspace(0, 1, 101), "caps")
    links = ctrl.Antecedent(np.arange(0, 6, 1),     "links")
    risk  = ctrl.Consequent(np.linspace(0, 100, 101), "risk")

    p_nn["low"]    = fuzz.trimf(p_nn.universe, [0, 0, 0.5])
    p_nn["medium"] = fuzz.trimf(p_nn.universe, [0.2, 0.5, 0.8])
    p_nn["high"]   = fuzz.trimf(p_nn.universe, [0.5, 1, 1])

    caps["low"]  = fuzz.trimf(caps.universe, [0, 0, 0.3])
    caps["high"] = fuzz.trapmf(caps.universe, [0.1, 0.5, 1, 1])

    links["few"]  = fuzz.trimf(links.universe, [0, 0, 2])
    links["many"] = fuzz.trapmf(links.universe, [1, 3, 5, 5])

    risk["low"]    = fuzz.trimf(risk.universe, [0, 0, 50])
    risk["medium"] = fuzz.trimf(risk.universe, [25, 50, 75])
    risk["high"]   = fuzz.trimf(risk.universe, [50, 100, 100])

    rules = [
        ctrl.Rule(p_nn["high"], risk["high"]),
        ctrl.Rule(p_nn["low"] & links["few"], risk["low"]),
        ctrl.Rule(p_nn["low"] & caps["high"], risk["medium"]),
        ctrl.Rule(p_nn["medium"] & links["many"], risk["high"]),
        ctrl.Rule(p_nn["medium"] & caps["high"], risk["high"]),
        ctrl.Rule(p_nn["medium"] & caps["low"] & links["few"], risk["medium"]),
        ctrl.Rule(p_nn["low"], risk["low"]),
        ctrl.Rule(p_nn["medium"], risk["medium"]),
    ]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

def fuzzy_risk(sim, p, text):
    sim.input["p_nn"]  = p
    sim.input["caps"] = caps_ratio(text)
    sim.input["links"] = link_count(text)
    sim.compute()
    return sim.output["risk"]