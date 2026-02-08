"""
bayesian_model.py

Bayesian Network model for threat evaluation.
"""

import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from .threat_utils import compute_cpa, compute_tbh, discretize_distance, discretize_tbh


class ThreatEvaluatorBN:
    """
    A class to perform threat evaluation using a Bayesian Network.
    """

    def __init__(self):
        self.states = {
            'TargetType': ['B2', 'F16', 'MiG21', '747', 'Other'],
            'WithinWeaponEnvelope': ['True', 'False'],
            'Capability': ['High', 'Medium', 'Low'],
            'Distance': ['VeryClose', 'Close', 'Medium', 'Far', 'VeryFar'],
            'TimeBeforeHit': ['VeryShort', 'Short', 'Medium', 'Long', 'VeryLong'],
            'Intent': ['True', 'False'],
            'Threat': ['True', 'False']
        }

        self.model = DiscreteBayesianNetwork([
            ('TargetType', 'Capability'),
            ('WithinWeaponEnvelope', 'Capability'),
            ('Distance', 'Intent'),
            ('TimeBeforeHit', 'Intent'),
            ('Capability', 'Threat'),
            ('Intent', 'Threat')
        ])

        self._build_cpds()
        self.model.check_model()
        self.infer = VariableElimination(self.model)

    def _build_cpds(self):
        """Builds all Conditional Probability Tables (CPDs) for the Bayesian Network."""
        # P(TargetType)
        cpd_target = TabularCPD(
            variable='TargetType',
            variable_card=5,
            values=[[0.05], [0.10], [0.10], [0.60], [0.15]],
            state_names={'TargetType': self.states['TargetType']}
        )

        # P(WithinWeaponEnvelope)
        cpd_within = TabularCPD(
            variable='WithinWeaponEnvelope',
            variable_card=2,
            values=[[0.3], [0.7]],
            state_names={'WithinWeaponEnvelope': self.states['WithinWeaponEnvelope']}
        )

        # P(Distance)
        cpd_distance = TabularCPD(
            variable='Distance',
            variable_card=5,
            values=[[0.05], [0.10], [0.30], [0.30], [0.25]],
            state_names={'Distance': self.states['Distance']}
        )

        # P(TimeBeforeHit)
        cpd_tbh = TabularCPD(
            variable='TimeBeforeHit',
            variable_card=5,
            values=[[0.05], [0.10], [0.30], [0.30], [0.25]],
            state_names={'TimeBeforeHit': self.states['TimeBeforeHit']}
        )

        # P(Intent | Distance, TimeBeforeHit)
        dist_levels = self.states['Distance']
        tbh_levels = self.states['TimeBeforeHit']
        p_true, p_false = [], []
        for d in dist_levels:
            for t in tbh_levels:
                d_score = (len(dist_levels) - 1) - dist_levels.index(d)
                t_score = (len(tbh_levels) - 1) - tbh_levels.index(t)
                combined = 0.65 * d_score + 0.35 * t_score
                p = 0.02 + 0.96 * (1 / (1 + np.exp(-0.9 * (combined - 2.0))))
                p_true.append(round(float(p), 4))
                p_false.append(round(1.0 - float(p), 4))

        cpd_intent = TabularCPD(
            variable='Intent',
            variable_card=2,
            values=[p_true, p_false],
            evidence=['Distance', 'TimeBeforeHit'],
            evidence_card=[5, 5],
            state_names={'Intent': self.states['Intent'],
                         'Distance': dist_levels,
                         'TimeBeforeHit': tbh_levels}
        )

        # P(Capability | TargetType, WithinWeaponEnvelope)
        tt = self.states['TargetType']
        we = self.states['WithinWeaponEnvelope']
        cap_high, cap_med, cap_low = [], [], []

        for target in tt:
            for w in we:
                if target == 'B2':
                    if w == 'True':
                        high, med, low = 0.92, 0.06, 0.02
                    else:
                        high, med, low = 0.70, 0.20, 0.10
                elif target in ['F16', 'MiG21']:
                    if w == 'True':
                        high, med, low = 0.85, 0.12, 0.03
                    else:
                        high, med, low = 0.50, 0.35, 0.15
                elif target == '747':
                    if w == 'True':
                        high, med, low = 0.25, 0.40, 0.35
                    else:
                        high, med, low = 0.05, 0.15, 0.80
                else:  # Other
                    if w == 'True':
                        high, med, low = 0.30, 0.40, 0.30
                    else:
                        high, med, low = 0.10, 0.30, 0.60

                cap_high.append(high)
                cap_med.append(med)
                cap_low.append(low)

        cpd_capability = TabularCPD(
            variable='Capability',
            variable_card=3,
            values=[cap_high, cap_med, cap_low],
            evidence=['TargetType', 'WithinWeaponEnvelope'],
            evidence_card=[5, 2],
            state_names={'Capability': self.states['Capability'],
                         'TargetType': tt,
                         'WithinWeaponEnvelope': we}
        )

        p_true = []
        for cap in self.states['Capability']:
            for intent in self.states['Intent']:
                if intent == 'True' and cap == 'High':
                    p = 0.97
                elif intent == 'True' and cap == 'Medium':
                    p = 0.85
                elif intent == 'True' and cap == 'Low':
                    p = 0.45
                elif intent == 'False' and cap == 'High':
                    p = 0.40
                elif intent == 'False' and cap == 'Medium':
                    p = 0.10
                else:
                    p = 0.01
                p_true.append(p)
        p_false = [1 - x for x in p_true]

        cpd_threat = TabularCPD(
            variable='Threat',
            variable_card=2,
            values=[p_true, p_false],
            evidence=['Capability', 'Intent'],
            evidence_card=[3, 2],
            state_names={'Threat': self.states['Threat'],
                         'Capability': self.states['Capability'],
                         'Intent': self.states['Intent']}
        )

        self.model.add_cpds(cpd_target, cpd_within, cpd_distance,
                            cpd_tbh, cpd_intent, cpd_capability, cpd_threat)

    def evaluate_threat(self, target, asset):
        """Performs inference to calculate the probability of threat."""
        cpa = compute_cpa(target['pos'], target['vel'], asset['pos'])
        speed = np.linalg.norm(target['vel'])
        tbh = compute_tbh(cpa, speed)
        dist = np.linalg.norm(np.array(target['pos']) - np.array(asset['pos']))

        weapon_ranges = {'B2': 200000, 'F16': 80000, 'MiG21': 70000, '747': 10000, 'Other': 20000}
        in_range = 'True' if dist <= weapon_ranges.get(target['type'], 20000) else 'False'

        evidence = {
            'TargetType': target['type'],
            'WithinWeaponEnvelope': in_range,
            'Distance': discretize_distance(dist),
            'TimeBeforeHit': discretize_tbh(tbh)
        }

        q = self.infer.query(variables=['Threat'], evidence=evidence, show_progress=False)
        return float(q.values[0])
