"""
main.py

Main entry point for the Bayesian Threat Evaluation system.
"""

from src.bayesian_model import ThreatEvaluatorBN
from src.scenario_engine import simulate_scenario, plot_history


def main():
    """Main entry point for the threat evaluator demo."""
    evaluator = ThreatEvaluatorBN()
    print("\nBayesian Threat Evaluator (pgmpy) - Modular Demo Run\n")

    asset = {'pos': [0, 0, 1000]}

    tests = [
        {'id': 'B2-1', 'type': 'B2', 'pos': [10000, 2000, 10000], 'vel': [-150, -40, 0]},
        {'id': 'B747-1', 'type': '747', 'pos': [300000, 200000, 11000], 'vel': [100, 80, 0]},
        {'id': 'F16-1', 'type': 'F16', 'pos': [50000, -20000, 8000], 'vel': [-180, 110, 0]}
    ]

    for t in tests:
        p = evaluator.evaluate_threat(t, asset)
        print(f"Target {t['id']} ({t['type']}): P(Threat=True) = {p:.3f}")

    # simulate
    asset, history = simulate_scenario(evaluator, duration_steps=80, dt=10.0)
    plot_history(history, ids=['B2', 'F16', '747A', '747B'])

    # final ranking
    final = history[-1]['threats']
    ranking = sorted(final, key=lambda x: x[1], reverse=True)
    print("\nFINAL THREAT RANKING (last frame):")
    for i, (tid, th, dist) in enumerate(ranking, 1):
        print(f"  {i}. {tid}: P={th:.3f}, dist={dist:.0f} m")


if __name__ == "__main__":
    main()
