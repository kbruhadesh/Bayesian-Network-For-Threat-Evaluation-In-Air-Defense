"""
scenario_engine.py

Simulation and visualization engine for threat evaluation scenarios.
"""

import numpy as np
import matplotlib.pyplot as plt


def simulate_scenario(evaluator, duration_steps=100, dt=10.0):
    """Simulates a scenario with multiple moving targets."""
    asset = {'pos': [0.0, 0.0, 1000.0]}
    targets = [
        {'id': 'B2', 'type': 'B2', 'pos': [100000, 50000, 10000], 'vel': [-200, -100, 0]},
        {'id': 'F16', 'type': 'F16', 'pos': [60000, -30000, 8000], 'vel': [-180, 150, 0]},
        {'id': '747A', 'type': '747', 'pos': [-80000, 40000, 11000], 'vel': [160, -80, 0]},
        {'id': '747B', 'type': '747', 'pos': [70000, 70000, 11000], 'vel': [-100, -140, 0]}
    ]

    history = []
    for step in range(duration_steps):
        t = step * dt
        frame = {'time': t, 'threats': []}

        for tgt in targets:
            tgt['pos'][0] += tgt['vel'][0] * dt
            tgt['pos'][1] += tgt['vel'][1] * dt
            tgt['pos'][2] += tgt['vel'][2] * dt

            # accelerate F16 after 60% of sim time
            if tgt['id'] == 'F16' and step > int(duration_steps * 0.6):
                tgt['vel'] = [v * 1.25 for v in tgt['vel']]

            p_threat = evaluator.evaluate_threat(tgt, asset)
            dist = float(np.linalg.norm(np.array(tgt['pos']) - np.array(asset['pos'])))
            frame['threats'].append((tgt['id'], p_threat, dist))

        history.append(frame)
    return asset, history


def plot_history(history, ids=None):
    """Plots the threat probability over time for selected targets."""
    if not history:
        return
    times = [f['time'] for f in history]
    if ids is None:
        ids = [tid for tid, _, _ in history[0]['threats']]

    plt.figure(figsize=(10, 6))
    for tid in ids:
        probs = [next(th for id_, th, _ in f['threats'] if id_ == tid) for f in history]
        plt.plot(times, probs, label=tid, linewidth=2)
    plt.xlabel('Time (s)')
    plt.ylabel('P(Threat=True)')
    plt.title('Threat Evaluation Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()
