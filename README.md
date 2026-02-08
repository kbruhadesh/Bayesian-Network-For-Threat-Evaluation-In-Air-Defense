# Bayesian Network for Threat Evaluation In Air Defense

This project implements a Bayesian Network (BN) model for evaluating aerial threats in air defense scenarios. It uses the `pgmpy` library to perform probabilistic inference and rank targets based on their threat level.

## Features
- **Bayesian Network Model**: Uses causal relationships between target type, capability, intent, distance, and time-to-hit.
- **Dynamic Threat Ranking**: Real-time evaluation of threats as targets move through air space.
- **Scenario Simulation**: Simulates multiple targets (B2, F16, 747) with varying trajectories and speeds.
- **Visualization**: Generates plots showing threat probability trends over time.

## Project Structure
```text
.
├── src/
│   ├── bayesian_model.py   # Bayesian Network model logic
│   ├── scenario_engine.py  # Simulation and plotting logic
│   └── threat_utils.py     # Geometric and discretization utilities
├── notebooks/
│   └── Bayesian-Network-For-Threat-Evaluation-ln-Air-Defense.ipynb # Research notebook
├── main.py                 # Multi-functional entry point
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## Prerequisites
- Python 3.10+
- `pip` (Python package installer)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Bayesian-Network-For-Threat-Evaluation-In-Air-Defense
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script to see a demo run, simulation, and threat ranking:
```bash
python main.py
```

## How It Works
The model evaluates threat level ($P(\text{Threat}=\text{True})$) based on:
1.  **Capability**: Derived from `TargetType` and `WithinWeaponEnvelope`.
2.  **Intent**: Calculated from `Distance` and `TimeBeforeHit` (TBH).
3.  **Threat**: The final inference node combining `Capability` and `Intent`.

The system discretizes continuous variables (like distance and time) into categorical levels to fit the Bayesian Discrete Model.

## Example Output
```text
Bayesian Threat Evaluator (pgmpy) - Demo Run

Target B2-1 (B2): P(Threat=True) = 0.742
Target B747-1 (747): P(Threat=True) = 0.120
Target F16-1 (F16): P(Threat=True) = 0.527

FINAL THREAT RANKING (last frame):
  1. B2: P=0.546, dist=67683 m
  2. F16: P=0.424, dist=9503759 m
  3. 747B: P=0.289, dist=44317 m
  4. 747A: P=0.190, dist=54589 m
```

