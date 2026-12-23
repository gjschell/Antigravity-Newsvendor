# Binary Newsvendor Optimizer (Shiny for Python + Pyomo + HiGHS)

A Posit Connect-ready **Shiny for Python** application that solves the **multi-item, multi-capacity-constrained newsvendor problem with Bernoulli demand and strictly binary order decisions** using **Pyomo** for readable algebraic modeling and the open-source **HiGHS** (`appsi_highs`) solver.

## Mathematical Formulation

For items $i \in I$ with binary demand $D_i \sim \text{Bernoulli}(p_i)$ and capacity resources $r \in R$:

$$\min_{q_i \in \{0, 1\}} \sum_{i \in I} \Bigl[ c_{u,i}\,p_i\,(1 - q_i) + c_{o,i}\,(1 - p_i)\,q_i \Bigr]$$

subject to:

$$\sum_{i \in I} w_{i,r}\,q_i \le C_r \qquad \forall r \in R$$

Where:
- $p_i \in [0, 1]$: probability of demand $P(D_i = 1)$
- $c_{u,i} \ge 0$: unit underage (stockout) cost
- $c_{o,i} \ge 0$: unit overage (leftover) cost
- $w_{i,r} \ge 0$: resource $r$ consumed if item $i$ is stocked
- $C_r \ge 0$: available capacity limit for resource $r$
- $q_i \in \{0, 1\}$: binary order decision ($1$ = stock, $0$ = skip)

Optional exact linear service-level constraints (toggleable in the sidebar):
- **Aggregate Fill Rate (Type-2):** $\sum_{i \in I} p_i q_i \ge \beta \sum_{i \in I} p_i$
- **Independent Joint Service Level (Type-1):** $\sum_{i: 0 < p_i < 1} (1 - q_i)\ln(1 - p_i) \ge \ln(\beta)$, with $q_i = 1$ for any item with $p_i = 1$

## Project Layout

```text
binary-newsvendor-app/
├── app.py                   # Shiny for Python UI & server (entrypoint app:app)
├── newsvendor/
│   ├── __init__.py          # Package exports
│   ├── models.py            # Dataclasses & strict input validation
│   ├── sample_data.py       # Default 12-item / 3-constraint dataset & CSV helper
│   └── solver.py            # Pyomo ConcreteModel, appsi_highs solver, capacity sweep
├── data/
│   ├── sample_items.csv     # Ready-to-use item template
│   └── sample_capacities.csv# Ready-to-use capacity template
├── tests/
│   └── test_solver.py       # pytest unit test suite
├── requirements.txt         # Runtime dependencies for Posit Connect
└── requirements-dev.txt     # Runtime + pytest
```

## Local Setup & Running

```bash
cd binary-newsvendor-app
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements-dev.txt
pytest -v
shiny run --reload app.py
```

Open the local URL printed by Shiny (typically `http://127.0.0.1:8000`). The app launches with a pre-loaded 12-item, 3-constraint dataset (`weight_kg`, `volume_l`, `budget_usd`) and solves immediately.

## On-Prem Deployment to Posit Connect

### Option 1: Push-Button / CLI (`rsconnect-python`)

```bash
pip install rsconnect-python
rsconnect add \
  --server https://connect.your-company.com \
  --name prod-connect \
  --api-key YOUR_CONNECT_API_KEY

rsconnect deploy shiny . \
  --name prod-connect \
  --entrypoint app:app \
  --title "Binary Newsvendor Optimizer"
```

### Option 2: Git-Backed Deployment

Generate `manifest.json` from your active virtual environment and commit it to your repository:

```bash
rsconnect write-manifest shiny . --entrypoint app:app
git add manifest.json requirements.txt app.py newsvendor/ data/
git commit -m "Add Posit Connect deployment manifest"
```

Then link the repository directly in Posit Connect.

### Air-Gapped / Enterprise Posit Connect Notes
- All packages in `requirements.txt` (`shiny`, `shinywidgets`, `pyomo`, `highspy`, `pandas`, `numpy`, `plotly`) ship precompiled **Linux binary wheels**. No OS-level C++ solver binaries or license servers are required.
- If your Connect server is air-gapped, configure `pip.conf` on Connect to point to your internal PyPI mirror or **Posit Package Manager**.
- The app renders its mathematical formulation without external MathJax/CDN requests so it works cleanly offline.

## Saved Scenarios (Posit Connect Pins)

The app uses Posit's **`pins`** package to save and restore full scenarios (items, base capacities, active What-If capacity limits, $\beta$ targets, and solver settings) with full version history:

- **Local development (default):** Saves JSON pins to `saved_scenarios/` (git-ignored) using `pins.board_folder(..., allow_pickle_read=False)`. Override with `SCENARIOS_DIR=/path/to/dir` if desired.
- **On-prem Posit Connect:** Automatically switches to `pins.board_connect(..., allow_pickle_read=False)` when both environment variables are configured in Posit Connect's **Vars** pane:
  - `CONNECT_SERVER` — your Connect server URL (e.g., `https://connect.your-company.com`)
  - `CONNECT_API_KEY` — a Connect API key with permission to read/write the scenario pins
- **Namespace isolation:** All pins created by this app are prefixed with `nv-scenario-`, so unrelated pins on the same Connect server are never listed, loaded, or deleted.
- **Force local mode:** Set `PINS_BOARD_MODE=folder` to force local folder storage even when Connect environment variables are present.

## Extending the Solver

Because optimization logic is decoupled inside `newsvendor/solver.py`, future extensions can be added without redesigning the Shiny layout:
- **CVaR risk control:** add scenario matrix input plus Rockafellar–Uryasev continuous variables ($\eta, z_\omega \ge 0$) directly in `build_newsvendor_model()`.
- **Correlated joint chance constraints:** add binary scenario indicators $y_\omega \in \{0, 1\}$ with tight Big-$M = 1$ constraints.
- **General discrete demand distributions:** replace binary $q_i$ with integer order variables and piecewise-linear underage/overage auxiliary variables per demand level.
