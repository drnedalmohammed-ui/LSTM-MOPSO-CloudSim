# Reproducibility Package

## Study

**Forecast-Conditioned Discrete Multi-Objective Scheduling for Heterogeneous Cloud Resources**

This package contains the Java simulation source code, Python forecasting scripts, experimental CSV files, and analysis scripts supporting the study.

## Package Contents

- `src/main/java/`: Java simulation source code.
- `pom.xml`: Maven project configuration and CloudSim Plus dependency.
- `python_model/`: Synthetic workload generation and forecasting scripts.
- `analysis/`: Statistical analysis and readiness-estimation diagnostic scripts.
- `results/`: Original experimental CSV files and generated analysis outputs.
- `requirements.txt`: Python dependencies.

## Software Environment

### Java simulation

- Java 24
- Apache Maven 3.9.11
- CloudSim Plus 8.5.5 (specified in `pom.xml`)
- Maven Compiler Plugin 3.14.1
- Maven Exec Plugin 3.5.0

### Python analysis and forecasting

- Python 3.9 or later
- NumPy 1.26.4
- pandas 2.2.3
- PyTorch 2.4.1 (CPU configuration)
- scikit-learn 1.6.1
- joblib

The forecasting implementation uses CPU execution.

## Python Environment Setup

From the package root directory, create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Synthetic Workload and Forecasting

The workload is synthetic and is generated using random seed 42. It contains 1,000 observations, including periodic variation, a gradual trend, random noise, and two predefined workload bursts.

Run the following scripts from the package root directory:

```bash
python python_model/generate_workload.py
python python_model/lstm_forecast_v2.py
python python_model/fair_ridge_comparison.py
```

The forecasting configuration includes:

- Input sequence window: 20 observations.
- Training period: indices 0–639.
- Validation period: indices 640–799.
- Test period: indices 800–999.
- LSTM hidden size: 32.
- Batch size: 32.
- Maximum training epochs: 200.
- Early-stopping patience: 20.
- Random seed: 42.

The fair forecasting comparison evaluates the last-value baseline, Ridge regression, and LSTM using the same training and test periods.

The comparison script generates `python_model/fair_forecast_comparison.csv`, which is also an input to the Java simulation.

## Java Simulation

Build the project from the package root:

```bash
mvn clean package
```

Run one simulation using the integrated policy and seed 47:

```bash
mvn exec:java -Dexec.mainClass=org.wala.cloudsim.LstmMopsoIntegratedSimulation -Dexec.args="integrated 47"
```

The simulation accepts a scheduling policy and a random seed. The four evaluated policies are:

- `baseline`
- `lstm_only`
- `mopso_only`
- `integrated`

The experimental seed range is 47–56.

For example, to run the baseline policy with seed 47:

```bash
mvn exec:java -Dexec.mainClass=org.wala.cloudsim.LstmMopsoIntegratedSimulation -Dexec.args="baseline 47"
```

Each validated experimental run contains 956 Cloudlets, all of which completed successfully.

New simulation output files are written to `results/` using the prefix:

`lstm_mopso_integrated_repro_`

The original experimental files use the prefix:

`lstm_mopso_integrated_readiness_rerun_20261130_`

New test outputs should not be confused with the original experimental dataset.

## Experimental Results and Statistical Analysis

The package includes 40 original experimental CSV files representing four scheduling policies and ten random seeds (47–56).

To reproduce the statistical summaries and paired confidence-interval analysis, run:

```bash
python analysis/analyze_readiness_rerun_20261130.py
```

To inspect readiness-estimation errors and outliers, run:

```bash
python analysis/inspect_readiness_outliers_20261130.py
```

Both scripts read the original experimental CSV files from `results/` and write their analysis outputs to the same directory.

The analysis scripts expect the original filenames and directory structure to remain unchanged.

## Reproducibility Notes and Scope

The workload is synthetic and does not represent measurements from a production cloud environment.

The workload forecast does not generate future Cloudlets or determine the realized task count. The realized workload determines task arrivals and task count, while the forecast influences the pressure coefficient used in the queue-wait objective.

The original experimental CSV files are included to support inspection and statistical analysis of the reported experiments.

A successful individual simulation run verifies that the packaged Java source can execute with the specified configuration. It does not, by itself, establish exact reproduction of all original experimental runs.

No claim of statistical superiority or equivalence between scheduling policies is implied solely by the inclusion of these experimental results.

## Data and Code Availability

The package includes the simulation source code, forecasting scripts, analysis scripts, and the experimental CSV files used to support the study.

The synthetic workload can be regenerated using the supplied workload-generation script. The forecasting outputs can be regenerated using the supplied Python forecasting scripts and dependencies.