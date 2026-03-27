# Telecommunications Churn Analytics: Native Topology Evaluation

<div align="center">

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/jupyter-%23FA0F00.svg?style=for-the-badge&logo=jupyter&logoColor=white)
![Azure Machine Learning](https://img.shields.io/badge/Azure_ML-0078D4?style=for-the-badge&logo=microsoft-azure&logoColor=white)

</div>

<br>

## Executive Summary
This repository contains an architectural sandbox designed to evaluate native, dependency-light matrix operation engines for binary classification workflows on demographic streaming data (Telco Customer Churn). 

To ensure maximum isolation and auditability of gradient flows, the modeling architectures (Linear Heuristic Baseline and Deep Non-Linear Topology) have been engineered natively using foundational vector operations, bypassing high-level abstraction frameworks. This approach allows rigorous validation of forward/backward propagation pathways, L2 regularization stability, and threshold activation sensitivity prior to deploying predictive services to our Azure Machine Learning (AML) environments.

### Orchestration Configuration
| Parameter | Specification |
|-----------|---------------|
| **Core Framework** | Python/NumPy (Dependency-light, CPU-bound architecture) |
| **Ingestion Source** | `telco_customer_churn.csv` (7,043 telemetry vectors) |
| **Architectures**| Native Logistic Regression, Custom Multi-Layer Perceptron (MLP) |
| **Optimization Checkpoint**| F1-Score (Correcting for class-imbalanced drift) |


## Repository Artifacts
```text
.
├── 2025AB05088_assignment.ipynb   # Native Mathematics & Execution Pipeline
├── Dockerfile                     # Enterprise Azure ML Container Specification
└── telco_customer_churn.csv       # Static CSV Extract (to be replaced by Azure DataStore mounts)
```

## Evaluated Topologies

### 1. Linear Heuristic Baseline (Logistic Regression)
- Native forward propagation with Sigmoid probability squeezing.
- Binary Cross-Entropy (BCE) loss mapping.
- Configurable L2 regularization mechanics.
- Mathematical gradient descent optimization formulated from first principles.

### 2. Deep Non-Linear Topology (Custom MLP)
- Configurable dense topological layout (e.g., `[n_features, 16, 8, 1]`).
- Native ReLU activations for hidden layers to prevent downstream gradient vanishing.
- Full matrix-calculus backpropagation engines engineered without auto-differentiation scaffolding.
- Iterative hyperparameter sweeping validating learning rate step-sizes and regularization decay over the F1 threshold space.


## Empirical Telemetry & Benchmarks
> **Note:** Empirical outputs captured during the most recent isolated CPU profiling session. All frameworks strictly utilize standardized validation boundaries (80/20 Stratified Splits).

| Performance Indicator | Native Linear Baseline | Custom MLP Engine |
|-----------------------|------------------------|-------------------|
| **Test Accuracy** | `~0.8036` | `~0.7858` |
| **Precision** | `~0.6622` | `~0.5983` |
| **Recall** | `~0.5269` | `~0.5806` |
| **F1-Score (Primary)**| `~0.5868` | `~0.5894` |

*Architectural Conclusion:* The Deep Non-Linear Topology demonstrates marginally superior harmonic balance (F1), capturing complex variable interactions at the cost of slight precision degradation compared to the Linear baseline.


## Containerization Strategy
To strictly enforce environmental determinism for AML compute fabrics, a hardened `Dockerfile` is provided. The container utilizes a CPU-optimized, OpenMPI-capable Ubuntu runtime, provisions fundamental mathematical calculation arrays (NumPy), and strips elevated privileges to the `mlops_sys` secure group prior to initiating any mathematical matrix computations.

**Container Build & Execution Run-Book:**
```bash
# Compile the mathematical execution runtime
docker build -t aml-churn-analytics:v1 .

# Spin up an isolated container instance (bind-mounting raw data extracts)
docker run --rm -v "$(pwd):/workspace/churn_experiment" aml-churn-analytics:v1
```


## Execution Sequence
1. Verify the schema mapping of `telco_customer_churn.csv` in the execution root.
2. Spin up the local `jupyter notebook` serving `2025AB05088_assignment.ipynb`.
3. Select **Restart Kernel and Run All**. 
4. The execution sequence natively resolves matrix transformations, outputs the localized convergence charts, and structures the final inference telemetry payload via the inner dictionary endpoints.


## Maintainers
- **P L V S ADITHYA** - Lead Architect / MLOps Engineer
- [2025ab05088@wilp.bits-pilani.ac.in](mailto:2025ab05088@wilp.bits-pilani.ac.in)

## License
Proprietary evaluation codebase. Internal distribution and mathematical review only.
