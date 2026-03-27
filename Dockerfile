# ==============================================================================
# Enterprise Churn Analytics Pipeline Container Specification
# Target Environments: Azure Machine Learning Compute, AKS (Azure Kubernetes Service)
# Optimized for: CPU/Memory throughput via optimized mathematical libraries
# Author: Lead Architect / MLOps Engineer
# ==============================================================================

# Stage 1: Base Runtime Layer
FROM mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04 AS runtime

# Inject architectural identity and build provenance
LABEL maintainer="MLOps Platform Engineering <2025ab05088@wilp.bits-pilani.ac.in>" \
      com.azure.ml.ops.tier="production-grade" \
      com.azure.ml.ops.pipeline="customer-churn-analytics"

# Define immutable environment invariants for deterministic execution
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PATH="/opt/miniconda/bin:$PATH"

# ==============================================================================
# OS Foundation & Security Hardening
# ==============================================================================
USER root

# Mitigate vulnerabilities, purge bloat, and establish foundational build tools
RUN apt-get update -y && apt-get upgrade -y \
    && apt-get install --no-install-recommends -y \
        build-essential \
        git \
        curl \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# Model Environment Initialization
# ==============================================================================
WORKDIR /workspace/churn_experiment

# Initialize dependency cache layer (optimized for Docker layer caching)
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

# Install core mathematical topologies and headless execution dependencies
# (Strictly utilizing CPU-bound data manipulation stacks for this topology evaluator)
RUN python -m pip install --no-cache-dir \
    numpy \
    pandas \
    matplotlib \
    scikit-learn \
    jupyter \
    nbconvert \
    papermill

# ==============================================================================
# Artifact Staging
# ==============================================================================
COPY 2025AB05088_assignment.ipynb ./
# Note: Data source (telco_customer_churn.csv) should be mounted dynamically at runtime via Azure DataStores.

# ==============================================================================
# Privilege Dropping & Container Entrypoint
# ==============================================================================
RUN useradd -m -s /bin/bash mlops_sys \
    && chown -R mlops_sys:mlops_sys /workspace/churn_experiment

USER mlops_sys

EXPOSE 8888

# Default Execution: Headless script execution for automated metric generation
ENTRYPOINT ["jupyter", "nbconvert", "--to", "html", "--execute", "2025AB05088_assignment.ipynb", "--ExecutePreprocessor.timeout=1200"]
