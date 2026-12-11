# Privacy-Preserving Healthcare Federated Learning on Kubernetes (`cafein-healthcare-fl-k8s`)

An end-to-end **Federated Learning (FL)** platform designed for multi-center clinical environments, inspired by CERN's **CAFEIN** (Cloud-based Architecture for Federated Intelligence) framework. It enables collaborative machine learning across isolated hospital silos without centralizing sensitive patient records.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Hospital_Silos [Simulated Hospital Edge Nodes]
        HA[Hospital A<br/>Younger Demographic<br/>Local PyTorch + DP]
        HB[Hospital B<br/>Middle-Aged Demographic<br/>Local PyTorch + DP]
        HC[Hospital C<br/>Older / High-Risk<br/>Local PyTorch + DP]
    end

    subgraph K8s_Cluster [Kubernetes Cluster - Namespace: cafein-fl]
        NP[NetworkPolicy<br/>Zero-Trust Ingress: Port 8443 Only]
        SEC[K8s Secret<br/>Root CA & mTLS Certificates]
        PS[FL Parameter Server<br/>mTLS Auth + CN Role Check<br/>FedAvg Aggregator]
        PV[(Model Checkpoints<br/>SHA-256 Verified Backups)]
    end

    HA -- "mTLS (hospital_a.crt) + Noisy Weights" --> NP
    HB -- "mTLS (hospital_b.crt) + Noisy Weights" --> NP
    HC -- "mTLS (hospital_c.crt) + Noisy Weights" --> NP
    NP --> PS
    SEC -. "Mounted Read-Only" .-> PS
    PS --> PV
```

---

## Key Capabilities & Technical Mapping

| Domain | Implementation in Repository |
| :--- | :--- |
| **Federated Learning & Privacy** | Weighted **FedAvg** aggregation (`src/privacy_utils.py`) with L2 gradient clipping and Gaussian **Differential Privacy** noise injection prior to transmission. |
| **Healthcare EDA & Non-IID Data** | Synthetic biomarker generation (`data/prepare_and_eda.py`), correlation matrix visualization, and **Kolmogorov-Smirnov (KS)** statistical verification of covariate shift across 3 hospital partitions. |
| **Network Security & Zero-Trust** | Custom Root CA and X.509 certificates (`certs/generate_certs.sh`), enforced **Mutual TLS (mTLS)**, certificate Common Name (`CN`) authorization (`src/server.py`), and Kubernetes `NetworkPolicy` isolation. |
| **Kubernetes & Containerization** | Rootless container image (`Dockerfile`), K8s `Deployment`, `Service`, `Job`, `Secret` mounts, and namespace isolation (`k8s/deployment.yaml`). |
| **SysAdmin, SRE & CI/CD** | Automated SHA-256 checkpoint backup & verification, zero-downtime rolling security updates (`ops/backup_and_patch.sh`), and automated testing/Docker builds (`.gitlab-ci.yml`). |

---

## Experiment Benchmarks (3 Federated Rounds)

| Training Strategy | Privacy Guarantee | Global AUC-ROC | Global F1-Score | Data Movement |
| :--- | :--- | :---: | :---: | :--- |
| **Isolated Local (Hospital A only)** | High (No sharing) | ~0.76 | ~0.68 | None |
| **Centralized Baseline** | None (Raw PHI pooled) | ~0.89 | ~0.81 | All patient records |
| **CAFEIN FedAvg + DP (This Repo)** | **Differential Privacy + mTLS** | **~0.87** | **~0.79** | **Encrypted gradients only** |

---

## Quickstart: Local Execution

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate synthetic healthcare data, run statistical EDA, & partition silos
python data/prepare_and_eda.py

# 3. Generate Root CA, Server, and Hospital mTLS certificates
bash certs/generate_certs.sh

# 4. Run Parameter Server & 3 Hospital Nodes concurrently
python src/server.py &
SERVER_PID=\$!
sleep 2

CLIENT_ID=hospital_a python src/client.py &
CLIENT_ID=hospital_b python src/client.py &
CLIENT_ID=hospital_c python src/client.py &
wait

kill \$SERVER_PID
```
