# HFTIDS: Hierarchical Federated Learning Intrusion Detection System for IoMT

## Overview
HFTIDS is a research-oriented Intrusion Detection System (IDS) designed for Internet of Medical Things (IoMT) environments. It leverages federated learning (FL) and hierarchical aggregation to detect network anomalies across distributed medical devices, while preserving data privacy. The system integrates explainable AI (SHAP) and natural language processing (NLP) to provide human-friendly, actionable security alerts.

## Features
- **Federated Learning:** Distributed training of anomaly detection models (autoencoders) across IoMT devices without sharing raw data.
- **Hierarchical Aggregation:** Supports multi-level FL (device → gateway → server) for scalable deployments.
- **Adaptive Thresholding:** Dynamic anomaly thresholds using EMA, sliding window, and percentile-based strategies.
- **Explainability:** SHAP-based feature importance for detected anomalies.
- **NLP Alerts:** Converts technical anomaly explanations into natural language for SOC analysts.

## Project Structure
- `chunked_preprocess.py`: Preprocesses and samples large network traffic datasets, splits by device/protocol.
- `data_preparation.py`: Normalizes and prepares device-specific data for anomaly detection.
- `fl_server.py`: Federated learning server; aggregates model updates from clients/gateways.
- `fl_client.py`: Federated learning client; trains local autoencoder on device data.
- `hierarchical_fl.py`: Implements hierarchical FL (device → gateway → server).
- `dynamic_threshold.py`: Adaptive thresholding for anomaly detection.
- `explain_fl_shap.py`: SHAP-based feature importance for detected anomalies.
- `generate_alerts_shap.py`: Real-time alert generation with SHAP explanations.
- `nlp_shap_explainer.py`: NLP-based translation of SHAP outputs to human-readable alerts.

## Getting Started
1. **Install Requirements**
   - Python 3.8+
   - Install dependencies:
     ```bash
     pip install -r requirements.txt
     ```
2. **Data Preparation**
   - Place raw network traffic CSVs in the appropriate data directory.
   - Run `chunked_preprocess.py` and `data_preparation.py` to prepare device datasets.
3. **Federated Training**
   - Start the server: `python fl_server.py`
   - Start clients (on separate devices or processes): `python fl_client.py --device_id <ID>`
   - For hierarchical FL, use `hierarchical_fl.py`.
4. **Anomaly Detection & Alerts**
   - Use `generate_alerts_shap.py` for real-time detection and alerting.
   - Use `explain_fl_shap.py` and `nlp_shap_explainer.py` for explainability.

## Example Usage
```bash
python fl_server.py
python fl_client.py --device_id ECG-1
python hierarchical_fl.py
python generate_alerts_shap.py
```

## License
Specify your license here (e.g., MIT, Apache 2.0).

## Acknowledgements
- Built with [Flower](https://flower.dev/) for federated learning.
- Uses [SHAP](https://github.com/slundberg/shap) for explainability.

## Sample Dashboard

### IoMT Alerts & Explainability Dashboard

![IoMT Alerts & Explainability Dashboard](/dashboard_overview.png)

This dashboard provides a summary of total, critical, and warning alerts, as well as device monitoring status. It includes detailed explanations and downloadable reports for each alert.

---

### Threat Assessment & Recommendations

![Threat Assessment & Recommendations](/threat_assessment.png)

The detailed view offers a threat assessment (e.g., SYN Flood), business context, and prioritized recommended actions for incident response.
