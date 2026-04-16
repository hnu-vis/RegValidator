# RegValidator: Integrating Data Validation with Large Language Models for Regulation-Guided Tabular Anomaly Detection
This repository contains the official implementation for the paper: "Integrating Data Validation with Large Language Models for Regulation-Guided Tabular Anomaly Detection".

This repository includes:

The implementation of our method, RegValidator.
Scripts to evaluate the AUC-ROC and F1-score metrics reported in the paper.

---

## Overview

**RegValidator** is a training-free framework for **Regulation-guided Tabular Anomaly Detection (RTAD)**. It leverages regulatory knowledge and data distribution jointly to identify anomalies in real-world tabular data, such as medical insurance records.

**Key Features**

📜 **Regulation-guided Detection**
LLMs generate anomaly detection ideas from a regulatory compliance perspective, enabling the discovery of rule-based anomalies ignored by distribution-only methods.

📈 **Data-driven Validation**
Candidate rules are validated against data distributions to control false positives and ensure statistical reliability.

🎯 **Theoretical & Practical Guarantees**
The rule selection process is formulated as a Budgeted Maximum Coverage problem and solved with a constant-factor approximation algorithm, with strong empirical results on new benchmarks and a real-world deployment.

---

## Installation

Prerequisites
- Python 3.10+
- An available LLM API endpoint (compatible with OpenAI's API format)
- An available Oracle database (e.g., Oracle 19c) for data storage and querying.

Clone the repository:
```bash
git clone XXXX
cd RegValidator
```

Install the required packages:
```bash
pip install -r requirements.txt
```

---

## Dataset Pre-processing

We use three public fraud detection datasets:

* **[Healthcare Provider Fraud Detection Analysis (healthcare)](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis)**

* **[Fraud Detection Transactions Dataset (FDTD)](https://www.kaggle.com/datasets/samayashar/fraud-detection-transactions-dataset)**

* **[Credit Card Transactions Fraud Detection Dataset (creditcard)](https://www.kaggle.com/datasets/kartik2112/fraud-detection)**

### Setup

Download each dataset and place it in the corresponding subfolder under `.data/`:

```
.data/
 ├── healthcare/
 ├── creditcard/
 └── fdtd/
```

### Pre-processing

* **Healthcare**:
  Run `healthcare_merge.py` to merge raw files.

  ```bash
  python ./data/healthcare/healthcare_merge.py
  ```

* **All datasets**:
  Run `./data/xxx/xxx_test_construct.py` in each dataset folder to generate the test set required by our method.

After preprocessing, please load the processed data into an **Oracle database** for subsequent querying and evaluation.

### Data Information

For each dataset, the corresponding data information are stored in the `./data_info/` directory.

### Prompts

Dataset-specific prompts and related configuration information are stored in the `./dataset_config/` directory.

### Regulations

The regulations used in our experiments have been preprocessed and indexed as FAISS vector databases, stored in `./faiss_store/`.

To build a FAISS vector database for new regulations, run:

```bash
python load_regulations.py
```

---

## Run RegValidator

**`RegValidator.py`** is the main entry point that orchestrates all agents and provides an end-to-end pipeline.

Before running, you need to configure `config.py`, including:

- LLM API settings

- Database connection information

- Embedding model path

Then run **`RegValidator.py`** with the desired dataset name (`healthcare`, `fdtd`, or `ccfd`).

```bash
python RegValidator.py --dataset healthcare
```

---

## RegValidator Architecture

### Agent

All agents and related modules are implemented in the `./agents/` directory:

1. **`agent_policy_reader.py`**: Extracts anomaly detection ideas from dataset information and regulations.
2. **`agent_table_association.py`**: Identifies relevant tables and fields based on detection ideas and data information.
3. **`agent_sql_generator.py`**: Generates and refines SQL queries using review feedback.
4. **`agent_review.py`**: Executes generated SQL queries and collects syntax and strictness-related feedback.
5. **`agent_sql_executor.py`**: Executes the final SQL queries and stores results as CSV files.
6. **`agent_rule_generation.py`**: Generates validation rules to verify query results.
7. **`dists.py`**: Computes statistical metrics.
8. **`multi_field_diff_score.py`**: Computes statistical metrics for multi-field data.
   
### Evaluation

- **`RegValidator_evaluate.py`**: Validates SQL query results, computes anomaly scores, and reports **AUC-ROC** and **F1-score**.
