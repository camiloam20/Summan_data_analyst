# Summan Data Analyst — Technical Assessment

**Camilo Alvarez Muñoz**

---

## Overview

This repository contains the solution to a two-module technical assessment covering operational analytics and industrial process optimization across two industry contexts: fashion retail manufacturing and plastic extrusion.

---

## Project Structure

```
.
├── data/
│   ├── raw/
│   │   ├── Historial_de_ordenes/
│   │   │   ├── Ordenes_de_trabajo.csv
│   │   │   ├── Lista_de_proveedores.csv
│   │   │   ├── Historial_de_ordenes.csv
│   │   │   └── Capacidad_de_proveedores.csv
│   │   └── Historico_extrusora/
│   │       └── historico_extrusora.csv
├── src/
│   └── order_assignment.py       # MILP optimization engine (Module 1)
├── notebooks/
│   ├── Modulo1.ipynb                 # Order assignment system
│   └── Modulo2.ipynb                 # Time series & energy efficiency analysis
└── requirements.txt
```

---

## Module 1 — Optimal Order Assignment System

### Problem

A fashion retail company subcontracts production to supplier workshops. Order-to-workshop assignment is done manually, which is inefficient and does not maximize production value. The goal is to design a decision system that automates this process.

### Constraints & Objectives

- **Maximize** the weighted value of assigned orders (order priority 1–3)
- A material type, once assigned to a supplier, must have **all** its orders assigned to the same supplier
- Supplier importance and historical experience with each material type must be factored in
- Assignment must respect each supplier's available production capacity (in minutes)
- Once orders are assigned, produce a **sequencing** that minimizes time-to-market based on priority

---

## Module 2 — Time Series: Energy Efficiency in Plastic Extrusion

### Problem

A plastic toy factory wants to reduce the Specific Energy Consumption (kWh/ton) of its extrusion process. Barrel heater temperatures are adjusted manually by operators based on experience, introducing high variability. The company needs:

1. **Shift segmentation** (Day: 06:00–17:59 / Night: 18:00–05:59) and a statistically rigorous comparison of the KPI between shifts, identifying shifts with the highest anomaly concentration.
2. **Validation or rejection** of the hypothesis that specific temperature profiles in the barrel heaters minimize motor energy consumption.

---

## Setup & Execution

### Requirements

```
Python 3.10+
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

### Running the Notebooks

```bash
jupyter notebook Modulo1.ipynb
jupyter notebook Modulo2.ipynb
```

**Note**: Module 1 requires the `src/order_assignment.py` module to be present in the parent directory. Ensure your working directory is the project root before launching.

---

## Dependencies

| Package           | Version | Usage                                            |
| ----------------- | ------- | ------------------------------------------------ |
| `pandas`          | 3.0.1   | Data manipulation                                |
| `numpy`           | 2.4.3   | Numerical computation                            |
| `matplotlib`      | 3.10.8  | Static visualizations                            |
| `seaborn`         | 0.13.2  | Statistical plots                                |
| `plotly`          | 6.6.0   | Interactive visualizations                       |
| `scipy`           | 1.17.1  | Statistical tests (Shapiro-Wilk, Mann-Whitney U) |
| `scikit-learn`    | 1.8.0   | StandardScaler, KMeans, silhouette_score         |
| `PuLP`            | 3.3.0   | MILP optimization (Module 1)                     |
| `loguru`          | 0.7.3   | Structured logging in optimization engine        |
| `python-dateutil` | —       | Relative date arithmetic (`relativedelta`)       |
| `Jinja2`          | 3.1.6   | Pandas Styler rendering in notebooks             |
| `nbformat`        | 5.10.4  | Notebook format compatibility                    |
| `ipykernel`       | 7.2.0   | Jupyter kernel                                   |
