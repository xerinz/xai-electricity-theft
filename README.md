# TODO: project name

An explainable AI (XAI) system that helps household consumers check their electricity meter for unusual usage that may be theft, and explains why and when it was flagged.

Built for the **INCEPTRIX 3.0 hackathon** (Round 1 submission).

> **Status:** early prototype. The data is simulated, there is no physical hardware yet, and the demo app currently uses a simple temporary rule instead of the trained model.

---

## Problem

Households face high electricity bills and possible electricity theft. A normal AI model can flag a meter, but it cannot say *why*. Our system shows the reason, so the consumer gets evidence and not just an alert.

## How it works

1. A meter produces a reading every 15 minutes.
2. The readings are saved as a CSV file.
3. The app reads the CSV, draws the usage graph, and checks for unusual usage.
4. If something looks unusual, the app shows a result with a plain-language reason.

Right now, step 3 uses a temporary rule: a reading above **1.6 times the usual usage for that time of day** is flagged. Connecting the trained XAI model is planned (see [Roadmap](#roadmap)).

## Features so far

- Simulated smart-meter data: 15-minute readings for 30 days
- Three scenarios: normal home, theft, and load shedding
- Two ways to generate the same CSV format: a Python script and an ESP32 sketch (simulated in Wokwi)
- Streamlit demo app:
  - Upload a CSV
  - See the usage graph
  - Get a result with a plain-language reason
  - Run a "live meter" simulation

## Data format

The CSV files have these columns:

| Column | Meaning |
|---|---|
| `timestamp` | Date and time of the reading (every 15 minutes) |
| `kwh` | Electricity usage reading in kWh |
| `power_on` | Whether power was on at that time. TODO: confirm the exact values (for example 1 and 0) |
| `theft` | The answer key for the simulated data. **It is not given to the model as input.** |

The three scenarios:

| Scenario | Description |
|---|---|
| Normal home | Regular usage, no theft |
| Theft | Extra usage between 1 AM and 4 AM, starting from day 15 |
| Load shedding | Daily power cuts, no theft |

The load shedding scenario is included so that a power cut is not mistaken for theft.

## Project structure

```
TODO: confirm final names
├── make_data.py      # Python script that generates the simulated CSV data
├── sketch.ino        # ESP32 sketch (simulated in Wokwi) that produces the same CSV format
├── app.py            # Streamlit demo app
├── TODO: model files
└── TODO: CSV files (one per scenario)
```

## Installation and how to run

Install the requirements:

```bash
pip install streamlit pandas
```

Run the app:

```bash
streamlit run app.py
```

To generate new data, run:

```bash
python make_data.py
```

## Demo

TODO: add a screenshot of the app here.

<!-- ![Demo screenshot](TODO-path-to-image.png) -->

## Model and explainability

- **Model:** TODO (model type, and the dataset name and size it was trained on)
- **Explainability method:** TODO (method, and what the explanation shows)

The demo app does not use the trained model yet. It uses the temporary rule described in [How it works](#how-it-works).

## Results

TODO: add precision, recall, F1 and the confusion matrix, and say clearly whether they were measured on simulated or real data.

## Limitations

- **The data is simulated.** Results on simulated data are not proof of real-world accuracy.
- **There is no physical hardware yet.** The ESP32 is a simulation (in Wokwi) of the planned sensor.
- **The demo app uses a simple temporary rule,** not the trained model.
- The system has not been tested on real meter data.

## Roadmap

- [ ] Real data input through a meter-reading sensor (ESP32) or a utility data import
- [ ] Connect the trained XAI model to the app
- [ ] Test on real data

## Team

| Name | Role |
|---|---|
| TODO | TODO |

## License

TODO
