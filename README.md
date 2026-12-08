# MITRE Capstone

## Project Overview

Our project focuses on using system telemetry and machine learning to identify possible cyberattacks and system disruptions.

We developed Lateral Eye, a cybersecurity detection application that uses the LANL cybersecurity dataset and two supervised Long Short-Term Memory (LSTM) models, ARGUS and LYNCEUS.

The application allows users to compare detection models, adjust detection thresholds, investigate suspicious authentication behavior, and visualize user and machine activity.

Our overall goal is to determine whether unusual system behavior may be related to a cyberattack, equipment malfunction, false alert, or another type of disruption.

## Team

**Nick Palmgren – Project Manager / Client Liaison**

Helps keep the team organized, manages project tasks, and communicates with our MITRE sponsor.

**Aaron Hoover – Requirements Analyst / Scribe**

Documents requirements, meeting notes, project decisions, and updates.

**Kameela Lawbaugh – Architect / Technical Lead / Lead Researcher**

Helps make technical decisions and leads research involving cybersecurity, data analysis, machine learning, MITRE ATT&CK, and MITRE ATLAS.

**Michael Cea-Garcia – Quality Assurance / Testing Lead**

Handles testing plans, checks functionality, and helps make sure the different parts of the project work correctly.

---

## Release notes

### Milestone 4 – Integration and Testing

For Milestone 4, we focused on integrating our machine learning models, improving detection and security scoring, developing visualizations, and testing the application.

### Implemented Features

- Integration of ARGUS and LYNCEUS into the Lateral Eye dashboard.
- Authentication event scoring using saved models.
- Adjustable detection thresholds.
- Detection outcome metrics (TP, FP, FN, TN).
- Authentication behavior heatmaps.
- Flagged user summaries and activity over time.
- Machine security scoring and alert tiers.
- Machine alert activity visualizations.
- Integrated pipeline script.
- Automated testing through pytest and GitHub Actions.

### Model Comparison

For our Milestone 4 demonstration, we used existing prediction exports and verified that both models evaluated identical events and labels.

| Dataset Information | Result |
|---|---:|
| Authentication events evaluated | 525,088 |
| Known red-team events | 25 |
| Other events | 525,063 |
| Unique users | 692 |
| Start timestamp | 150000 |
| End timestamp | 365214 |

Both models were evaluated using their saved thresholds corresponding to a target false positive rate of 0.001.

| Metric | ARGUS | LYNCEUS |
|---|---:|---:|
| Known attacks detected | 25/25 | 25/25 |
| Known attacks missed | 0 | 0 |
| Recall | 100% | 100% |
| Unconfirmed alerts | 1,292 | 1,796 |
| Unflagged unmatched events | 523,771 | 523,267 |
| Observed unmatched-event alert rate | 0.246% | 0.342% |
| Precision based on known labels | 1.90% | 1.37% |
| Flagged users | 115 | 163 |
| Red-team users detected | 5/5 | 5/5 |

Both models detected all 25 known attacks and all five users associated with known red-team activity. ARGUS generated 504 fewer unconfirmed alerts in this evaluation.

### Previous Model Comparison

In our previous comparison, both models evaluated a dataset containing 132 known red-team events.

| Metric | ARGUS | LYNCEUS |
|---|---:|---:|
| ROC-AUC | 1.0000 | 0.9999 |
| PR-AUC | 0.6341 | 0.6344 |
| Known attacks detected | 132/132 | 126/132 |
| Known attacks missed | 0 | 6 |
| Unconfirmed alerts | 1,008 | 582 |
| Precision | 11.58% | 17.80% |
| Recall | 100% | 95.45% |

LYNCEUS reduced unconfirmed alerts by approximately 42.3%, while ARGUS detected more known attacks.

The differences between these evaluations demonstrate the importance of retaining both models and comparing their performance across different datasets.

The current demonstration dataset has not been verified as independent of the training data.

### Machine Security

Machine security scoring categorizes machines into low, medium, and high alert tiers.

LYNCEUS identified 701 machines with alerts during the Milestone 4 demonstration.

| Alert Tier | Machines |
|---|---:|
| Low | 439 |
| Medium | 252 |
| High | 10 |
| Total | 701 |

Users can select individual machines, view alert counts, identify flagged users, and visualize alerts over time.

These tiers represent security indicators rather than confirmed machine compromise.

### Testing

The repository contains 26 automated tests across 10 test files.

- December 4, 2026: All 26 tests passed through GitHub Actions.
- December 5, 2026: All 26 tests passed locally on Windows 11 in 6.06 seconds.

Testing covers authentication analysis, behavioral features, detection rules, risk scoring, attack labeling, ATT&CK technique tagging, process correlation, DNS profiling, and component integration.

GitHub Actions results:

https://github.com/Potater92/mitre-capstone/actions/runs/47410786303

### Differences from the Project Plan

Both supervised models have been integrated into the Lateral Eye dashboard, along with machine security scoring and interactive visualizations.

The current application focuses primarily on authentication-based threat detection. Complete disruption classification and additional telemetry integration remain future work.

The integrated pipeline has been implemented but requires further testing and consistent output paths. Our demonstration uses existing prediction exports and machine scoring results with local adjustments for dashboard compatibility.

Machine functionality scoring is implemented but was not calculated for this demonstration because historical host activity data was unavailable.

---

## Main Project Areas

Our project is divided into five areas:

1. **Data Collection and Processing**
   - Understand telemetry data.
   - Clean and organize datasets.
   - Extract data from different time ranges.
   - Prepare data for analysis.

2. **Analysis and Detection**
   - Look for unusual system behavior.
   - Compare known attacks with other activity.
   - Test detection rules.
   - Develop machine learning approaches.

3. **MITRE Mapping**
   - Connect findings to relevant MITRE ATT&CK techniques.
   - Research MITRE ATLAS when applicable.
   - Explain why certain behavior may be suspicious.

4. **Risk and Impact**
   - Estimate attack confidence.
   - Estimate system functionality confidence.
   - Evaluate how detected activity may affect a system.

5. **Visualization**
   - Display detection results.
   - Show detection scores.
   - Present MITRE mappings.
   - Make system activity easier to understand.

## LANL Dataset

We are currently working with the Los Alamos National Laboratory (LANL) cybersecurity dataset.

Dataset: https://lanl.ma.ic.ac.uk/data/cyber1/

The dataset contains:

- Authentication data
- Process data
- DNS data
- Network-flow data
- Red-team data

We started with authentication data and have since added process analysis and initial DNS profiling.

The red-team file contains known attack activity, which allows us to check whether our detection methods are identifying those events.

Events that are not labeled as attacks are not automatically considered harmless.

### Analysis Time Ranges

| Analysis | Time Range |
|---|---|
| Initial expanded analysis | 150000–230000 |
| Additional validation window | 390001–470000 |
| Milestone 4 demonstration | 150000–365214 |

We selected smaller sections of the dataset because the full files are very large and difficult to work with all at once.

Using different time ranges allows us to investigate whether our findings remain consistent across different parts of the dataset.

---

## Authentication Analysis

### Initial Analysis

We started by analyzing authentication activity for `U748@DOM1`, one of the users with known red-team activity.

The original window contained:

- 224 authentication events
- 30 unique source computers
- 31 unique destination computers
- 7 known attack events

We compared the known attacks with the user's other authentication activity to look for differences.

### Expanded Analysis

We later expanded the analysis to include five users with known red-team activity:

- `U620@DOM1`
- `U748@DOM1`
- `U6115@DOM1`
- `U636@DOM1`
- `U1723@DOM1`

Results:

| Metric | Result |
|---|---:|
| Total authentication events | 3,811 |
| Known attacks | 23 |
| Other events | 3,788 |
| Users analyzed | 5 |

These users were selected because they appeared in the red-team data during our chosen time range.

### Authentication Features

We created several features to compare authentication behavior:

- New source computer
- New destination computer
- Source computer frequency
- Destination computer frequency
- Authentication type
- NTLM usage
- Authentication events within five minutes
- Unique destinations within five minutes

These features help us look at how a user's behavior changes during known attacks.

### What We Found

All 23 known attacks in this window used NTLM authentication.

However, NTLM also appeared in other activity, so we cannot use it alone to determine whether something is an attack.

We also found that attacks sometimes involved computers that users rarely connected to.

For example, all seven of the original U748 attacks came from computer `C17693`.

This was useful for investigating those events, but we do not want our models to simply memorize that computer.

Our goal is to identify patterns that could also work on different computers and time ranges.

## Initial Risk Score

We created a basic risk score using:

- New destinations
- NTLM authentication
- Rare source computers
- Rare destination computers

Results:

| Activity | Average Risk Score |
|---|---:|
| Other authentication activity | 9.95 |
| Known attacks | 40.00 |

Known attacks generally received higher scores, but there was still overlap between the two groups.

Some events without known attack labels received high scores, and some known attacks received lower scores.

This showed us that we need more information than authentication data alone.

The initial risk score is experimental and is not an actual probability of an attack.

---

## Sigma-Inspired Detection

We installed PySigma 2.0.1 and downloaded the SigmaHQ rules repository.

We have not run the official SigmaHQ rules against the LANL dataset yet. Instead, we created custom detection rules based on similar ideas.

### Detection Rules

1. **Unusual Destination:** Checks for newly observed destinations with low usage frequency.
2. **Multiple Destinations:** Checks whether a user connects to at least five different destinations within five minutes.
3. **Authentication Burst:** Checks whether at least ten authentication events occur within five minutes.

### Results

| Metric | Result |
|---|---:|
| Events analyzed | 3,811 |
| Known attacks | 23 |
| Attacks detected | 15 |
| Attacks missed | 8 |
| Total alerts | 2,678 |
| Recall | 65.22% |

The combined rules detected 15 out of 23 known attacks but also flagged a large number of other events.

This helped us see that simply counting authentication activity was not enough.

## Rarity Threshold Analysis

We then tested whether uncommon source and destination computers were better indicators of suspicious activity.

Instead of using the total number of times a computer appeared in the entire dataset, we counted how often it had appeared previously.

This keeps the analysis from using future events to evaluate earlier ones.

### Results

| Threshold | Attacks Detected | Other Events Flagged | Recall |
|---|---|---:|---:|
| 1 | 3/23 | 27 | 13.04% |
| 2 | 3/23 | 93 | 13.04% |
| 3 | 7/23 | 132 | 30.43% |
| 5 | 10/23 | 238 | 43.48% |
| 10 | 15/23 | 456 | 65.22% |
| 15 | 16/23 | 640 | 69.57% |
| 20 | 20/23 | 837 | 86.96% |
| 25 | 23/23 | 1,016 | 100.00% |

At a threshold of 20, we detected 20 of the 23 known attacks.

At 25, we detected all 23 attacks, but also flagged 1,016 events without known attack labels.

The higher threshold detected more attacks but also produced more alerts.

These results are based on the initial time window and require further validation.

---

## Process Data Analysis

After working with authentication data, we started looking at process activity.

The process dataset records when processes start and end on different computers.

We wanted to see whether there were differences in process activity around known attacks.

Process dataset: https://lanl.ma.ic.ac.uk/data/cyber1/proc.txt.gz

### Extracting the Process Data

We created `extract_process_window.py` to extract process events from timestamps `150000` through `230000`.

| Metric | Result |
|---|---:|
| Events read | 17,855,081 |
| Events saved | 5,588,686 |

The extracted file is called `proc_attack_window_large.txt` and is approximately 186 MB.

We keep this file outside the GitHub repository because of its size.

### Process Analysis Results

We created `process_analysis.py` to look at process starts, ends, users, computers, and process frequencies.

| Metric | Result |
|---|---:|
| Total process events | 5,588,686 |
| Process starts | 4,392,157 |
| Process ends | 1,196,529 |
| Unique users | 14,991 |
| Unique computers | 6,470 |
| Unique process identifiers | 4,413 |

### Most Common Processes

| Process | Starts |
|---|---:|
| P16 | 1,224,889 |
| P5 | 504,709 |
| P14 | 223,922 |
| P13 | 210,503 |
| P25 | 174,242 |
| P7 | 140,261 |
| P8 | 124,987 |
| P21 | 86,639 |
| P9 | 86,564 |

The LANL dataset uses anonymized process identifiers, so we do not know the actual program names.

We are focusing on how often processes appear and whether that activity changes around attacks.

## Comparing Process Activity with Known Attacks

We created `process_attack_correlation.py` to look at process activity around the 23 known red-team authentication events.

For each event, we checked the source and destination computers within five minutes before and after the authentication.

| Metric | Result |
|---|---:|
| Known attacks | 23 |
| Computer windows analyzed | 46 |
| Average destination process starts | 26.30 |
| Median destination process starts | 16 |
| Maximum destination process starts | 79 |
| Average source process starts | 0 |

One thing we noticed was that computer `C17693`, which appeared as the source of the known attacks, did not have any process records in our extracted dataset.

That does not mean the computer had no processes running. It means we do not have process data for it in this window.

We did find process activity on destination computers. For example, computer `C231` had 77 process starts near one known attack and 79 near another.

## Process Behavior Comparison

We created `compare_process_behavior.py` to compare process activity around known attacks with other authentication activity.

We excluded events without the needed destination process data and unlabeled events that occurred too close to known attacks on the same destination computer.

This left us with:

- 22 known attacks
- 3,381 other authentication events
- 3,403 total events

| Metric | Known Attacks | Other Events |
|---|---:|---:|
| Average process starts | 27.50 | 4.75 |
| Average unique processes | 13.68 | 2.75 |

Known attack windows had about 5.8 times more process starts on average and more unique process identifiers.

This suggests that process activity could help identify suspicious behavior. However, we still need to determine whether the difference is related to the attacks or whether some computers are naturally more active than others.

Some observation windows also overlap, which limits our conclusions.

---

## Machine Learning

We developed two supervised LSTM models to identify potentially suspicious authentication activity.

Both models use sequences of authentication events and behavioral features to generate detection scores.

### ARGUS

ARGUS is our supervised LSTM model developed to identify suspicious authentication patterns using historical user activity.

The model evaluates authentication behavior and generates a score for each evaluated event.

### LYNCEUS

LYNCEUS is an alternative supervised LSTM developed through several experimental versions.

Version 4 includes additional behavioral features, separate authentication-field embeddings, chronological evaluation, and data leakage testing.

The goal was to investigate whether changes to the model could improve detection performance and reduce unconfirmed alerts.

### Detection Thresholds

Both models support different detection thresholds associated with target false positive rates:

- 0.01
- 0.001
- 0.0001

Changing the detection threshold affects how many events are flagged.

Lower score thresholds generally identify more suspicious activity but may generate more alerts. Higher score thresholds are more restrictive but may miss known attacks.

The target false positive rate does not guarantee that the same rate will be observed on new data.

Model scores are not calibrated probabilities of an attack.

## Lateral Eye Dashboard

Lateral Eye is our interactive Streamlit dashboard for displaying detection results.

The dashboard includes:

- ARGUS and LYNCEUS model selection.
- Authentication activity overview.
- Adjustable detection thresholds.
- Known attack detection rates.
- Detection outcome summaries.
- Authentication behavior heatmaps.
- Flagged user summaries.
- User activity over time.
- Machine security tiers.
- Individual machine activity.
- Machine alerts over time.

### Detection Outcome Metrics

The dashboard displays four detection outcomes based on available LANL labels:

| Metric | Description |
|---|---|
| True Positive (TP) | A known attack that was detected. |
| False Positive (FP) | An event without a known attack label that was flagged. |
| False Negative (FN) | A known attack that was missed. |
| True Negative (TN) | An event without a known attack label that was not flagged. |

The false positive and true negative categories are based on available red-team labels. Events without known attack labels are not independently verified as benign.

### Authentication Behavior Heatmap

The authentication behavior heatmap compares behavioral features across detection outcomes, including:

- New destination computers.
- New computer connections.
- New source computers.
- Rapid authentication.
- Multiple recent new destinations.

### Flagged User Activity

Users can investigate flagged accounts, view alert counts, identify detected red-team events, and compare activity over time.

### Machine Security and Functionality

Machine security scoring uses model-generated alerts to categorize machines into low, medium, and high alert tiers.

Machine functionality scoring compares observed logon activity with historical activity baselines when the required data is available.

These indicators do not confirm whether a machine is compromised or functioning correctly.

---

## Current Analysis Files

### Authentication

**`analysis/authentication/analyze_lanl.py`**

Loads authentication and red-team data and analyzes U748 activity.

**`analysis/authentication/feature_analysis.py`**

Creates authentication features for U748.

**`analysis/authentication/compare_behavior.py`**

Compares known attacks with other authentication activity.

**`analysis/authentication/risk_score.py`**

Calculates our initial authentication risk score.

**`analysis/multi_user_analysis.py`**

Expands authentication analysis across multiple users.

**`analysis/authentication/sigma_detection.py`**

Tests our Sigma-inspired detection rules.

**`analysis/authentication/rarity_threshold_analysis.py`**

Tests different source and destination rarity thresholds.

**`analysis/authentication/lateral_movement.py`**

Analyzes authentication activity related to potential lateral movement.

### Process

**`analysis/process/extract_process_window.py`**

Extracts process data from the selected timestamp window.

**`analysis/process/process_analysis.py`**

Analyzes process starts, ends, and frequencies.

**`analysis/process/process_attack_correlation.py`**

Looks at process activity around known red-team events.

**`analysis/process/compare_process_behavior.py`**

Compares process activity near known attacks with other authentication events.

### DNS

**`analysis/dns/profile_dns.py`**

Profiles DNS data for further analysis.

### Machine Learning

**`analysis/ml/per_user_lstm_supervised_features.py`**

Contains ARGUS model training and behavioral feature processing.

**`analysis/ml/per_user_lstm_supervised_v4.py`**

Contains LYNCEUS model training and behavioral feature processing.

**`analysis/ml/score_new_data_features.py`**

Uses the saved ARGUS model to score authentication events.

**`analysis/ml/score_new_data_v4.py`**

Uses the saved LYNCEUS model to score authentication events.

**`analysis/ml/machine_scores.py`**

Generates machine security tiers and functionality indicators when the required data is available.

### Data Processing

**`data/largerWindowFinal.py`**

Creates a larger labeled authentication dataset with chronological training, validation, and testing splits.

**`data/host_activity_counts.py`**

Calculates hourly logon activity for individual machines.

### Dashboard

**`dashboard/app.py`**

Main Lateral Eye Streamlit application.

**`dashboard/model_results.py`**

Displays model detection results, behavioral heatmaps, and flagged user activity.

**`dashboard/machine_results.py`**

Displays machine security and functionality indicators.

**`dashboard/export_predictions.py`**

Exports authentication prediction results.

### Pipeline

**`run_pipeline.py`**

Connects data preparation, model scoring, machine scoring, and dashboard launching. Further end-to-end integration testing is needed.

---

## Current Output Files

### Authentication

- `output/u748_features.csv`
- `output/u748_risk_scores.csv`
- `output/multi_user_features.csv`
- `output/multi_user_features_large.csv`
- `output/sigma_detection_results.csv`
- `output/sigma_detection_summary.csv`
- `output/rarity_threshold_comparison.csv`

### Process

- `output/process_frequency.csv`
- `output/process_attack_correlation.csv`
- `output/process_behavior_comparison.csv`

### Machine Learning

Generated locally:

- `scored_events.csv`
- `scored_events_users.csv`
- `machine_summary.csv`
- `machine_hourly.csv`
- `run_info.csv`

These files contain event predictions, user summaries, machine security indicators, and model configuration information.

Large generated files are stored locally.

---

## How to Run

Clone the repository:

```bash
git clone https://github.com/Potater92/mitre-capstone.git
cd mitre-capstone
```

### Create a Virtual Environment

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The current requirements file includes CUDA-specific PyTorch packages. CPU-only and Apple Silicon computers require compatible PyTorch versions instead.

### Data Setup

Download the required data from:

https://lanl.ma.ic.ac.uk/data/cyber1/

The current analysis uses:

- `auth.txt.gz`
- `proc.txt.gz`
- Red-team data

Large authentication and process files are kept locally and are not included in the repository.

The scripts require the relevant input files to be available at their configured paths.

### Run Authentication Analysis

```bash
python analysis/multi_user_analysis.py
```

### Run Sigma-Inspired Detection

```bash
python analysis/authentication/sigma_detection.py
```

### Run Rarity Threshold Analysis

```bash
python analysis/authentication/rarity_threshold_analysis.py
```

### Run Process Analysis

```bash
python analysis/process/process_analysis.py
```

### Run Process Attack Correlation

```bash
python analysis/process/process_attack_correlation.py
```

### Run Process Comparison

```bash
python analysis/process/compare_process_behavior.py
```

The process scripts require the extracted process window, and some scripts also use authentication output files generated earlier.

### Run Lateral Eye

```bash
python -m streamlit run dashboard/app.py
```

Open:

http://localhost:8501

Select ARGUS or LYNCEUS using the model selection menu.

The dashboard requires the following locally generated files:

```text
output/
├── lstm_predictions_aaron.csv
├── lstm_predictions_v4.csv
├── lstm_predictions_test_summary.json
├── machine_aaron/
│   ├── machine_summary.csv
│   ├── machine_hourly.csv
│   └── run_info.csv
└── machine_v4/
    ├── machine_summary.csv
    ├── machine_hourly.csv
    └── run_info.csv
```

For our demonstration, we copied existing model predictions and machine scoring results from `analysis/ml/export/` into the corresponding dashboard directories.

The authentication summary was updated to match the evaluated dataset. Missing machine functionality values were left blank and marked `not_computed`.

### Integrated Pipeline

View the available pipeline arguments:

```bash
python run_pipeline.py --help
```

The pipeline requires prepared authentication data and saved model checkpoints.

The raw-data preparation script referenced by the pipeline is not currently committed, and the pipeline output paths require further integration with the dashboard.

### Run Model Comparison Dashboard

The separate model comparison dashboard is available in the `model-comparison` branch.

```bash
git switch model-comparison
python -m streamlit run dashboard/v4_comparison_dashboard.py
```

Save any local changes before switching branches.

### Run Automated Tests

```bash
python -m pytest tests/ -v
```

The automated tests also run through GitHub Actions when changes are pushed to the configured branches.

---

## Current Project Status

### What We Have Working

- Authentication and process data analysis.
- Multi-user behavioral feature extraction.
- Red-team event labeling.
- Authentication risk scoring.
- Sigma-inspired detection rules.
- Rarity threshold analysis.
- Authentication and process correlation.
- Initial DNS profiling.
- Initial MITRE ATT&CK technique tagging.
- ARGUS and LYNCEUS supervised LSTM models.
- Model comparison and authentication scoring.
- Machine security scoring.
- Interactive Lateral Eye dashboard.
- Automated testing.

### What We Still Need

- Further pipeline integration and testing.
- Independent model validation.
- Machine functionality scoring validation.
- Complete disruption classification.
- Additional telemetry integration.
- Further MITRE ATT&CK and ATLAS mapping.
- Additional attack-path visualizations.

## Next Steps

- Improve pipeline integration and testing.
- Validate both models using additional datasets.
- Test machine functionality scoring using historical host activity.
- Expand telemetry analysis to include additional data sources.
- Improve disruption classification and MITRE ATT&CK and ATLAS mapping.
- Explore using Apache CALDERA to evaluate both models against telemetry collected from controlled attack emulations.

---

## Technologies

- Python
- pandas
- NumPy
- PySigma
- PyTorch
- scikit-learn
- Streamlit
- Plotly
- Matplotlib
- pytest
- GitHub
- GitHub Actions
- MITRE ATT&CK
- MITRE ATLAS

## Project Milestones

### Milestone 1 – Requirements and Research

- Understand the project goals.
- Meet with the MITRE sponsor.
- Identify requirements.
- Research relevant technologies.
- Define the project scope.

### Milestone 2 – System Design and Data

- Design the initial architecture.
- Select tools.
- Understand the LANL datasets.
- Begin processing data.
- Plan the MITRE mapping approach.

### Milestone 3 – Core Prototype

- Build the initial analysis system.
- Begin disruption classification.
- Begin MITRE mapping.
- Create confidence scoring.
- Begin dashboard development.

### Milestone 4 – Integration and Testing

- Connect different system components.
- Improve confidence scoring.
- Integrate ARGUS and LYNCEUS.
- Add interactive visualizations.
- Compare detection results.
- Test implemented functionality.

### Milestone 5 – Final Prototype

- Complete system integration.
- Improve detection and classification.
- Display additional MITRE mappings.
- Improve confidence scoring.
- Complete remaining visualizations.
- Finish testing and documentation.

---

## Repository Structure

```text
mitre-capstone/
├── analysis/
│   ├── authentication/
│   │   ├── analyze_lanl.py
│   │   ├── compare_behavior.py
│   │   ├── feature_analysis.py
│   │   ├── lateral_movement.py
│   │   ├── risk_score.py
│   │   ├── sigma_detection.py
│   │   └── rarity_threshold_analysis.py
│   │
│   ├── process/
│   │   ├── extract_process_window.py
│   │   ├── process_analysis.py
│   │   ├── process_attack_correlation.py
│   │   └── compare_process_behavior.py
│   │
│   ├── dns/
│   │   └── profile_dns.py
│   │
│   ├── ml/
│   │   ├── model/
│   │   │   ├── supervised_lstm.pt
│   │   │   └── supervised_lstm_v4.pt
│   │   ├── lstm_model.py
│   │   ├── machine_scores.py
│   │   ├── per_user_lstm_supervised_features.py
│   │   ├── per_user_lstm_supervised_v4.py
│   │   ├── score_new_data_features.py
│   │   └── score_new_data_v4.py
│   │
│   ├── sigmaRuleYAMLs/
│   └── multi_user_analysis.py
│
├── dashboard/
│   ├── assets/
│   ├── app.py
│   ├── export_predictions.py
│   ├── machine_results.py
│   └── model_results.py
│
├── data/
│   ├── host_activity_counts.py
│   ├── largerWindowFinal.py
│   └── redteam.txt
│
├── output/
├── tests/
├── .github/
│   └── workflows/
│       └── qa-tests.yml
├── run_pipeline.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Additional Development Branches

### main

Primary integrated application, including ARGUS, LYNCEUS, machine scoring, Lateral Eye, automated tests, and the integrated pipeline.

### qa-testing

Quality assurance and dashboard development, including automated tests, GitHub Actions, detection metrics, behavioral heatmaps, flagged user activity, and machine-level visualizations.

Major functionality from this branch has been merged into main.

### supervised

Supervised LSTM development, including ARGUS, authentication behavioral features, model training, scoring scripts, and experimental process-based learning approaches.

### supervised-v4

Alternative supervised LSTM development, including multiple model versions, LYNCEUS, additional behavioral features, model auditing, data leakage testing, and comparison scripts.

### model-comparison

Separate Streamlit dashboard comparing previously recorded ARGUS and LYNCEUS performance, including recall, precision, ROC-AUC, PR-AUC, and unconfirmed alerts.

### time-window-validation

Additional authentication and process data extraction for timestamps `390001` through `470000`.

This branch supports validation across different parts of the LANL dataset.

### supvervised

Earlier experimental supervised LSTM implementations, including Versions 1 through 3.

This branch is retained for development history.

The main branch contains the primary application for Milestone 4. The additional branches contain supporting implementations, testing, and experimental work.

## Known Limitations

- We are using selected portions of the LANL dataset.
- Events without known attack labels are not necessarily benign.
- Model scores are not calibrated probabilities of an attack.
- Detection thresholds require further independent validation.
- Process names are anonymized.
- Some computers do not have recorded process data.
- Some process observation windows overlap.
- Machine security tiers do not confirm machine compromise.
- Machine functionality scoring requires historical host activity data.
- Complete disruption classification and end-to-end pipeline validation remain incomplete.

## Summary

So far, we have analyzed authentication and process activity, developed detection rules and two supervised LSTM models, and integrated both models into the Lateral Eye dashboard.

Our results show that detection performance and unconfirmed alerts can vary between models and datasets. We have also implemented machine security indicators, interactive visualizations, and automated testing.

Our next steps are to improve integration, validate our detection results on independent data, and complete the remaining disruption classification and visualization features.
