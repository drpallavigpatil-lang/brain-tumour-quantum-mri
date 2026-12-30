# Hybrid quantum-classical models for brain tumour MRI classification

Code for the paper *Patient-level evaluation and selective referral of hybrid quantum-classical models for brain tumour MRI classification*.

It compares four classifier heads trained on the same frozen image features:

| Head | Description |
|---|---|
| `quantum` | 6-qubit, 2-layer variational circuit with entanglement (36 circuit parameters) |
| `no_entangle` | The same circuit without CNOT gates (36 circuit parameters) |
| `classical` | A size-matched classical layer (36 parameters) |
| `linear` | A linear classifier on all image features |

Evaluation uses patient-grouped five-fold cross-validation, temperature scaling, patient-level probabilities, selective referral and patient-clustered bootstrap confidence intervals.

> This is a research prototype. It must not be used for diagnosis.

## Data

The images are not stored here. Download the brain tumour dataset by Jun Cheng from figshare: https://doi.org/10.6084/m9.figshare.1512427

It has 3,064 contrast-enhanced T1-weighted slices from 233 patients. Unzip every `.mat` file into one folder.

## Run in Google Colab

Open `brain_tumour_colab.ipynb` in Colab and run the cells from top to bottom.

## Run on your computer

```bash
pip install -r requirements.txt

# Quick check (do not report these numbers)
python brain_tumour_quantum.py --data path/to/mat_folder --seeds 1 --epochs 10 --boot 100 --out test_results

# Main analysis: ResNet-18, one seed
python brain_tumour_quantum.py --data path/to/mat_folder --seeds 1 --out results

# Sensitivity analyses: five seeds
python brain_tumour_quantum.py --data path/to/mat_folder --backbone densenet121 --out results_densenet
python brain_tumour_quantum.py --data path/to/mat_folder --backbone efficientnet_b0 --out results_efficientnet

# Black-only Figures 2 and 3
python make_figures.py results
```

## Output files

| File | Content |
|---|---|
| `table1_dataset.csv` | Dataset summary |
| `table2_image_level.csv` | Image-level results |
| `table3_patient_level.csv` | Patient-level results |
| `table4_differences.csv` | Quantum minus each control, with 95% confidence intervals |
| `table5_noise.csv` | Results with simulated depolarising noise |
| `predictions.csv` | Test-fold probabilities |
| `fig_risk_coverage.png`, `fig_confusion_quantum.png` | Figures |

Small differences between runs are possible with other hardware or package versions.
