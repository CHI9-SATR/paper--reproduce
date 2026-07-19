# paper--reproduce
Information-Efficient Physiological Pretraining for Personalized Glucose Forecasting: Distributional Gap Diagnosis and Cross-Patient Comparison
# Data Verification Package

Code, data, and results for: **"Information-Efficient Physiological Pretraining for Personalized Glucose Forecasting: Distributional Gap Diagnosis and Cross-Patient Comparison"** (IEEE JBHI).

All scripts use fixed random seeds (0–4). Every reported value in the manuscript traces to a JSON field in `results/`.

## Environment

| Component | Version |
|-----------|---------|
| Python | ≥ 3.10 |
| PyTorch | ≥ 2.0 |
| simglucose | ≥ 0.2.11 |
| NumPy, SciPy, Pandas, scikit-learn, Matplotlib | latest stable |

```bash
pip install -r requirements.txt
```

Tested on Ubuntu 22.04 and Windows 11.

## Reproduction

Run scripts in order. Pre-generated data in `data/` lets you skip steps 1–2.

```bash
# 1. Generate simulation pretraining data (~20 min)
python code/gen_sim_data_v3.py       # → data/sim_windows_v3.npz

# 2. Preprocess Manchester (~5 min) — skip if using provided manchester_windows.npz
python code/prep_manchester.py       # → data/manchester_windows.npz

# 3. Core results
python code/s2r_final_eval.py        # → Table I (data efficiency), Table IV (HH-Loss), Table VII (Clarke EGA)
python code/metrics_eval.py          # → Table VII (RMSE/MAE/Clarke, multi-horizon)
python code/s2r_baselines.py         # → Table II (architecture generality)
python code/bootstrap_eval.py        # → Table III (per-patient bootstrap)
python code/sim_realism.py           # → Table VI (domain-gap diagnosis, Ohio)
python code/realism_dist.py          # → Table VI (Manchester + distribution stats)
python code/s2r_multitask.py         # → Table V (multi-task classification)
python code/s2r_patient_transfer.py  # → Table IX (patient-to-patient transfer)
python code/multimodal_ablation.py   # → Table VIII (CGM-only vs multimodal)
python code/tsne_manifold.py         # → Fig. 8 (t-SNE visualization)
```

Each script writes one or more JSON files to `results/`.

## Result verification

All result JSONs follow the same schema: `{ "metric": [mean, half_CI], "per_seed": [seed0, ..., seed4] }`.
CI uses t-distribution with df = 4 (K = 5 seeds).

| Manuscript table | JSON file | Key fields |
|-----------------|-----------|------------|
| Table I | `final_eval_results.json` | `Ohio.data_eff`, `Manchester.data_eff` |
| Table II | `baselines_results.json` | Per-architecture RMSE arrays |
| Table III | `bootstrap_results.json` | `paired_diff_CI` |
| Table IV | `final_eval_results.json` | `Ohio.hh_mse`, `Ohio.hh_hh` |
| Table V | `multitask_results.json` | `rmse`, `auc_hypo`, `auc_hyper` |
| Table VI | `realism_dist_results.json` | `zero_shot`, `finetune` arrays |
| Table VII | `metrics_results.json` | `Ohio.30min.rmse`, `Ohio.30min.clarke` |
| Table VIII | `multimodal_results.json` | Per-seed RMSE arrays |
| Table IX | `patient_transfer_results.json` | `Ohio_to_Manchester`, `Manchester_to_Ohio` |

## Data sources

| Dataset | Access | Citation |
|---------|--------|----------|
| OhioT1DM | Data Use Agreement required | C. Marling and R. Bunescu, KDH 2020. [PMC7881904](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7881904) |
| T1D-UOM Manchester | CC-BY-4.0 | A. Alsuhaymi et al., *Sci. Data*, vol. 12, 1379, 2025. [doi:10.1038/s41597-025-05695-1](https://doi.org/10.1038/s41597-025-05695-1) |
| UVA/Padova Simulator | via simglucose | C. Dalla Man et al., *J. Diabetes Sci. Technol.*, 2014; B. Kovatchev et al., *J. Diabetes Sci. Technol.*, 2009 |

## Citation

If you use this code or data, please cite:

```bibtex
@article{sim2realCGM2025,
  title  = {Information-Efficient Physiological Pretraining for Personalized
            Glucose Forecasting: Distributional Gap Diagnosis and Cross-Patient
            Comparison},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2025},
  note    = {Under review}
}
```

## License

Code: MIT. Simulation data: CC-BY-4.0. Real-patient data: see original sources.
