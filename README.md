# Reproducing Widar’s CSI correlation and Doppler tracking

Rahul Sharma · ECSE 4560/6560 Modern Communication Systems

This project compares subcarrier correlations for walking and standing in ReWiS and reproduces Widar’s unsigned path-length change rate (PLCR) extraction. The measured dataset supports the correlation comparison and a check of the tracker’s acceleration bound. Synthetic CSI with a known trajectory supports the accuracy comparison.

- [Final report](docs/Widar_Final_Project_Report.pdf)
- [Presentation slides (PDF)](docs/Widar_Presentation.pdf)
- [BibTeX references](docs/Widar_References.bib)

## Repository layout

| Path | Contents |
| --- | --- |
| `widar/widar_core.py` | Power preprocessing, correlation, PCA, STFT, and ridge tracking |
| `widar/rewis_decode.py` | Timestamped PCAP and Nexmon BCM4366 CSI decoding |
| `widar/run_rewis.py` | Matched-pair ReWiS analysis and measured figures |
| `widar/run_project.py` | Synthetic generation, tracker evaluation, and optional decoded-CSI CLI |
| `widar/plot_report_figures.py` | Figures 3–6, formatted from the measured and synthetic outputs |
| `tests/` | Decoder, correlation, and tracker tests |
| `data/` | Download and placement instructions |
| `docs/` | Report, slides, and references |

## Setup

The reported runs used Python 3.9.12 with NumPy 2.0.2, SciPy 1.13.1, and Matplotlib 3.9.4. A laptop can run both analyses offline after obtaining the data and Python dependencies. No SDR, Wi-Fi monitor, or MATLAB toolbox is required.

Run these commands from the repository root. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` and use the same install and test commands.

## Reproduce the results

1. Download the **raw PCAP CSI** archives linked from the [official ReWiS repository](https://github.com/Restuccia-Group/ReWiS). Place one complete set of `raw_CSI_pcap-*.zip` parts under `data/rewis/`. Keep the archives zipped. The project analyzed 48 walking and standing captures from the 1×1 setups across three environments at 20 and 80 MHz.
2. Run the measured and synthetic workflows, then render the report plots.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m widar.run_rewis --downloads data/rewis
python -m widar.run_project synthetic --seeds 12
python -m widar.plot_report_figures
```

On macOS or Linux, set the thread counts with `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

If the archives already live elsewhere, pass that directory to `--downloads`. Running `python -m widar.run_project synthetic --seeds 12` by itself produces the synthetic RMSE tables and the original synthetic plots without a dataset download. The report appendix names the standalone scripts from the research workspace. The module invocations above are their equivalents in this repository.

| Report item | Generated output | Expected runtime |
| --- | --- | --- |
| Figs. 1–2 | Geometry and processing schematics embedded in the PDF | — |
| Figs. 3–4 and Table II | `report_figures/widar_heatmaps.png`, `widar_pairs.png`, and `measured_results/correlation_sensitivity_summary.csv` | Measured batch about 1–3 min after download |
| Fig. 5 | `report_figures/widar_measured_ridge.png` and `measured_results/tracking_diagnostics.csv` | Same measured batch |
| Fig. 6 and Table III | `report_figures/widar_persistent_ridge.png`, `results/noise_summary.csv`, and `results/example_metrics.csv` | Synthetic sweep about 15–45 s |
| Figs. 3–6 formatting | `report_figures/` | About 5 s after both analyses finish |

In the primary 2–35 Hz comparison, walking leads in 3 of 24 pairs. All 48 constrained tracking runs satisfy the acceleration bound. The noise-only −15 dB condition gives mean RMSE near 0.321 m/s for framewise peak selection and 0.186 m/s for constrained tracking. ReWiS provides activity labels, so the measured experiment has no synchronized true PLCR for an RMSE comparison.

## Parameters and provenance

- `Config` in `widar/widar_core.py` defines the temporal passband, selected-tone count, STFT settings, and acceleration limit. The measured workflow uses both 0.125 s and 0.5 s STFT windows and gets carrier frequencies from the packet headers.
- The synthetic command controls the number of trials with `--seeds`. The main sweep uses seeds starting at 1000. The fixed persistent-reflection control uses seed 2026. Raw CSI archives and generated files are kept outside version control.
- The signal pipeline is a Python implementation of the processing described in [Widar, MobiHoc 2017](https://doi.org/10.1145/3084041.3084067). It adapts the passband to 2–35 Hz for ReWiS packet timing, compares two STFT durations, uses a matched standing reference for subcarrier selection, and reports unsigned PLCR.
- The Python decoder follows the packed-float format and FFT ordering documented by [Nexmon CSI](https://github.com/seemoo-lab/nexmon_csi). It uses the reference MATLAB reader and unpacker as format references and reconstructs floating-point values directly in Python. The [ReWiS paper](https://doi.org/10.1109/WoWMoM54355.2022.00027) and its dataset repository provide the measured recordings.
