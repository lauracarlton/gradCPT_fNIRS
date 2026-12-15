# gradCPT fNIRS / fMRI: code for the paper figures

From the raw fNIRS files (`.snirf`, `events.tsv`) and the fMRI parcel time series to every figure.

## Data
Set the locations in [`config/paths.yaml`](config/paths.yaml).
```
<fnirs_root>/sub-XXX/nirs/sub-XXX_task-gradCPT_run-NN_{nirs.snirf, events.tsv}
<fnirs_root>/derivatives/fw/probe/Adot.nc                       forward model (Monte Carlo sensitivity matrix)
<fmri_root>/parcel_labels.mat
<fmri_root>/sub-XXX/sub-XXX_task-gradCPT_run-NN_{parcelTS.mat, events.tsv, info.json}   preprocessed upstream
```
The head model and parcellation are downloaded by cedalion on first use.

## Software
The analysis was run with [cedalion](https://github.com/ibs-lab/cedalion) at commit
[`730c3e2`](https://github.com/ibs-lab/cedalion/commit/730c3e2478340fbf9b581e0cfcb56232f4b0143a) (dev branch, 2026-10-13;
version 26.8.0rc3.dev12). `environment.yml` installs exactly this commit, and pins the other main packages.

## Run
```bash
conda env create -f environment.yml && conda activate gradcpt
python run_all.py                 # everything on one machine
bash jobs/submit_all.sh           # or one SGE job per subject and stage (edit jobs/stage.sh for your cluster)
python run_all.py --figures       # figures only
```
Single subject: `python scripts/01_fnirs_preprocess.py --subject sub-629` (stage 2 runs once, without `--subject`). Finished outputs are skipped; outputs made with
other settings raise an error. The fMRI event GLM needs up to about 130 GB for subjects with many runs (`jobs/submit_all.sh` requests 16 cores x 8 GB).

## Stages
| script | does | module |
|---|---|---|
| `01_fnirs_preprocess` | raw intensity to optical density, two branches: `evoked` (no filter), `vtc` (TDDR, 0.01-0.5 Hz); measurement variance before the band-pass | `preprocessing.py` |
| `02_fnirs_noise_model` | group floor and alpha_meas of the measurement variance (`image_recon.noise.rule: group` only) | `noise.py` |
| `03_fnirs_image_recon` | subject coverage; HbO / HbR images, averaged per parcel | `coverage.py`, `image_recon.py`, `noise.py` |
| `04_fnirs_event_glm` | HRF per trial type, without and with the in / out of the zone split | `glm.py` |
| `05_fnirs_vtc` | Spearman correlation of each parcel with the VTC, per lag | `vtc.py` |
| `06_fmri_event_glm`, `07_fmri_vtc` | the same for fMRI | `fmri.py` |
| `08_group` | all subjects stacked; VTC group maps | `group.py` |

## Figures  (`<output_dir>/figures/compiled`)
| figure | script | settings |
|---|---|---|
| FIG1 methods, coverage | `figures/fig1.py` | `fnirs_common.yaml` |
| FIG2, FIGS_behaviour_totals | `figures/fig2.py` | `dataset.yaml` |
| FIG3 VTC | `figures/fig3.py` | `vtc.yaml` |
| FIG4, FIGS_commission_errors, FIGS_omission_errors | `figures/fig4.py` | `evoked_response.yaml` |
| FIG5a, FIG5b | `figures/fig5.py` | `evoked_response.yaml` |
| FIG7 | `figures/fig7.py` | `evoked_response.yaml` |
| FIGS_hbo_hbr | `figures/figS_hbo_hbr.py` | `evoked_response.yaml` |
| FIGS_zone_timecourses | `figures/figS_zone_timecourses.py` | `evoked_response.yaml` |

Windows, lags, permutations, seed and p-value sidedness: `config/figures.yaml`. What each panel shows, and the results
of the published run: `<output_dir>/figures/compiled/README.md`. Every figure script also prints its statistics.

## Notes on the analysis
* **VTC**, the same for fNIRS and fMRI: reaction times of trials without a press are linearly interpolated first;
  VTC = |RT - mean| / SD of that series. The events files hold this unsmoothed VTC; every analysis smooths it the same way
  (`gradcpt/behavior.py`). In / out of the zone: smoothed VTC at or below / above its run median.
* **Events files.** `trial_type` is `city` (press) or `mnt` (withhold). `response_code`: 0 correct; -1 omission error
  (city, no press); -2 commission error (mountain, press). `reaction_time` is `n/a` on trials without a press.
* **Order of runs.** Run-number order everywhere.
* **Bad channels** are too dark, saturated, or flat (near-constant optical density: saturated detectors below the
  saturation threshold, in 4 subjects). SNR and scalp coupling are not criteria (the scalp coupling index rates the flat
  channels as good); noisy channels get less weight through their measurement variance.
* **Evoked-response group maps** are DerSimonian-Laird weighted; in some parcels one subject has more than half the weight.
* **fNIRS runs** whose events file holds no trials are left out (sub-662 run-01: no behavioural data).
* **fMRI runs.** Duplicate runs in the source table and runs with a pause of 30 s or more are left out (`dataset.yaml`).
* **Permutation p-values** flip the sign of the fNIRS subjects' maps; one-sided (H1: r > 0).
