# GPU-Accelerated AMC Classification (Week 1 Baseline)

This repository implements the Week 1 milestone of an Automatic Modulation Classification (AMC) project:

- dataset loading pipeline for RadioML (2016 and 2018 formats)
- signal visualization (waveform, FFT, constellation, spectrogram)
- spectrogram generation from raw IQ
- baseline CNN training in PyTorch
- validation accuracy and classification metrics export

## Project Structure

`src/amc/`
- `data.py`: dataset parsing, normalization, dataloaders
- `spectrogram.py`: STFT-based spectrogram generation
- `visualize.py`: plotting helpers
- `model.py`: baseline CNN for modulation recognition
- `train.py`: training loop + metrics export

`scripts/`
- `download_dataset.py`: helper to prepare dataset location
- `visualize_signals.py`: generate analysis plots for one sample
- `train_baseline.py`: train baseline AMC classifier

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Dataset

Use one of the standard datasets:

- RadioML 2016 (pickle dict format)
- RadioML 2018 (HDF5 format)

Place file in `data/raw/`, then run:

```bash
python scripts/download_dataset.py --dataset-format radioml2016 --target-dir data/raw
```

## 1) Visualize Signals

Generate waveform, FFT, constellation, and spectrogram:

```bash
python scripts/visualize_signals.py \
  --dataset-format radioml2016 \
  --dataset-path data/raw/RML2016.10a_dict.pkl \
  --sample-index 42 \
  --output-dir outputs/figures
```

## 2) Train Baseline CNN

```bash
python scripts/train_baseline.py \
  --dataset-format radioml2016 \
  --dataset-path data/raw/RML2016.10a_dict.pkl \
  --epochs 20 \
  --batch-size 64 \
  --model-out models/checkpoints/week1_baseline.pt \
  --metrics-out outputs/metrics/week1_metrics.json
```

## Output Artifacts

- `outputs/figures/*`: signal analysis plots
- `models/checkpoints/week1_baseline.pt`: best model checkpoint
- `outputs/metrics/week1_metrics.json`: training history + report

## Week 1 Deliverables Checklist

- [x] Dataset pipeline
- [x] Signal visualizations
- [x] Spectrogram generation
- [x] CNN training workflow
- [x] Accuracy + classification metrics
- [x] Git-ready project structure

