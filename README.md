# AMC Research Framework

## Overview

This repository contains a complete Automatic Modulation Classification (AMC) research pipeline developed for robust RF signal recognition using deep learning.

The framework generates synthetic IQ datasets, applies realistic wireless channel impairments, trains progressively more capable neural network architectures, evaluates performance under increasingly difficult conditions, and finally adds Open-Set Recognition (OSR) capability to detect unknown signals.

The project is designed as a staged research roadmap suitable for:

* Spectrum sensing
* Cognitive radio
* Electronic Support Measures (ESM)
* Signal intelligence (SIGINT)
* RF situational awareness
* AMC research validation

---

## Supported Modulations

### Digital Modulations

* BPSK
* QPSK
* 8PSK
* 16QAM
* 64QAM
* GFSK
* CPFSK
* OFDM

### Analog Modulations

* DSB-AM
* SSB-AM
* FM

Total Classes: **11**

---

## Dataset Configuration

Default configuration:

| Parameter                 | Value                 |
| ------------------------- | --------------------- |
| Frame Length              | 1024 IQ samples       |
| Sample Rate               | Normalized (fs = 1.0) |
| SNR Range                 | -20 dB to +30 dB      |
| SNR Step                  | 2 dB                  |
| Samples per Class per SNR | 500                   |
| Train Split               | 70%                   |
| Validation Split          | 15%                   |
| Test Split                | 15%                   |

---

# Project Structure

```text
drdo_amc/

├── config.m
│
├── signal_generation/
│   ├── gen_linear_mod.m
│   ├── gen_fsk.m
│   ├── gen_analog.m
│   ├── gen_ofdm.m
│   └── make_rrc_filter.m
│
├── impairments/
│   ├── add_awgn.m
│   ├── apply_cfo_phase.m
│   ├── apply_rayleigh.m
│   ├── apply_multipath.m
│   ├── apply_hardware_impairments.m
│   └── apply_impairments.m
│
├── data/
│   ├── generate_dataset_exp1.m
│   ├── generate_dataset_exp2.m
│   ├── generate_dataset_exp3.m
│   ├── generate_dataset_exp4.m
│   ├── generate_dataset_exp5.m
│   ├── generate_dataset_exp6.m
│   ├── gen_overlap_pair.m
│   └── insert_burst.m
│
├── model/
│   ├── build_model.m
│   ├── train_multilabel.m
│   ├── run_training_phase.m
│   └── get_train_opts.m
│
├── evaluation/
│   ├── run_exp9.m
│   └── run_exp10.m
│
├── ood/
│   ├── fit_mahalanobis.m
│   ├── calibrate_threshold.m
│   ├── extract_features.m
│   ├── predict_with_ood.m
│   └── run_exp8.m
│
├── sanity_checks/
└── checkpoints/
```

---

# Neural Network Architecture

The final model is built progressively across multiple phases.

## Phase 1 — Residual CNN

Purpose:

* Learn modulation-specific local patterns
* Capture symbol transitions
* Learn amplitude and phase structures

Architecture:

```text
Input IQ
   ↓
Residual Block 1
   ↓
Residual Block 2
   ↓
Residual Block 3
   ↓
Global Average Pooling
   ↓
Fully Connected
   ↓
Softmax
```

---

## Phase 2 — Residual CNN + BiLSTM

Adds temporal sequence modeling.

```text
Residual CNN
     ↓
BiLSTM
     ↓
Global Average Pooling
     ↓
Classifier
```

Benefits:

* Temporal dependency learning
* Improved robustness to channel effects
* Better discrimination between similar modulations

---

## Phase 3/4 — Residual CNN + BiLSTM + Attention

Attention layer focuses on informative portions of the signal.

Benefits:

* Burst signal handling
* Variable frame length support
* Better feature selection

---

## Phase 5/6 — Multi-Label AMC

Designed for overlapping transmissions.

Output:

```text
[BPSK, QPSK, FM, OFDM, ...]
```

Instead of:

```text
Single Class Only
```

Uses:

* Binary Cross Entropy (BCE)
* Sigmoid outputs
* Multi-label classification

---

# Impairment Modeling

The framework gradually increases realism.

## Stage 1

AWGN only.

---

## Stage 2a

Carrier Frequency Offset (CFO)

Random phase offset

```text
CFO Range:
[-0.05, 0.05]
```

---

## Stage 2b

Rayleigh fading channel.

Features:

* Multi-path fading
* Time varying channel effects

---

## Stage 2c

Multipath + Doppler.

Includes:

* Random delays
* Doppler shifts
* Frequency dispersion

---

## Stage 2d

Hardware impairments.

Includes:

* IQ imbalance
* DC offset
* Phase noise
* Sampling clock mismatch

This stage approximates real SDR hardware behavior.

---

# Experimental Roadmap

## Experiment 1

### Clean AWGN Baseline

Goal:

Determine best-case classifier performance.

Dataset:

```text
Synthetic Signals
+
AWGN
```

Output:

```text
exp1_awgn_only.mat
```

---

## Experiment 2

### Channel & Hardware Robustness

Progressive impairment study.

Stages:

```text
2a → CFO + Phase
2b → Rayleigh
2c → Multipath + Doppler
2d → Hardware Impairments
```

Purpose:

Measure robustness degradation and recovery.

Output:

```text
exp2_stage_*.mat
```

---

## Experiment 3

### Variable Frame Length AMC

Frame sizes:

```text
256
512
1024
2048
```

Purpose:

Test classifier scalability across observation lengths.

Output:

```text
exp3_variable_framelen.mat
```

---

## Experiment 4

### Burst Signal Occupancy

Signals appear only during part of the observation window.

Purpose:

Simulate realistic spectrum monitoring scenarios.

Output:

```text
exp4_burst.mat
```

---

## Experiment 5

### Overlapping Signal Classification

Mixed signal environment.

Example:

```text
BPSK + FM
QPSK + OFDM
GFSK + SSB-AM
```

Purpose:

Multi-label AMC.

Output:

```text
exp5_overlap_30pct.mat
```

---

## Experiment 6

### Unified Mega Dataset

Combines:

* Impairments
* Variable lengths
* Bursts
* Overlapping signals

Purpose:

Train final deployment-grade model.

Output:

```text
exp6_full_dataset.mat
```

---

## Experiment 8

### Open-Set Recognition (OOD Detection)

Purpose:

Detect signals that were never seen during training.

Method:

Mahalanobis distance in learned feature space.

Pipeline:

```text
Feature Extraction
       ↓
Class Means
       ↓
Covariance Estimation
       ↓
Mahalanobis Distance
       ↓
Thresholding
       ↓
Known / Unknown
```

Outputs:

```text
Known Class
or
UNKNOWN
```

---

## Experiment 9

### Per-SNR Evaluation

Measures classification accuracy versus SNR.

Useful for:

* Receiver sensitivity analysis
* Deployment planning
* Robustness validation

---

## Experiment 10

### Final Evaluation

Comprehensive benchmark of the final model.

Includes:

* Overall accuracy
* Class confusion analysis
* Robustness metrics
* Multi-label performance

---

# Open-Set Recognition

The repository implements feature-space anomaly detection.

Training:

```text
Known Signals
     ↓
Feature Extraction
     ↓
Class Statistics
```

Inference:

```text
Incoming Signal
      ↓
Feature Vector
      ↓
Mahalanobis Distance
      ↓
Threshold Test
```

If distance exceeds threshold:

```text
UNKNOWN
```

This capability is important for real-world RF environments where emitters may not belong to any trained class.

---

# Typical Workflow

## 1. Configure Dataset

```matlab
cfg = config();
```

## 2. Generate Datasets

```matlab
generate_dataset_exp1(cfg);
generate_dataset_exp2(cfg,'2d');
generate_dataset_exp3(cfg);
generate_dataset_exp4(cfg);
generate_dataset_exp5(cfg,0.30);
generate_dataset_exp6(cfg);
```

## 3. Train Progressive Phases

```matlab
net = run_training_phase(cfg,1);
net = run_training_phase(cfg,2);
net = run_training_phase(cfg,3);
net = run_training_phase(cfg,4);
net = run_training_phase(cfg,5);
net = run_training_phase(cfg,6);
```

## 4. Fit OOD Detector

```matlab
maha = fit_mahalanobis(...);
threshold = calibrate_threshold(...);
```

## 5. Evaluate

```matlab
run_exp8
run_exp9
run_exp10
```

---

# Applications

Potential applications include:

* Spectrum monitoring
* RF situational awareness
* Cognitive radio
* Electronic warfare support systems
* Drone-based RF sensing
* Signal intelligence systems
* Emitter identification pipelines
* Automated spectrum survey tools

---

# Future Work

Potential extensions:

* Real SDR training data (PlutoSDR, USRP, BladeRF)
* Transformer-based AMC
* Self-supervised RF pretraining
* Few-shot modulation learning
* Unknown modulation clustering
* Geolocation and emitter tracking
* Real-time SDR deployment
* FPGA acceleration

---

# License

Research and educational use.

Suitable as a baseline AMC framework for SDR-based experimentation and future DRDO-oriented RF intelligence research.
