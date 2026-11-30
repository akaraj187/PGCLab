# Mixed Precision Model Training & Batch Size Tuning

A PyTorch benchmarking experiment comparing standard **FP32** training against **Automatic Mixed Precision (AMP)** across varying batch sizes on an **NVIDIA RTX 4500 Ada Generation** GPU.

Implemented as part of the Deep Learning Lab coursework at **KLE Technological University**.

---

## 📋 Overview

This project evaluates how mixed-precision training (`torch.autocast` + `torch.amp.GradScaler`) and batch size scaling impact training speed, peak GPU memory consumption, and test accuracy on a custom 4-layer Convolutional Neural Network.

### Key Objectives
* Establish baseline epoch time, peak memory usage, and test accuracy using standard **FP32** precision.
* Enable **AMP (FP16/FP32)** and verify tensor precision behavior across model parameters (`torch.float32`) and forward activations (`torch.float16`).
* Sweep batch sizes (`32`, `64`, `128`, `256`) to analyze GPU utilization, speedup ratios, and memory savings per precision mode.
* Generate comparative metrics and visualizations (`results.csv` and `comparison.png`).

---

## 🛠️ Tech Stack & Prerequisites

* **Language:** Python 3.9+
* **Deep Learning Framework:** PyTorch `2.15.0+cu132` & `torchvision`
* **Visualization:** `matplotlib`
* **Hardware:** NVIDIA RTX 4500 Ada Generation (24.0 GB VRAM, Compute Capability `8.9`, Tensor Cores Enabled)

### Installation
```bash
pip install torch torchvision matplotlib
```

---

## 📂 Repository Structure

```text
├── step0_check.py          # Verifies CUDA availability, GPU specs, and Tensor Core support
├── lab_common.py           # Shared dataset loader (GPU-resident), CNN model, and training loop
├── step2_fp32.py           # Baseline training run in standard FP32 (batch size 128)
├── step3_see_autocast.py   # Demonstrates FP32 weight storage vs. FP16 autocast forward pass
├── step3_amp.py            # Training run with Automatic Mixed Precision (batch size 128)
├── step4_batch_sweep.py    # Automated sweep across batch sizes (32, 64, 128, 256)
├── step5_compare.py        # Aggregates results.csv, computes speedups, and plots comparison.png
├── results.csv             # Logged metrics across all completed runs
├── comparison.png          # Side-by-side bar chart of Epoch Time and Peak GPU Memory
└── screenshots/            # Terminal execution outputs and live monitoring captures
```

---

## 🚀 How to Run

Run all scripts sequentially from the root directory of the repository:

1. **Verify GPU & CUDA Environment**
   ```bash
   python3 step0_check.py
   ```

2. **Initialize Dataset & Verify Shared Module**
   ```bash
   python3 lab_common.py
   ```

3. **Run FP32 Baseline (Batch Size = 128)**
   ```bash
   python3 step2_fp32.py
   ```

4. **Verify Autocast Precision & Run AMP Training (Batch Size = 128)**
   ```bash
   python3 step3_see_autocast.py
   python3 step3_amp.py
   ```

5. **Execute Batch Size Sweep**
   ```bash
   python3 step4_batch_sweep.py
   ```

6. **Generate Comparison Table & Chart**
   ```bash
   python3 step5_compare.py
   ```

---

## 📊 Experimental Results

### 1. Hardware & Environment Specifications
| Parameter | Specification |
| :--- | :--- |
| **GPU Name** | NVIDIA RTX 4500 Ada Generation |
| **GPU Memory (GB)** | 24.0 GB |
| **Compute Capability** | 8.9 |
| **Tensor Cores Available** | Yes |
| **PyTorch Version** | `2.15.0+cu132` |
| **Epochs per Run** | 5 |

---

### 2. Standalone FP32 vs. AMP Run (Batch Size = 128)
*Results captured from individual execution of `step2_fp32.py` and `step3_amp.py`:*

| Metric | FP32 (Baseline) | AMP (Mixed Precision) | Improvement / Change |
| :--- | :---: | :---: | :---: |
| **Avg. Time per Epoch (s)** | 3.51 s | 1.66 s | **-1.85 s (2.11x faster)** |
| **Total Training Time (s)** | 18.27 s | 9.10 s | **-9.17 s (-50.2%)** |
| **Final Test Accuracy (%)** | 96.41% | 98.20% | **+1.79 points** |
| **Peak GPU Memory (MB)** | 2609 MB | 879 MB | **-1730 MB (-66.3%)** |

---

### 3. Batch Size Sweep Summary (`step4_batch_sweep.py` & `step5_compare.py`)
| Batch Size | FP32 Time (s) | FP32 Memory (MB) | FP32 Acc (%) | AMP Time (s) | AMP Memory (MB) | AMP Acc (%) | Speedup | Memory Saved | Acc Diff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **32** | 3.40 s | 2609 MB | 98.28% | 4.21 s | 880 MB | 98.48% | 0.81x | 66% | +0.20 pts |
| **64** | 3.03 s | 784 MB | 95.84% | 2.31 s | 449 MB | 97.70% | 1.31x | 43% | +1.86 pts |
| **128** | 3.50 s | 832 MB | 98.11% | 1.73 s | 490 MB | 98.40% | **2.02x** | 41% | +0.29 pts |
| **256** | 4.00 s | 1381 MB | 97.56% | 1.72 s | 1142 MB | 98.60% | **2.33x** | 17% | +1.04 pts |

---

### 4. Maximum Tested Batch Size Capacity
*All tested batch sizes up to `256` fit comfortably within the 24.0 GB VRAM ceiling without Out-Of-Memory (OOM) errors:*

| Precision Mode | Max Tested Batch Size | Peak Allocated Memory at Size 256 (MB) |
| :--- | :---: | :---: |
| **FP32** | 256 | 1381 MB |
| **AMP** | 256 | 1142 MB |

---

## 📈 Performance Comparison & Screenshots

### Execution Comparison Chart
![FP32 vs AMP Comparison](comparison.png)

### Execution Screenshots
> *Place your captured screenshots inside the `screenshots/` directory:*

* **GPU Check, Autocast Verification & Standalone Runs (`step0` – `step3`)**
  <img width="1920" height="1080" alt="Screenshot (3)" src="https://github.com/user-attachments/assets/15966913-85a5-4184-beef-bb0177f4ae35" />


* **Batch Size Sweep Execution (`step4_batch_sweep.py`)**
 <img width="1920" height="1080" alt="Screenshot (4)" src="https://github.com/user-attachments/assets/9d982e75-aa5a-4286-b3f6-0920e0a77c6f" />


* **Final Summary & Comparison Output (`step5_compare.py`)**
 <img width="1920" height="1080" alt="Screenshot (5)" src="https://github.com/user-attachments/assets/3c4e873b-fde9-4860-8c48-65f70fb67400" />


---

## 🧠 Key Observations & Takeaways

* **Tensor Core Speedup at Scale:** On the NVIDIA RTX 4500 Ada Generation GPU (Compute Capability `8.9`), AMP delivers a **2.02x speedup** at batch size `128` (`1.73s` vs `3.50s`) and a **2.33x speedup** at batch size `256` (`1.72s` vs `4.00s`).
* **Small Batch Overhead (`batch_size=32`):** At batch size `32`, AMP is slightly slower (`0.81x`, `4.21s` vs `3.40s`) because the kernel launch and precision-casting overhead outweighs Tensor Core matrix multiplication gains when the GPU compute units are underutilized.
* **Memory Efficiency:** AMP cuts peak GPU memory usage by **41% to 66%** across batch sizes `32–128`, storing master weights in `torch.float32` while executing forward activations in `torch.float16`.
* **Preserved Model Accuracy:** Across every batch size tested, AMP achieved equal or slightly higher test accuracy (`97.70% – 98.60%`) compared to FP32 (`95.84% – 98.28%`), demonstrating effective gradient scaling via `GradScaler`.
