# Mixed Precision Model Training & Batch Size Tuning

A PyTorch benchmarking experiment comparing standard **FP32** training against **Automatic Mixed Precision (AMP)** across varying batch sizes on a single NVIDIA CUDA GPU. 

Implemented as part of the Deep Learning Lab coursework at **KLE Technological University**.

---

## 📋 Overview

This project evaluates how mixed-precision training (`torch.autocast` + `torch.amp.GradScaler`) and batch size scaling impact training speed, peak GPU memory consumption, and test accuracy on a custom 4-layer Convolutional Neural Network trained on **CIFAR-10**.

### Key Objectives
* Establish baseline epoch time, peak memory usage, and test accuracy using standard **FP32** precision.
* Enable **AMP (FP16/FP32)** and inspect tensor precision behavior across model parameters and forward activations.
* Sweep batch sizes (`32`, `64`, `128`, `256`, and higher until OOM) to analyze GPU utilization and determine maximum memory capacity per precision mode.
* Generate comparative metrics and visualizations (`results.csv` and `comparison.png`).

---

## 🛠️ Tech Stack & Prerequisites

* **Language:** Python 3.9+
* **Deep Learning Framework:** PyTorch (CUDA-enabled build) & `torchvision`
* **Visualization:** `matplotlib`
* **Hardware:** NVIDIA GPU with CUDA support (Tensor Cores recommended, Compute Capability $\ge 7.0$)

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
├── step4_batch_sweep.py    # Automated sweep across batch sizes (32 to 256+) with OOM handling
├── step5_compare.py        # Aggregates results.csv, computes speedups, and plots comparison.png
├── results.csv             # Logged metrics across all completed runs
├── comparison.png          # Side-by-side bar chart of Epoch Time and Peak GPU Memory
└── screenshots/            # Execution logs and live nvidia-smi monitoring captures
```

---

## 🚀 How to Run

Run all scripts sequentially from the root directory of the repository:

1. **Verify GPU & CUDA Environment**
   ```bash
   nvidia-smi
   python step0_check.py
   ```

2. **Initialize Dataset & Verify Shared Module**
   ```bash
   python lab_common.py
   ```
   *(Downloads CIFAR-10 and loads tensors directly into GPU VRAM to eliminate CPU data-loading bottlenecks.)*

3. **Run FP32 Baseline (Batch Size = 128)**
   ```bash
   python step2_fp32.py
   ```

4. **Verify Autocast Precision & Run AMP Training (Batch Size = 128)**
   ```bash
   python step3_see_autocast.py
   python step3_amp.py
   ```

5. **Execute Batch Size Sweep**
   ```bash
   python step4_batch_sweep.py
   ```

6. **Generate Comparison Table & Chart**
   ```bash
   python step5_compare.py
   ```

---

## 📊 Experimental Results

### 1. Hardware & Environment Specifications
| Parameter | Specification |
| :--- | :--- |
| **GPU Name** | <!-- e.g., NVIDIA GeForce RTX 4050 --> |
| **GPU Memory (GB)** | <!-- e.g., 6.0 GB --> |
| **Compute Capability** | <!-- e.g., 8.9 --> |
| **Tensor Cores Available** | <!-- Yes / No --> |
| **PyTorch Version** | <!-- e.g., 2.x.x+cu121 --> |
| **Dataset** | CIFAR-10 (5 Epochs) |

---

### 2. FP32 vs. AMP Comparison (Batch Size = 128)
| Metric | FP32 (Baseline) | AMP (Mixed Precision) | Improvement / Change |
| :--- | :---: | :---: | :---: |
| **Avg. Time per Epoch (s)** | | | |
| **Total Training Time (s)** | | | |
| **Final Test Accuracy (%)** | | | |
| **Peak GPU Memory (MB)** | | | |
| **Speedup ($T_{\text{FP32}} / T_{\text{AMP}}$)** | 1.00x | | |

---

### 3. Batch Size Sweep Summary
| Batch Size | FP32 Time (s) | FP32 Memory (MB) | FP32 Acc (%) | AMP Time (s) | AMP Memory (MB) | AMP Acc (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **32** | | | | | | |
| **64** | | | | | | |
| **128** | | | | | | |
| **256** | | | | | | |
| **512** *(optional)* | | | | | | |

---

### 4. Maximum Batch Size Capacity
| Precision Mode | Max Batch Size Before OOM | Peak Allocated Memory (MB) |
| :--- | :---: | :---: |
| **FP32** | | |
| **AMP** | | |

---

## 📈 Performance Comparison & Screenshots

### Execution Comparison Chart
![FP32 vs AMP Comparison](comparison.png)

### Execution & `nvidia-smi` Monitoring Screenshots
> *Add your terminal execution outputs and `nvidia-smi -l 1` screenshots into a `screenshots/` folder and update the filenames below:*

* **GPU Check & Autocast Verification (`step0_check.py` & `step3_see_autocast.py`)**
  ![GPU Check](screenshots/step0_autocast.png)

* **FP32 Baseline Training & GPU Utilization**
  ![FP32 Execution](screenshots/fp32_run.png)

* **AMP Training & GPU Utilization**
  ![AMP Execution](screenshots/amp_run.png)

* **Batch Sweep & Final Summary Output (`step5_compare.py`)**
  ![Batch Sweep Summary](screenshots/step5_summary.png)

---

## 🧠 Key Takeaways

* **Mixed Precision Mechanics:** `torch.autocast` executes compute-heavy operations (`Conv2d`, `Linear`) in `float16` to leverage Tensor Cores and halve activation memory, while retaining master weights and numerically sensitive operations (loss calculation, batch norm) in `float32`.
* **Gradient Underflow Prevention:** `GradScaler` dynamically scales up the loss prior to backpropagation so small gradients do not underflow to zero in `float16`, then unscales gradients before the optimizer step.
* **Batch Size & Throughput:** Small batch sizes (`32`) underutilize GPU parallel compute units despite low memory usage. Increasing batch size improves throughput up to the hardware's compute/memory saturation limit, and AMP enables larger maximum batch sizes within the same VRAM ceiling.
