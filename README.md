# FPGA-Accelerated Computer Vision Pipeline on PYNQ-Z2

This project explores embedded computer vision and machine learning inference
on the PYNQ-Z2 FPGA SoC platform, with a focus on hardware/software co-design
and performance evaluation.

The goal is to develop an end-to-end pipeline that combines Python-based
software execution on the ARM processing system with FPGA-accelerated
compute kernels implemented in programmable logic.

## Current Status

- CPU-based image preprocessing pipeline implemented and benchmarked on PYNQ-Z2
  - Resize to 28×28
  - Normalization
  - Sobel edge detection
- Static image input (no camera dependency) for reproducibility
- Compact convolutional neural network (CNN) trained on MNIST
- Trained CNN exported to ONNX format for embedded inference deployment

## Planned Work

- Deploy ONNX-based CNN inference on the PYNQ-Z2 ARM processor
- Quantize and optimize the CNN for embedded inference
- Accelerate preprocessing and/or convolution kernels using FPGA overlays
- Compare CPU-only vs FPGA-accelerated latency and correctness
- Document design tradeoffs and verification methodology

## Project Structure
pynq-fpga-cv/ <br>
├── notebooks/ - Jupyter notebooks for on-board experiments <br>
├── training/ - Model training and export scripts <br>
├── models/ - Trained models (ONNX) <br>
├── requirements.txt - Python training environment dependencies <br>
└── README.md

## Tools & Technologies

- PYNQ-Z2 (Zynq-7000 SoC)
- Python, NumPy, OpenCV, Jupyter
- PyTorch (model training)
- ONNX / ONNX Runtime (model deployment)
- Vivado (FPGA design and integration)

## References

- Xilinx PYNQ Documentation: https://pynq.readthedocs.io
- PyTorch Documentation: https://docs.pytorch.org/docs/stable/index.html
