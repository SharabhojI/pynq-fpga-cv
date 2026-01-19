# FPGA-Accelerated Computer Vision Pipeline on PYNQ-Z2

This project explores hardware-accelerated computer vision and machine learning
inference on the PYNQ-Z2 FPGA SoC platform.

## Current Status
- CPU-based image preprocessing pipeline implemented and benchmarked
- Static image input (no camera dependency)
- OpenCV-based baseline established for FPGA acceleration comparison

## Planned Work
- Deploy compact CNN inference models for embedded systems
- Accelerate preprocessing and convolution kernels using FPGA overlays
- Compare CPU vs FPGA latency and correctness

## Tools
- PYNQ-Z2 (Zynq-7000)
- Python, OpenCV, Jupyter
- Vivado (FPGA design)
- PyTorch / ONNX (ML inference)
