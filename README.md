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
- **2D convolution kernel implemented in Vitis HLS**
  - Streaming line-buffer + sliding-window architecture
  - Verified with C-simulation against NumPy reference
  - Synthesized for Zynq-7020 (PYNQ-Z2 target)
- **FPGA hardware integration completed**
  - HLS conv2d packaged as Vivado IP
  - Integrated into Zynq PS via AXI (HP0)
  - Bitstream (`.bit`), hardware handoff (`.hwh`), and XSA generated

## Planned Work

- Integrate HLS convolution accelerator into full CNN inference flow
- Quantize and optimize the CNN for embedded inference
- Integrate FPGA accelerator into Python runtime via PYNQ overlay
- Compare CPU-only vs FPGA-accelerated latency and correctness
- Document design tradeoffs and verification methodology

## Project Structure

pynq-fpga-cv/ <br>
├── notebooks/        - Jupyter notebooks for on-board experiments <br>
├── tools/            - Model export and utility scripts <br>
├── kernels/          - CPU reference kernels (NumPy) <br>
├── models/           - ONNX and NumPy exports <br> 
├── hls/              - Vitis HLS components and testbenches <br> 
├── training/         - Script used to train the CNN <br> 
├── bitstreams/       - Bitstream and hardware artifacts <br>
├── requirements.txt  - Python training environment dependencies  
└── README.md  

## Tools & Technologies

- PYNQ-Z2 (Zynq-7000 SoC)
- Python, NumPy, OpenCV, Jupyter
- PyTorch (model training)
- ONNX / ONNX Runtime (model deployment)
- Vitis HLS / Vivado (FPGA design and synthesis)

## References

- Xilinx PYNQ Documentation: https://pynq.readthedocs.io
- PyTorch Documentation: https://docs.pytorch.org/docs/stable/index.html
- AMD Vitis HLS User Guide: https://docs.amd.com/r/en-US/ug1399-vitis-hls