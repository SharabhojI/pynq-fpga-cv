"""
export_conv1.py

Exports:
- input.txt        (1 x 28 x 28)
- weight.txt       (8 x 1 x 3 x 3)
- bias.txt         (8)
- output_ref.txt   (8 x 26 x 26)

All files are written in plain text, one float per line,
in a deterministic order suitable for C++ HLS testbenches.
"""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

WEIGHTS_PATH = ROOT / "models" / "tinycnn_weights.npz"
EXPORT_DIR   = ROOT / "hls" / "data"

EXPORT_DIR.mkdir(parents=True, exist_ok=True)

weights = np.load(WEIGHTS_PATH)
conv1_w = weights["conv1_w"]   # (8, 1, 3, 3)
conv1_b = weights["conv1_b"]   # (8,)

# Synthetic test image: black image with a "3"
import cv2

img = np.zeros((240, 320), dtype=np.uint8)
cv2.putText(img, "3", (80, 180),
            cv2.FONT_HERSHEY_SIMPLEX, 5, 255, 10)

img_resized = cv2.resize(img, (28, 28))
img_norm = img_resized.astype(np.float32) / 255.0

# Shape: (1, 28, 28)
input_tensor = img_norm[np.newaxis, :, :]

# -------------------------------------------------
# NumPy reference Conv2D (Conv1 only)
# -------------------------------------------------

def conv2d_ref(input_tensor, weight, bias):
    C_out, C_in, K, _ = weight.shape
    _, H, W = input_tensor.shape

    out_h = H - K + 1
    out_w = W - K + 1

    output = np.zeros((C_out, out_h, out_w), dtype=np.float32)

    for oc in range(C_out):
        for ic in range(C_in):
            for i in range(out_h):
                for j in range(out_w):
                    region = input_tensor[ic, i:i+K, j:j+K]
                    output[oc, i, j] += np.sum(region * weight[oc, ic])
        output[oc] += bias[oc]

    return output

conv1_out = conv2d_ref(input_tensor, conv1_w, conv1_b)

# -------------------------------------------------
# Export input.txt
# Order: c → h → w
# -------------------------------------------------

with open(EXPORT_DIR / "input.txt", "w") as f:
    for c in range(input_tensor.shape[0]):
        for h in range(input_tensor.shape[1]):
            for w in range(input_tensor.shape[2]):
                f.write(f"{input_tensor[c, h, w]}\n")

# -------------------------------------------------
# Export weight.txt
# Order: oc → ic → kh → kw
# -------------------------------------------------

with open(EXPORT_DIR / "weight.txt", "w") as f:
    for oc in range(conv1_w.shape[0]):
        for ic in range(conv1_w.shape[1]):
            for kh in range(conv1_w.shape[2]):
                for kw in range(conv1_w.shape[3]):
                    f.write(f"{conv1_w[oc, ic, kh, kw]}\n")

# -------------------------------------------------
# Export bias.txt
# Order: oc
# -------------------------------------------------

with open(EXPORT_DIR / "bias.txt", "w") as f:
    for oc in range(conv1_b.shape[0]):
        f.write(f"{conv1_b[oc]}\n")

# -------------------------------------------------
# Export output_ref.txt
# Order: oc → h → w
# -------------------------------------------------

with open(EXPORT_DIR / "output_ref.txt", "w") as f:
    for oc in range(conv1_out.shape[0]):
        for h in range(conv1_out.shape[1]):
            for w in range(conv1_out.shape[2]):
                f.write(f"{conv1_out[oc, h, w]}\n")
