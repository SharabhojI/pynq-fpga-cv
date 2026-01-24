#include <iostream>
#include <fstream>
#include <cmath>

using namespace std;

// Input feature map dimensions
#define IN_C   1      // Number of input channels
#define IN_H   28     // Input height
#define IN_W   28     // Input width

// Convolution parameters
#define OUT_C  8      // Number of output channels (filters)
#define K      3      // Kernel size (3x3)

// Output feature map dimensions
#define OUT_H  (IN_H - K + 1)
#define OUT_W  (IN_W - K + 1)

// Location of data directory relative to Vitis build directory
#define DATA_DIR "../../../../../data/"

// function prototype for the HLS convolution function
extern "C" {
void conv2d_hls(
    float input[IN_C][IN_H][IN_W],
    float weight[OUT_C][IN_C][K][K],
    float bias[OUT_C],
    float output[OUT_C][OUT_H][OUT_W]
);
}

/*
 * Utility function to load input tensor from a file and save 
 * it to the input array.
 */
void load_input(const char* filename, float input[IN_C][IN_H][IN_W]) {
    ifstream file(filename);
    if (!file.is_open()) {
        cout << "ERROR: Could not open " << filename << endl;
        exit(1);
    }

    for (int c = 0; c < IN_C; c++) {
        for (int h = 0; h < IN_H; h++) {
            for (int w = 0; w < IN_W; w++) {
                file >> input[c][h][w];
            }
        }
    }
    file.close();
}

/*
 * Utility function to load weight tensor from a file and save 
 * it to the weight array.
 */
void load_weight(const char* filename, float weight[OUT_C][IN_C][K][K]) {
    ifstream file(filename);
    if (!file.is_open()) {
        cout << "ERROR: Could not open " << filename << endl;
        exit(1);
    }

    for (int oc = 0; oc < OUT_C; oc++) {
        for (int ic = 0; ic < IN_C; ic++) {
            for (int kh = 0; kh < K; kh++) {
                for (int kw = 0; kw < K; kw++) {
                    file >> weight[oc][ic][kh][kw];
                }
            }
        }
    }
    file.close();
}

/*
 * Utility function to load bias tensor from a file and save 
 * it to the bias array.
 */
void load_bias(const char* filename, float bias[OUT_C]) {
    ifstream file(filename);
    if (!file.is_open()) {
        cout << "ERROR: Could not open " << filename << endl;
        exit(1);
    }

    for (int oc = 0; oc < OUT_C; oc++) {
        file >> bias[oc];
    }
    file.close();
}

/*
 * Utility function to load output tensor from a file and save 
 * it to the output array.
 */
void load_output(const char* filename, float output[OUT_C][OUT_H][OUT_W]) {
    ifstream file(filename);
    if (!file.is_open()) {
        cout << "ERROR: Could not open " << filename << endl;
        exit(1);
    }

    for (int oc = 0; oc < OUT_C; oc++) {
        for (int oh = 0; oh < OUT_H; oh++) {
            for (int ow = 0; ow < OUT_W; ow++) {
                file >> output[oc][oh][ow];
            }
        }
    }
    file.close();
}

int main() {
    // Reference data
    float input[IN_C][IN_H][IN_W];
    float weight[OUT_C][IN_C][K][K];
    float bias[OUT_C];
    float output_ref[OUT_C][OUT_H][OUT_W];

    // DUT output
    float output[OUT_C][OUT_H][OUT_W];

    // Load reference data (TODO: Fix absolute paths)
    load_input(DATA_DIR "input.txt", input);
    load_weight(DATA_DIR "weight.txt", weight);
    load_bias(DATA_DIR "bias.txt", bias);
    load_output(DATA_DIR "output_ref.txt", output_ref);

    // Run HLS kernel
    conv2d_hls(input, weight, bias, output);

    // Compare results
    const float EPS = 1e-3;
    for (int oc = 0; oc < OUT_C; oc++) {
        for (int h = 0; h < OUT_H; h++) {
            for (int w = 0; w < OUT_W; w++) {
                float diff = fabs(output[oc][h][w] - output_ref[oc][h][w]);
                if (diff > EPS) {
                    cout << "FAIL @ ["
                         << oc << "][" << h << "][" << w << "]  "
                         << "Expected: " << output_ref[oc][h][w]
                         << "  Got: " << output[oc][h][w]
                         << "  Diff: " << diff << endl;
                    return 1;
                }
            }
        }
    }

    cout << "C SIMULATION PASSED" << endl;
    return 0;
}