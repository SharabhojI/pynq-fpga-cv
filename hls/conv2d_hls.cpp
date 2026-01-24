/*
 * conv2d_hls.cpp
 *
 * High-Level Synthesis (HLS) implementation of a 2D convolution kernel.
 *
 * This function is intended to be synthesized into FPGA hardware. Implements
 * the same mathematical operation as the NumPy reference model (conv2d_ref)
 * in a form suitable for hardware.
 */

#include <ap_int.h>
#include <hls_math.h>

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

/*
 * conv2d_hls - HLS implementation of 2D convolution.
 * Parameters:
 * - input:  Input feature map [IN_C][IN_H][IN_W]
 * - weight: Convolution weights [OUT_C][IN_C][K][K]
 * - bias:   Bias for each output channel [OUT_C]
 * - output: Output feature map [OUT_C][OUT_H][OUT_W]
 */
extern "C" {
void conv2d_hls(
    float input[IN_C][IN_H][IN_W],
    float weight[OUT_C][IN_C][K][K],
    float bias[OUT_C],
    float output[OUT_C][OUT_H][OUT_W]
) {
    // HLS interface pragmas
    #pragma HLS INTERFACE m_axi port=input  offset=slave bundle=gmem
    #pragma HLS INTERFACE m_axi port=weight offset=slave bundle=gmem
    #pragma HLS INTERFACE m_axi port=bias   offset=slave bundle=gmem
    #pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem
    #pragma HLS INTERFACE s_axilite port=return

    /*
     * Local buffer for input feature map.
     * Input is read from DDR once and stored on-chip.
     */
    float input_buf[IN_H][IN_W];
    #pragma HLS bind_storage variable=input_buf type=ram_2p

    // Copy input image from DDR to local buffer
    for (int r = 0; r < IN_H; r++) {
        for (int c = 0; c < IN_W; c++) {
            input_buf[r][c] = input[0][r][c];
        }
    }

    /*
     * Line buffer and sliding window.
     * These operate entirely on on-chip memory.
     */
    float linebuf[K][IN_W];
    #pragma HLS bind_storage variable=linebuf type=ram_2p
    #pragma HLS array_partition variable=linebuf dim=1 complete

    float window[K][K];
    #pragma HLS array_partition variable=window complete

    // Initialize line buffer
    for (int k = 0; k < K; k++) {
        for (int c = 0; c < IN_W; c++) {
            linebuf[k][c] = 0.0f;
        }
    }

    // Loop over output channels
    for (int oc = 0; oc < OUT_C; oc++) {

        // Buffer weights once per output channel.
        float weight_buf[K][K];
        #pragma HLS array_partition variable=weight_buf complete

        for (int kh = 0; kh < K; kh++) {
            for (int kw = 0; kw < K; kw++) {
                weight_buf[kh][kw] = weight[oc][0][kh][kw];
            }
        }

        // Scan input image
        for (int r = 0; r < IN_H; r++) {
            for (int c = 0; c < IN_W; c++) {
                #pragma HLS pipeline II=1

                // Shift line buffer up
                for (int k = 0; k < K-1; k++) {
                    linebuf[k][c] = linebuf[k+1][c];
                }

                // Read new pixel from local buffer (NOT DDR)
                linebuf[K-1][c] = input_buf[r][c];

                // Shift sliding window left
                for (int kh = 0; kh < K; kh++) {
                    for (int kw = 0; kw < K-1; kw++) {
                        window[kh][kw] = window[kh][kw+1];
                    }
                    window[kh][K-1] = linebuf[kh][c];
                }

                // Compute convolution when window is valid
                if (r >= K-1 && c >= K-1) {
                    int oh = r - (K-1);
                    int ow = c - (K-1);

                    float sum = bias[oc];

                    // MAC (Multiply-Accumulate)
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw = 0; kw < K; kw++) {
                            sum += window[kh][kw] * weight_buf[kh][kw];
                        }
                    }

                    output[oc][oh][ow] = sum;
                }
            }
        }
    }
}
}