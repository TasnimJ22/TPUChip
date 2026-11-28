## How it works

TinyTPU is a 2x2 output-stationary systolic array that multiplies two 2x2 matrices of signed 4-bit integers.
A values flow right and B values flow down through nine multiply-accumulate processing elements (PEs);
each PE keeps its own 12-bit result C[i][j]. One shared output stage applies an optional ReLU, an arithmetic
right shift and saturation, so each result leaves the chip as one byte and one run computes one small
neural-network layer.

An accumulate mode lets several runs add into the same results, so bigger matrices can be multiplied
tile by tile with the additions and the ReLU done on chip.

Commands use `uio[0]` (valid) and `uio[2:1]` (cmd): 0 = LOAD_A, 1 = LOAD_B, 2 = START, 3 = READ.
A command runs on every rising clock edge where valid = 1.

1. LOAD_A five times: each byte on `ui_in` holds two values, first value in the low nibble, row-major order
   (A00 A01 | A02 A10 | A11 A12 | A20 A21 | A22 and an unused nibble).
2. LOAD_B five times, the same way.
3. START once, with `uio[3]` = ReLU enable, `uio[5:4]` = right shift (0-3) and `uio[6]` = accumulate
   (0 = start from zero, 1 = add to the previous results; up to 4 runs can be summed safely).
4. Wait until `uio[7]` (done) is 1 (about 8 clock cycles).
5. READ nine times; after each READ, `uo_out` shows the next result C00, C01, ... C22 (row-major).
   With ReLU off a result is signed (-128..127); with ReLU on it is unsigned (0..255).

Loading B does not change A, so a weight matrix can stay on chip across runs.

## How to test

Drive the pins from the RP2040 following the sequence above, or run `demo/tinytpu_demo.py` on the demo board
(MicroPython): it multiplies identity x B and runs a two-layer XOR neural network on the chip.
Example: A = identity, B = all zeros except B00 = 5: LOAD_A bytes 0x01, 0x00, 0x01, 0x00, 0x01;
LOAD_B bytes 0x05, 0x00, 0x00, 0x00, 0x00; START with ReLU off, shift 0, accumulate 0;
nine READs return 5, 0, 0, 0, 0, 0, 0, 0, 0.

## External hardware

None.