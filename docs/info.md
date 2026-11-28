## How it works

TinyTPU is a 2x2 output-stationary systolic array that multiplies two 2x2 matrices of signed 4-bit integers.
A values flow right and B values flow down through four multiply-accumulate processing elements (PEs);
each PE keeps its own result C[i][j]. After the multiply, an optional ReLU, an arithmetic right shift and
saturation turn each result into one byte, so one run computes one small neural-network layer.

Commands use `uio[0]` (valid) and `uio[2:1]` (cmd): 0 = LOAD_A, 1 = LOAD_B, 2 = START, 3 = READ.
A command runs on every rising clock edge where valid = 1.

1. LOAD_A twice: each byte on `ui_in` holds two values, first value in the low nibble (row-major order).
2. LOAD_B twice, the same way.
3. START once, with `uio[3]` = ReLU enable and `uio[6:4]` = right shift (0-7).
4. Wait until `uio[7]` (done) is 1 (about 5 clock cycles).
5. READ four times; after each READ, `uo_out` shows the next result C00, C01, C10, C11.
   With ReLU off a result is signed (-128..127); with ReLU on it is unsigned (0..255).

Loading B does not change A, so a weight matrix can stay on chip across runs.

## How to test

Drive the pins from the RP2040 (or the commander app) following the sequence above. Example:
A = identity, B = [[1, 2], [3, -4]]: LOAD_A bytes 0x01, 0x10; LOAD_B bytes 0x21, 0xC3;
START with ReLU off and shift 0; four READs return 1, 2, 3, 0xFC (-4).

## External hardware

None.
