# TinyTPU – a systolic-array matrix multiplier on Tiny Tapeout

**Team Latch Me If You Can** – Tasnim Jalel & Issra Issaoui
PolyChips hackathon, EPFL, November 2026

- [Project documentation (docs/info.md)](docs/info.md)

## What it is

TinyTPU is a tiny version of the idea behind Google's TPU: a **2×2 systolic array**
that computes **C = A × B** on signed INT4 matrices.
Each processing element (PE) does one multiply-accumulate per clock cycle
(`acc += a × b`). A values flow left → right, B values flow top → bottom, and each
PE keeps its own result (output-stationary). A full multiply takes **3N−2 = 4 cycles**.

## Features

- Signed **INT4** inputs, packed two values per byte
- Wide accumulators (no overflow), one shared output stage
- Optional **ReLU** on the output
- v2: output **shift** (scaling) with **saturation** to 8 bits
- v2: **accumulate mode** – add onto previous results, so larger matrices
  can be computed tile by tile

## Pinout

| Pin | Direction | Function |
|---|---|---|
| `ui_in[7:0]` | in | data byte (two INT4 values, low nibble first) |
| `uo_out[7:0]` | out | result byte |
| `uio[0]` | in | valid |
| `uio[2:1]` | in | command: 0 LOAD_A, 1 LOAD_B, 2 START, 3 READ |
| `uio[3]` | in | ReLU enable |
| `uio[5:4]` | in | shift amount (v2) |
| `uio[6]` | in | accumulate (v2) |
| `uio[7]` | out | done |

## How to use

1. LOAD_A: send 2 bytes (A, row-major), LOAD_B: send 2 bytes (B).
2. START, then wait for `done` (`uio[7]` = 1).
3. READ 4 times to get C[0][0], C[0][1], C[1][0], C[1][1].

## Verification

- cocotb testbench against a NumPy reference model (`test/`):
  identity, zeros, extreme values, mixed signs, 1000 random matrices,
  weight reuse, reset mid-compute, accumulate sequences, XOR neural-network demo.
- RTL and gate-level simulation pass; LibreLane hardening and precheck green.

## Repository layout

- `src/` – Verilog (`tpu_pe.v`, `tpu_core.v`, `project.v`)
- `test/` – cocotb tests and reference model
- `docs/info.md` – datasheet text
- `info.yaml` – Tiny Tapeout project configuration

