# SPDX-License-Identifier: Apache-2.0
import os
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ClockCycles
from ref_model import tinytpu_ref

N, DW = 2, 4                                   # must match project.v
LO, HI = -(1 << (DW - 1)), (1 << (DW - 1)) - 1 # INT4: -8..7
CMD = {"LOAD_A": 0, "LOAD_B": 1, "START": 2, "READ": 3}
N_RANDOM = int(os.environ.get("N_RANDOM", "1000"))


async def reset(dut):
    try:
        clock = Clock(dut.clk, 20, unit="ns")    # 50 MHz, cocotb 2.x
    except TypeError:
        clock = Clock(dut.clk, 20, units="ns")   # cocotb 1.x
    cocotb.start_soon(clock.start())
    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)


async def send(dut, cmd, value=0, relu=0, shift=0):
    """Drive one command for one clock. Drive/sample on falling edges: no races."""
    await FallingEdge(dut.clk)
    dut.ui_in.value = value & 0xFF
    dut.uio_in.value = 1 | (CMD[cmd] << 1) | (relu << 3) | (shift << 4)
    await FallingEdge(dut.clk)                 # sampled on the rising edge in between
    dut.uio_in.value = 0


def pack(M):
    """Row-major values -> bytes. INT4: two values per byte, first value in the low nibble."""
    v = [int(x) & ((1 << DW) - 1) for x in np.asarray(M).flatten()]
    if DW == 8:
        return v
    return [v[i] | (v[i + 1] << 4) for i in range(0, len(v), 2)]


async def load(dut, cmd, M):
    for byte in pack(M):
        await send(dut, cmd, byte)


async def wait_done(dut, timeout=50):
    for _ in range(timeout):
        await FallingEdge(dut.clk)
        if (int(dut.uio_out.value) >> 7) & 1:
            return
    assert False, "done never went high"


async def read_results(dut, signed):
    out = []
    for _ in range(N * N):
        await send(dut, "READ")
        v = int(dut.uo_out.value)
        out.append(v - 256 if signed and v > 127 else v)
    return np.array(out).reshape(N, N)


async def run(dut, A, B, relu=0, shift=0, load_a=True):
    if load_a:
        await load(dut, "LOAD_A", A)
    await load(dut, "LOAD_B", B)
    await send(dut, "START", relu=relu, shift=shift)
    await wait_done(dut)
    return await read_results(dut, signed=not relu)


async def check(dut, A, B, relu=0, shift=0, load_a=True, tag=""):
    got = await run(dut, A, B, relu, shift, load_a)
    exp = tinytpu_ref(np.asarray(A), np.asarray(B), relu, shift)
    assert (got == exp).all(), f"{tag}\nA={A}\nB={B}\nrelu={relu} shift={shift}\ngot={got}\nexp={exp}"


@cocotb.test()
async def test_identity(dut):
    await reset(dut)
    I = np.eye(N, dtype=int)
    B = np.array([[1, 2], [3, -4]])
    await check(dut, I, B, tag="I x B")
    await check(dut, B, I, tag="B x I")


@cocotb.test()
async def test_zeros_then_max(dut):
    await reset(dut)
    await check(dut, np.zeros((N, N), int), np.zeros((N, N), int), tag="zeros")
    await check(dut, np.full((N, N), HI), np.full((N, N), HI), tag="max")


@cocotb.test()
async def test_most_negative(dut):
    """LO x LO summed N times: the largest result. Catches a too-narrow accumulator."""
    await reset(dut)
    M = np.full((N, N), LO)
    for relu in (0, 1):
        for shift in range(8):
            await check(dut, M, M, relu, shift, tag="most negative")


@cocotb.test()
async def test_mixed_signs(dut):
    await reset(dut)
    await check(dut, np.array([[LO, HI], [HI, LO]]), np.array([[HI, HI], [LO, LO]]), tag="mixed")


@cocotb.test()
async def test_random(dut):
    await reset(dut)
    seed = int(os.environ.get("SEED", np.random.SeedSequence().entropy % 2**32))
    dut._log.info(f"seed={seed}  (re-run with SEED={seed})")
    rng = np.random.default_rng(seed)
    for i in range(N_RANDOM):
        A = rng.integers(LO, HI + 1, (N, N))
        B = rng.integers(LO, HI + 1, (N, N))
        relu, shift = int(rng.integers(0, 2)), int(rng.integers(0, 8))
        await check(dut, A, B, relu, shift, tag=f"random case {i}")


@cocotb.test()
async def test_weight_reuse(dut):
    """Load A once, run several B matrices: A must stay intact."""
    await reset(dut)
    rng = np.random.default_rng(1)
    A = rng.integers(LO, HI + 1, (N, N))
    await check(dut, A, rng.integers(LO, HI + 1, (N, N)), tag="first")
    for k in range(5):
        await check(dut, A, rng.integers(LO, HI + 1, (N, N)), load_a=False, tag=f"reuse {k}")


@cocotb.test()
async def test_reset_mid_compute(dut):
    await reset(dut)
    A = np.array([[1, 2], [3, 4]])
    await load(dut, "LOAD_A", A)
    await load(dut, "LOAD_B", A)
    await send(dut, "START")
    dut.rst_n.value = 0                        # reset while computing
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)
    await check(dut, A, A, tag="after mid-compute reset")


@cocotb.test()
async def test_xor_demo(dut):
    """Two-layer XOR network computed on TinyTPU with 2x2 tiles; host adds tiles, ReLU on host."""
    await reset(dut)

    async def matmul_tiled(A, B):
        C = np.zeros((4, 4), dtype=int)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    C[2*i:2*i+2, 2*j:2*j+2] += await run(
                        dut, A[2*i:2*i+2, 2*k:2*k+2], B[2*k:2*k+2, 2*j:2*j+2])
        return C

    X  = np.array([[0, 0, 1, 0], [0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 0]])   # x1, x2, bias, pad
    W1 = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, -1, 1, 0], [0, 0, 0, 0]])  # h1=x1+x2, h2=x1+x2-1
    W2 = np.array([[1, 0, 0, 0], [-2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])  # y = h1 - 2*h2
    H = np.maximum(await matmul_tiled(X, W1), 0)
    Y = (await matmul_tiled(H, W2))[:, 0]
    for (x1, x2), y in zip(X[:, :2], Y):
        dut._log.info(f"XOR({x1},{x2}) = {y}   <- computed on TinyTPU")
    assert list(Y) == [0, 1, 1, 0]
