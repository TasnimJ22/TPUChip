# SPDX-License-Identifier: Apache-2.0
import os
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ClockCycles
from ref_model import tinytpu_ref

N, DW = 3, 4                                   # must match project.v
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


async def send(dut, cmd, value=0, relu=0, shift=0, acc=0):
    """Drive one command for one clock. Drive/sample on falling edges: no races."""
    await FallingEdge(dut.clk)
    dut.ui_in.value = value & 0xFF
    dut.uio_in.value = 1 | (CMD[cmd] << 1) | (relu << 3) | (shift << 4) | (acc << 6)
    await FallingEdge(dut.clk)                 # sampled on the rising edge in between
    dut.uio_in.value = 0


def pack(M):
    """Row-major values -> bytes. INT4: two values per byte, first value in the low nibble."""
    v = [int(x) & ((1 << DW) - 1) for x in np.asarray(M).flatten()]
    if DW == 8:
        return v
    if len(v) % 2:
        v.append(0)                            # pad the last byte when N*N is odd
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


async def run(dut, A, B, relu=0, shift=0, load_a=True, acc=0):
    if load_a:
        await load(dut, "LOAD_A", A)
    await load(dut, "LOAD_B", B)
    await send(dut, "START", relu=relu, shift=shift, acc=acc)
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
    B = np.arange(N * N).reshape(N, N) - 4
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
        for shift in range(4):
            await check(dut, M, M, relu, shift, tag="most negative")


@cocotb.test()
async def test_mixed_signs(dut):
    await reset(dut)
    A = np.where(np.indices((N, N)).sum(0) % 2 == 0, LO, HI)
    await check(dut, A, A.T, tag="mixed")


@cocotb.test()
async def test_random(dut):
    await reset(dut)
    seed = int(os.environ.get("SEED", np.random.SeedSequence().entropy % 2**32))
    dut._log.info(f"seed={seed}  (re-run with SEED={seed})")
    rng = np.random.default_rng(seed)
    for i in range(N_RANDOM):
        A = rng.integers(LO, HI + 1, (N, N))
        B = rng.integers(LO, HI + 1, (N, N))
        relu, shift = int(rng.integers(0, 2)), int(rng.integers(0, 4))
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
    A = np.arange(1, N * N + 1).reshape(N, N) % 8
    await load(dut, "LOAD_A", A)
    await load(dut, "LOAD_B", A)
    await send(dut, "START")
    dut.rst_n.value = 0                        # reset while computing
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)
    await check(dut, A, A, tag="after mid-compute reset")


@cocotb.test()
async def test_accumulate(dut):
    """START with acc=1 adds to the previous results instead of clearing them."""
    await reset(dut)
    seed = int(os.environ.get("SEED", np.random.SeedSequence().entropy % 2**32))
    dut._log.info(f"seed={seed}")
    rng = np.random.default_rng(seed)
    for case in range(200):
        runs = int(rng.integers(1, 5))                 # 1..4 runs summed
        total = np.zeros((N, N), dtype=np.int64)
        for r in range(runs):
            A = rng.integers(LO, HI + 1, (N, N))
            B = rng.integers(LO, HI + 1, (N, N))
            relu, shift = int(rng.integers(0, 2)), int(rng.integers(0, 4))
            total += A.astype(np.int64) @ B.astype(np.int64)
            got = await run(dut, A, B, relu, shift, acc=1 if r else 0)
            exp = tinytpu_ref(np.eye(N, dtype=int), total, relu, shift)   # I @ total = total
            assert (got == exp).all(), f"case {case} run {r}: got={got} exp={exp}"


@cocotb.test()
async def test_xor_demo(dut):
    """Two-layer XOR network computed on TinyTPU. Multiplies, additions and ReLU all on chip.
    N >= 3: [x1, x2, 1] fits in one run per layer.  N = 2: 4x4 matrices in 2x2 tiles with accumulate."""
    await reset(dut)
    X  = np.array([[0, 0, 1, 0], [0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 0]])   # x1, x2, bias, pad
    W1 = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, -1, 1, 0], [0, 0, 0, 0]])  # h1=x1+x2, h2=x1+x2-1
    W2 = np.array([[1, 0, 0, 0], [-2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])  # y = h1 - 2*h2

    async def matmul(A, B, relu):
        """A (rows x 4) times B (4 x 4) on the chip, in N x N tiles; returns rows x 4."""
        K = 4 if N < 3 else 3                      # inner size actually used (bias column = 3rd)
        rows = A.shape[0]
        Ap = np.zeros((-(-rows // N) * N, -(-K // N) * N), int); Ap[:rows, :K] = A[:, :K]
        Bp = np.zeros((Ap.shape[1], -(-4 // N) * N), int); Bp[:K, :4] = B[:K, :4]
        C = np.zeros((Ap.shape[0], Bp.shape[1]), int)
        for i in range(0, Ap.shape[0], N):
            for j in range(0, Bp.shape[1], N):
                for kk, k in enumerate(range(0, Ap.shape[1], N)):
                    C[i:i+N, j:j+N] = await run(dut, Ap[i:i+N, k:k+N], Bp[k:k+N, j:j+N],
                                                relu=relu, acc=1 if kk else 0)
        return C[:rows, :4]

    H = await matmul(X, W1, relu=1)                # layer 1, ReLU on chip
    Y = list((await matmul(H, W2, relu=0))[:, 0])  # layer 2
    for (x1, x2), y in zip(X[:, :2], Y):
        dut._log.info(f"XOR({x1},{x2}) = {y}   <- computed on TinyTPU {N}x{N} (MACs, accumulation and ReLU on chip)")
    assert Y == [0, 1, 1, 0]
