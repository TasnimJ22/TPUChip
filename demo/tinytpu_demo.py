# TinyTPU demo for the Tiny Tapeout demo board (MicroPython, RP2040).
# Copy to the board (e.g. `mpremote cp tinytpu_demo.py :`) and run `import tinytpu_demo`.
# Team "Latch Me If You Can". Untested on hardware: written from the tt-micropython-firmware API
# and checked against the simulated chip.
from ttboard.demoboard import DemoBoard

N = 3                                    # array size: must match project.v
CMD_LOAD_A, CMD_LOAD_B, CMD_START, CMD_READ = 0, 1, 2, 3

tt = DemoBoard.get()
tt.shuttle.tt_um_latchme_tinytpu.enable()
tt.uio_oe_pico.value = 0b0111_1111      # RP2 drives uio[6:0]; the chip drives uio[7] (done)
tt.clock_project_stop()                  # we clock by hand, one edge per command


def tick(n=1):
    for _ in range(n):
        tt.clock_project_once()


def reset():
    tt.ui_in.value = 0
    tt.uio_in.value = 0
    tt.reset_project(True)
    tick(5)
    tt.reset_project(False)
    tick(2)


def send(cmd, value=0, relu=0, shift=0, acc=0):
    tt.ui_in.value = value & 0xFF
    tt.uio_in.value = 1 | (cmd << 1) | (relu << 3) | (shift << 4) | (acc << 6)
    tick()                               # the chip samples the command on this edge
    tt.uio_in.value = 0


def pack(M):
    """N x N matrix of INT4 values -> bytes, row-major, first value in the low nibble."""
    v = [x & 0xF for row in M for x in row]
    if len(v) % 2:
        v.append(0)
    return [v[i] | (v[i + 1] << 4) for i in range(0, len(v), 2)]


def done():
    return (int(tt.uio_out.value) >> 7) & 1


def run(A, B, relu=0, shift=0, acc=0):
    for byte in pack(A):
        send(CMD_LOAD_A, byte)
    for byte in pack(B):
        send(CMD_LOAD_B, byte)
    send(CMD_START, relu=relu, shift=shift, acc=acc)
    for _ in range(50):
        if done():
            break
        tick()
    else:
        raise RuntimeError("done never went high")
    out = []
    for _ in range(N * N):
        send(CMD_READ)
        v = int(tt.uo_out.value)
        out.append(v if relu else (v - 256 if v > 127 else v))
    return [out[r * N:(r + 1) * N] for r in range(N)]


def zeros(r, c):
    return [[0] * c for _ in range(r)]


def matmul(A, B, relu):
    """A (R x K) times B (K x M) on the chip, cut into N x N tiles.
    The chip adds the partial products (accumulate) and applies ReLU."""
    R, K, M = len(A), len(B), len(B[0])
    up = lambda x: -(-x // N) * N
    Ap, Bp = zeros(up(R), up(K)), zeros(up(K), up(M))
    for i in range(R):
        for k in range(K):
            Ap[i][k] = A[i][k]
    for k in range(K):
        for j in range(M):
            Bp[k][j] = B[k][j]
    C = zeros(up(R), up(M))
    for i in range(0, up(R), N):
        for j in range(0, up(M), N):
            for kk, k in enumerate(range(0, up(K), N)):
                T = run([row[k:k + N] for row in Ap[i:i + N]],
                        [row[j:j + N] for row in Bp[k:k + N]],
                        relu=relu, acc=1 if kk else 0)
            for r in range(N):
                for c in range(N):
                    C[i + r][j + c] = T[r][c]
    return [row[:M] for row in C[:R]]


def xor_demo():
    X  = [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]]          # x1, x2, bias
    W1 = [[1, 1, 0], [1, 1, 0], [0, -1, 1]]                     # h1=x1+x2, h2=x1+x2-1, pass 1
    W2 = [[1], [-2], [0]]                                       # y = h1 - 2*h2
    H = matmul(X, W1, relu=1)
    Y = matmul(H, W2, relu=0)
    for n in range(4):
        print("XOR(%d,%d) = %d" % (X[n][0], X[n][1], Y[n][0]))


reset()
I = [[1 if r == c else 0 for c in range(N)] for r in range(N)]
B = [[(r * N + c) - 4 for c in range(N)] for r in range(N)]
print("Identity x B =", run(I, B), " expected", B)
xor_demo()