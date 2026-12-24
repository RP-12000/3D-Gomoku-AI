"""教网络两件事：能连五就连五，对手要连五就堵住。然后用同一张考卷考它。

通过 check_net.py 之后直接运行，不需要改。大约两三分钟。

这里的题目和答案是程序按规则自动出的，只用来确认“棋盘、网络、损失、搜索”整条线路是通的。
真正的训练（第 4、5 课）不会有人告诉它答案，全靠自己和自己下棋。
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from exam import take_exam
from policy_value_net import PolicyValueNet, make_net_evaluator, make_optimizer, save_net, train_step
from search import make_rollout_evaluator

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SIZE = 9
STEPS = 600
BATCH = 256
N_SIMS = 300
NET_PATH = Path(__file__).with_name("taught_net.pt")     # 约 1 MB


def five_windows():
    """棋盘上所有连续 5 格的组合，每个组合是 5 个 action。"""
    out = []
    for r in range(SIZE):
        for c in range(SIZE):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= r + 4 * dr < SIZE and 0 <= c + 4 * dc < SIZE:
                    out.append([(r + k * dr) * SIZE + c + k * dc for k in range(5)])
    return np.array(out)


WINDOWS = five_windows()


def winning_cells(mine, theirs):
    """mine、theirs 形状 (B, 81)。返回 (B, 81)：mine 走哪些格子能立刻连五。"""
    ready = (mine[:, WINDOWS].sum(2) == 4) & (theirs[:, WINDOWS].sum(2) == 0)
    cells = np.zeros(mine.shape, dtype=bool)
    b, w = np.nonzero(ready)
    for k in range(5):
        cells[b, WINDOWS[w, k]] = True
    return cells & ~mine


def make_batch(rng, n):
    """随机出 n 道题。每题有一方已经有四颗子，差一颗连五。返回 (planes, pi, z, answers)。"""
    order = rng.random((n, SIZE * SIZE)).argsort(1)
    window = WINDOWS[rng.integers(len(WINDOWS), size=n)]
    four = rng.random((n, 5)).argsort(1)[:, :4]
    rows = np.arange(n)
    sides = np.zeros((2, n, SIZE * SIZE), dtype=bool)       # 0 是我方，1 是对手
    owner = rng.integers(2, size=n)
    sides[owner[:, None], rows[:, None], np.take_along_axis(window, four, 1)] = True
    n_each = rng.integers(4, 13, size=n)
    extra = rng.integers(2, size=n)                         # 轮到黑棋时子数相同，轮到白棋时对手多一颗
    for side in (0, 1):
        need = n_each + side * extra - sides[side].sum(1)
        free = ~(sides[0] | sides[1])
        free[rows[:, None], window] = False                 # 不堵住那个空位
        rank = np.take_along_axis(np.cumsum(np.take_along_axis(free, order, 1), 1), order.argsort(1), 1)
        sides[side] |= free & (rank <= need[:, None])
    mine, theirs = sides
    keep = ~((mine[:, WINDOWS].all(2) | theirs[:, WINDOWS].all(2)).any(1))
    mine, theirs = mine[keep], theirs[keep]

    win, block = winning_cells(mine, theirs), winning_cells(theirs, mine)
    can_win = win.any(1)
    answers = np.where(can_win[:, None], win, block)
    pi = answers / answers.sum(1, keepdims=True)
    # 我能赢：+1。对手有两个以上的点能赢而我堵不过来：-1。其余当作不好说：0。
    z = np.where(can_win, 1.0, np.where(block.sum(1) >= 2, -1.0, 0.0))

    planes = np.zeros((len(mine), 3, SIZE * SIZE), dtype=np.float32)
    planes[:, 0], planes[:, 1] = mine, theirs
    last = (rng.random(theirs.shape) * theirs).argmax(1)    # 上一步是对手走的，随便挑一颗
    planes[np.arange(len(mine)), 2, last] = 1
    return (torch.from_numpy(planes.reshape(-1, 3, SIZE, SIZE)),
            torch.from_numpy(pi.astype(np.float32)), torch.from_numpy(z.astype(np.float32)), answers)


def accuracy(net, rng):
    """用从没见过的新题考网络自己，不带任何搜索。"""
    planes, _, _, answers = make_batch(rng, 1000)
    net.eval()
    with torch.no_grad():
        best = net(planes)[0].argmax(1).numpy()
    return answers[np.arange(len(best)), best].mean()


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = PolicyValueNet(SIZE)
    optimizer = make_optimizer(net)

    print(f"训练前，网络不搜索直接答题，正确率 {accuracy(net, rng):.1%}", flush=True)
    start = time.perf_counter()
    for step in range(1, STEPS + 1):
        planes, pi, z, _ = make_batch(rng, BATCH)
        policy_loss, value_loss = train_step(net, optimizer, planes, pi, z)
        if step % 100 == 0:
            print(f"第 {step} 步：策略损失 {policy_loss:.3f}，价值损失 {value_loss:.3f}，"
                  f"新题正确率 {accuracy(net, rng):.1%}，用时 {time.perf_counter() - start:.0f} 秒", flush=True)
    save_net(net, NET_PATH)
    print(f"网络已保存到 {NET_PATH.name}\n")

    take_exam(make_rollout_evaluator(0), N_SIMS, "第 2 课的纯 MCTS")
    take_exam(make_net_evaluator(net), N_SIMS, "网络 + 同一个 MCTS")


if __name__ == "__main__":
    main()
