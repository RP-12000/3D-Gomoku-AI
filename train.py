"""训练循环。第 5 课的作业文件：把 4 个 TODO 写完。

每一轮做四件事：
    1. 用现在的网络自我对弈很多盘（多个进程同时下）
    2. 把棋局放进经验池，从里面随机抽数据训练网络
    3. 和“目前最好的网络”比赛，赢得够多就取代它
    4. 保存，打印进度

写完一个 TODO 就运行一次 check_train.py。全部通过后直接运行本文件开始训练。
随时可以按 Ctrl+C 停下，下次运行会从上次保存的地方继续。
"""
import multiprocessing
import os
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from exam import grade
from gomoku_board import BLACK, WHITE, GomokuBoard
from policy_value_net import PolicyValueNet, load_net, make_net_evaluator, make_optimizer, save_net, train_step
from search import best_action, run_search
from self_play import augment, play_game


class ReplayBuffer:
    """经验池：只保留最近的数据，训练时随机抽。"""

    def __init__(self, capacity: int):
        self.data = deque(maxlen=capacity)      # 满了以后，最旧的会自动掉出去

    def __len__(self) -> int:
        return len(self.data)

    def add_game(self, game: list) -> None:
        """把一盘棋的每条 (planes, pi, z) 增强成 8 条，放进 self.data。"""
        for i in range(len(game)):
            planes, pi, z = game[i]
            data = augment(planes, pi)
            for aug_planes, aug_pi in data:
                self.data.append((aug_planes, aug_pi, z))

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple:
        """随机抽 batch_size 条（可以重复），返回三个 float32 张量：

        planes (B, 3, 9, 9)，pi (B, 81)，z (B,)
        """
        indices = rng.integers(len(self.data), size=batch_size)
        planes = np.stack([self.data[i][0] for i in indices]).astype(np.float32)
        pi = np.stack([self.data[i][1] for i in indices]).astype(np.float32)
        z = np.array([self.data[i][2] for i in indices], dtype=np.float32)
        return torch.from_numpy(planes), torch.from_numpy(pi), torch.from_numpy(z)


def train_on_buffer(net: PolicyValueNet, optimizer, buffer: ReplayBuffer, n_steps: int, batch_size: int,
                    rng: np.random.Generator) -> tuple:
    """训练 n_steps 步，每步重新抽一批，返回 (平均策略损失, 平均价值损失)。"""
    total_p_loss, total_v_loss = 0.0, 0.0
    for i in range(n_steps):
        planes, pi, z = buffer.sample(batch_size, rng)
        policy_loss, value_loss = train_step(net, optimizer, planes, pi, z)
        total_p_loss += policy_loss
        total_v_loss += value_loss
    return total_p_loss / n_steps, total_v_loss / n_steps


def make_player(evaluate, n_sims: int, c_puct: float = 2.5):
    """（已写好）把 evaluate 变成一个棋手：给它棋盘，它返回要走的 action。比赛时不加噪声。"""
    return lambda board: int(best_action(run_search(board, evaluate, n_sims, c_puct)))


def random_opening(rng: np.random.Generator) -> GomokuBoard:
    """（已写好）在中间 3×3 里随机下两步，让每盘比赛的开局不一样。轮到黑棋走。"""
    board = GomokuBoard()
    for action in rng.choice([30, 31, 32, 39, 40, 41, 48, 49, 50], 2, replace=False):
        board.play(int(action))
    return board


def play_match(player_a, player_b, n_games: int, rng: np.random.Generator) -> float:
    """A 和 B 比赛 n_games 盘，返回 A 的平均得分：赢 1 分，平 0.5 分，输 0 分。

    player_a(board) 和 player_b(board) 都返回要走的 action。
    第 0、2、4… 盘 A 执黑，第 1、3、5… 盘 A 执白。黑棋先走有优势，所以必须轮流。
    每盘都从 random_opening(rng) 开始。
    """
    score = 0.0
    for i in range(n_games):
        board = random_opening(rng)
        players = (player_a, player_b) if i % 2 == 0 else (player_b, player_a)
        while True:
            if board.game_result()[0]:
                break
            action = players[0](board)
            board.play(action)
            players = players[::-1]
        is_over, winner = board.game_result()
        assert is_over, "比赛应该结束了"
        score += (winner == BLACK) if i % 2 == 0 else (winner == WHITE)
        score += 0.5 if winner == 0 else 0.0
    return score / n_games


# ---------- 下面已经写好：多进程、保存、打印 ----------

FOLDER = Path(__file__).parent
LATEST, BEST, LOG = FOLDER / "latest_net.pt", FOLDER / "best_net.pt", FOLDER / "train_log.csv"

N_WORKERS = max(1, (os.cpu_count() or 2) // 2)
N_SIMS = 200              # 自我对弈时，每步搜索次数
C_PUCT = 2.5              # 搜索时先验有多大的发言权。play_game 要先加上这个参数，见讲义
GAMES_PER_ROUND = 40
BUFFER_SIZE = 120_000     # 增强后的条数
MIN_BUFFER = 8_000        # 数据太少时先不训练，免得死记硬背
BATCH_SIZE = 256
REUSE = 12                # 平均每条原始数据被训练多少次
MATCH_EVERY = 5           # 每几轮比赛一次
MATCH_GAMES = 32
MATCH_SIMS = 100
REPLACE_SCORE = 0.55      # 得分达到这个数，才取代目前最好的网络


def pack(net: PolicyValueNet) -> tuple:
    """把网络变成可以寄给其他进程的样子。"""
    return net.config, {name: t.detach().numpy().copy() for name, t in net.state_dict().items()}


def unpack(packed: tuple) -> PolicyValueNet:
    config, weights = packed
    net = PolicyValueNet(**config)
    net.load_state_dict({name: torch.as_tensor(a) for name, a in weights.items()})
    return net


def exit_with_parent():
    multiprocessing.parent_process().join()           # 一直等到主进程消失
    os._exit(1)


def start_worker():
    torch.set_num_threads(1)                          # 每个进程只用一个核，互相不抢
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C 只由主进程处理
    threading.Thread(target=exit_with_parent, daemon=True).start()    # 主进程被强行关掉时，自己也退出


def self_play_job(job) -> list:
    packed, seed = job
    return play_game(make_net_evaluator(unpack(packed)), N_SIMS, np.random.default_rng(seed), c_puct=C_PUCT)


def match_job(job) -> float:
    packed_a, packed_b, seed = job
    a, b = (make_player(make_net_evaluator(unpack(p)), MATCH_SIMS) for p in (packed_a, packed_b))
    return play_match(a, b, 2, np.random.default_rng(seed))


def run_jobs(pool, job, arguments: list) -> list:
    """让所有进程一起做，全部做完后按顺序返回结果。"""
    futures = [pool.submit(job, a) for a in arguments]
    while wait(futures, timeout=0.5).not_done:        # 每半秒醒一次。Windows 上一直等的话，Ctrl+C 会没反应
        pass
    return [f.result() for f in futures]


def save_safely(net: PolicyValueNet, path: Path):
    """先写到临时文件再改名，这样写到一半被关掉，原来的文件也不会坏。"""
    save_net(net, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rng = np.random.default_rng()
    net = load_net(LATEST) if LATEST.exists() else PolicyValueNet()
    best = load_net(BEST) if BEST.exists() else unpack(pack(net))
    done = len(LOG.read_text(encoding="utf-8").splitlines()) - 1 if LOG.exists() else 0
    if not LOG.exists():
        LOG.write_text("round,moves,black_score,policy_loss,value_loss,exam,match,seconds\n", encoding="utf-8")
    print(f"{'从第 %d 轮继续' % done if done else '从零开始'}，{N_WORKERS} 个进程，每轮 {GAMES_PER_ROUND} 盘。按 Ctrl+C 停下。", flush=True)

    optimizer = make_optimizer(net)
    buffer = ReplayBuffer(BUFFER_SIZE)
    pool = ProcessPoolExecutor(N_WORKERS, initializer=start_worker)
    seeds = lambda n: rng.integers(2 ** 62, size=n).tolist()
    try:
        while True:
            start = time.perf_counter()
            done += 1
            packed = pack(net)
            games = run_jobs(pool, self_play_job, [(packed, s) for s in seeds(GAMES_PER_ROUND)])
            for game in games:
                buffer.add_game(game)
            n_positions = sum(len(g) for g in games)
            moves = n_positions / len(games)
            black = np.mean([(g[0][2] + 1) / 2 for g in games])

            policy_loss = value_loss = float("nan")
            if len(buffer) >= MIN_BUFFER:
                policy_loss, value_loss = train_on_buffer(
                    net, optimizer, buffer, max(1, n_positions * REUSE // BATCH_SIZE), BATCH_SIZE, rng)
                save_safely(net, LATEST)

            note, exam, match = "", "", ""
            if done % MATCH_EVERY == 0:
                packed = pack(net)
                match = float(np.mean(run_jobs(
                    pool, match_job, [(packed, pack(best), s) for s in seeds(MATCH_GAMES // 2)])))
                exam = sum(grade(make_net_evaluator(net), MATCH_SIMS))
                note = f"，考卷 {exam}/40，对最好的网络得分 {match:.0%}"
                if match >= REPLACE_SCORE:
                    best = unpack(packed)
                    save_safely(best, BEST)
                    note += "，取代它！"

            seconds = time.perf_counter() - start
            with LOG.open("a", encoding="utf-8") as f:
                f.write(f"{done},{moves:.1f},{black:.3f},{policy_loss:.4f},{value_loss:.4f},{exam},{match},{seconds:.0f}\n")
            loss = (f"策略损失 {policy_loss:.3f}，价值损失 {value_loss:.3f}" if policy_loss == policy_loss
                    else "数据还太少，先不训练")
            print(f"第 {done} 轮：平均 {moves:.0f} 步，黑棋得分 {black:.0%}，{loss}，{seconds:.0f} 秒{note}", flush=True)
    except KeyboardInterrupt:
        print("\n停下了。网络已经保存，下次运行会继续。")
    finally:
        for child in multiprocessing.active_children():
            child.terminate()                         # 没下完的棋不要了，马上停
        pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
