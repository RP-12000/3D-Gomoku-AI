"""训练小网络。第 8 课的作业文件之一：把 1 个 TODO 写完，check_small.py 全部通过以后直接运行。

和 train.py 一样，随时可以按 Ctrl+C 停下，下次运行会接着练。用的是另外三个文件，以前的网络不会被动到：
    small_latest.pt    最新的小网络
    small_best.pt      目前最好的小网络
    small_log.csv      训练记录，play_ui.py 的“训练曲线”会显示它

和 train.py 不同的地方：
    1. 网络换成 SmallNet，自我对弈换成 play_game_vcf
    2. 学习率会慢慢降低，不再从头到尾都一样
    3. 不再做考卷（带上检查以后几乎都是满分），改成和你第 100 轮的旧网络比赛，双方都带检查
"""
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from policy_value_net import make_net_evaluator
from self_play_vcf import play_game_vcf
from small_net import SmallNet, build_net, count_parameters, load_any_net
from train import (C_PUCT, N_WORKERS, ReplayBuffer, make_player, play_match, run_jobs, save_safely, start_worker,
                   train_on_buffer)
from vcf import with_vcf

FOLDER = Path(__file__).parent
LATEST, BEST, LOG = FOLDER / "small_latest.pt", FOLDER / "small_best.pt", FOLDER / "small_log.csv"
OLD_NET = FOLDER / "best_net.pt"       # 当尺子用的旧网络，不会改动它

N_ROUNDS = 80             # 练到第几轮自动停
GAMES_PER_ROUND = 40
N_SIMS = 200              # 自我对弈时，每步搜索次数
BUFFER_SIZE = 160_000     # 增强后的条数
MIN_BUFFER = 12_000       # 数据太少时先不训练
BATCH_SIZE = 256
REUSE = 12                # 平均每条原始数据被训练多少次

LR_START = 3e-3           # 一开始的学习率
LR_END = 5e-4             # 最后的学习率
DECAY_FROM = 50           # 从第几轮开始降
DECAY_TO = 80             # 到第几轮降完

MATCH_EVERY = 5           # 每几轮比赛一次
MATCH_GAMES = 32
MATCH_SIMS = 100
REPLACE_SCORE = 0.55      # 得分达到这个数，才取代目前最好的小网络


def learning_rate(round_number: int) -> float:
    """第 round_number 轮用的学习率。

    DECAY_FROM 以前（包括它）：一直是 LR_START
    DECAY_TO 以后（包括它）  ：一直是 LR_END
    两者之间：每一轮都乘上同一个比例，平滑地从 LR_START 降到 LR_END
              例如正好走到一半时，应该是 LR_START 和 LR_END 相乘再开平方
    """
    if round_number < DECAY_FROM:
        return LR_START
    if round_number >= DECAY_TO:
        return LR_END
    return LR_END * (LR_START / LR_END) ** ((DECAY_TO - round_number) / (DECAY_TO - DECAY_FROM))


# ---------- 下面已经写好：多进程、保存、打印 ----------

def pack(net) -> tuple:
    """把网络变成可以寄给其他进程的样子。"""
    return net.config, {name: t.detach().numpy().copy() for name, t in net.state_dict().items()}


def unpack(packed: tuple):
    config, weights = packed
    net = build_net(config)
    net.load_state_dict({name: torch.as_tensor(a) for name, a in weights.items()})
    return net


def self_play_job(job) -> list:
    packed, seed = job
    return play_game_vcf(make_net_evaluator(unpack(packed)), N_SIMS, np.random.default_rng(seed), C_PUCT)


def match_job(job) -> float:
    """双方都带连续冲四检查，这样比的才是网络本身。"""
    packed_a, packed_b, seed = job
    a, b = (make_player(with_vcf(make_net_evaluator(unpack(p))), MATCH_SIMS, C_PUCT) for p in (packed_a, packed_b))
    return play_match(a, b, 2, np.random.default_rng(seed))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rng = np.random.default_rng()
    net = load_any_net(LATEST) if LATEST.exists() else SmallNet()
    best = load_any_net(BEST) if BEST.exists() else unpack(pack(net))
    old = pack(load_any_net(OLD_NET)) if OLD_NET.exists() else None
    done = len(LOG.read_text(encoding="utf-8").splitlines()) - 1 if LOG.exists() else 0
    if not LOG.exists():
        LOG.write_text("round,moves,black_score,policy_loss,value_loss,old,match,lr,seconds\n", encoding="utf-8")
    print(f"{count_parameters(net):,} 个参数，{'从第 %d 轮继续' % done if done else '从零开始'}，"
          f"{N_WORKERS} 个进程，每轮 {GAMES_PER_ROUND} 盘。按 Ctrl+C 停下。", flush=True)

    optimizer = torch.optim.AdamW(net.parameters(), lr=LR_START, weight_decay=1e-3)
    buffer = ReplayBuffer(BUFFER_SIZE)
    pool = ProcessPoolExecutor(N_WORKERS, initializer=start_worker)
    seeds = lambda n: rng.integers(2 ** 62, size=n).tolist()
    compete = lambda a, b: float(np.mean(run_jobs(pool, match_job, [(a, b, s) for s in seeds(MATCH_GAMES // 2)])))
    try:
        while done < N_ROUNDS:
            start = time.perf_counter()
            done += 1
            packed = pack(net)
            games = [g for g in run_jobs(pool, self_play_job, [(packed, s) for s in seeds(GAMES_PER_ROUND)]) if g]
            for game in games:
                buffer.add_game(game)
            n_positions = sum(len(g) for g in games)
            moves = n_positions / len(games)
            # 每条数据里己方和对手的棋子一样多，说明当时轮到黑棋
            black = np.mean([(g[0][2] * (1 if g[0][0][0].sum() == g[0][0][1].sum() else -1) + 1) / 2 for g in games])

            lr = learning_rate(done)
            for group in optimizer.param_groups:
                group["lr"] = lr
            policy_loss = value_loss = float("nan")
            if len(buffer) >= MIN_BUFFER:
                policy_loss, value_loss = train_on_buffer(
                    net, optimizer, buffer, max(1, n_positions * REUSE // BATCH_SIZE), BATCH_SIZE, rng)
                save_safely(net, LATEST)

            note, against_old, match = "", "", ""
            if done % MATCH_EVERY == 0:
                packed = pack(net)
                if old:
                    against_old = compete(packed, old)
                    note += f"，对旧网络 {against_old:.0%}"
                match = compete(packed, pack(best))
                note += f"，对最好的小网络 {match:.0%}"
                if match >= REPLACE_SCORE:
                    best = unpack(packed)
                    save_safely(best, BEST)
                    note += "，取代它！"

            seconds = time.perf_counter() - start
            with LOG.open("a", encoding="utf-8") as f:
                f.write(f"{done},{moves:.1f},{black:.3f},{policy_loss:.4f},{value_loss:.4f},"
                        f"{against_old},{match},{lr:.6f},{seconds:.0f}\n")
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
