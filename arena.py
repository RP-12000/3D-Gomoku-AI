"""正式比赛：训练出来的网络 对 第 2 课的纯 MCTS。第 6 课的作业文件：把 3 个 TODO 写完。

写完一个 TODO 就运行一次 check_arena.py。全部通过以后直接运行这个文件，就会开始比赛。
"""
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gomoku_board import BLACK, WHITE, GomokuBoard
from policy_value_net import load_net, make_net_evaluator
from search import Node, make_rollout_evaluator
from train import C_PUCT, N_WORKERS, make_player, random_opening, run_jobs, start_worker


def play_pair(player_a, player_b, opening: GomokuBoard) -> tuple:
    """用同一个开局下两盘：第一盘 A 执黑，第二盘 A 执白。

    返回 (A 执黑的得分, A 执白的得分)：赢 1 分，平 0.5 分，输 0 分。
    opening 不能被改动，两盘都要从它的副本开始。
    """
    score_black, score_white = 0.0, 0.0
    for i in range(2):
        board = opening.copy()
        players = (player_a, player_b) if i == 0 else (player_b, player_a)
        while True:
            if board.game_result()[0]:
                break
            action = players[0](board)
            board.play(action)
            players = players[::-1]
        is_over, winner = board.game_result()
        assert is_over, "比赛应该结束了"
        if i == 0:
            score_black = (winner == BLACK) if i % 2 == 0 else (winner == WHITE)
            score_black += 0.5 if winner == 0 else 0.0
        else:
            score_white = (winner == BLACK) if i % 2 == 0 else (winner == WHITE)
            score_white += 0.5 if winner == 0 else 0.0
    return score_black, score_white


def standard_error(scores: list) -> float:
    """平均得分的标准误差：scores 的标准差，除以 盘数的平方根。它说明平均得分大概会有多大的运气成分。"""
    if not scores:
        return 0.0
    return np.std(scores) / np.sqrt(len(scores))


def top_moves(root: Node, k: int) -> list:
    """搜索次数最多的 k 步，从多到少，返回 [(action, 搜索次数的比例, 平均价值 q), ...]。"""
    sorted_children = sorted(root.children.items(), key=lambda item: item[1].visits, reverse=True)
    return [(action, child.visits / (root.visits - 1), child.q) for action, child in sorted_children[:k]]


# ---------- 下面已经写好 ----------

NET_FILE = "best_net.pt"
NET_SIMS = 200         # 网络每步搜索多少次
PURE_SIMS = 2000       # 纯 MCTS 每步搜索多少次，是网络的 10 倍
N_PAIRS = 20           # 多少个开局，每个开局下两盘


def pair_job(job) -> tuple:
    net_path, seed = job
    rng = np.random.default_rng(seed)
    network = make_player(make_net_evaluator(load_net(net_path)), NET_SIMS, C_PUCT)
    pure = make_player(make_rollout_evaluator(seed), PURE_SIMS, 5.0)
    return play_pair(network, pure, random_opening(rng))


def report(name: str, scores: list) -> bool:
    """打印一行成绩。扣掉两倍标准误差以后还超过 50%，才算真的更强，不是运气。"""
    mean, error = float(np.mean(scores)), 2 * standard_error(scores)
    print(f"   {name}：{len(scores)} 盘，得分 {mean:.0%}，误差约 ±{error:.0%}")
    return mean - error > 0.5


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    net_path = Path(__file__).parent / NET_FILE
    print(f"{NET_FILE}（每步 {NET_SIMS} 次）对 纯 MCTS（每步 {PURE_SIMS} 次），共 {2 * N_PAIRS} 盘，请稍等……", flush=True)
    start = time.perf_counter()
    seeds = np.random.default_rng().integers(2 ** 62, size=N_PAIRS).tolist()
    pool = ProcessPoolExecutor(N_WORKERS, initializer=start_worker)
    try:
        results = run_jobs(pool, pair_job, [(net_path, s) for s in seeds])
    except KeyboardInterrupt:
        print("\n停下了，这次比赛不算。")
        return
    finally:
        for child in multiprocessing.active_children():
            child.terminate()
        pool.shutdown(cancel_futures=True)
    as_black, as_white = (list(scores) for scores in zip(*results))
    passed = [report("网络执黑", as_black), report("网络执白", as_white)]
    print(f"   用时 {time.perf_counter() - start:.0f} 秒")
    if all(passed):
        print("执黑执白都明显更强。第一步完成！")
    else:
        print("还不能确定它两种颜色都更强。可以再训练一段时间，或者把 N_PAIRS 调大，让误差变小。")


if __name__ == "__main__":
    main()
