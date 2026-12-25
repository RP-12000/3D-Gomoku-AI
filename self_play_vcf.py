"""带连续冲四检查的自我对弈。第 8 课的作业文件之一：把 1 个 TODO 写完。

和第 4 课的 play_game 有三个不同：
    1. 搜索时用 with_vcf(evaluate)，网络不用再自己去记这些又长又窄的杀棋
    2. 一轮到的人已经能连续冲四赢，这盘棋就不用下完了，直接判他赢
    3. 开局先随机放 0 到 2 颗子，让每盘棋更不一样

写完以后运行 check_small.py。
"""
import numpy as np

from gomoku_board import GomokuBoard
from search import run_search
from self_play import choose_action, visit_policy, with_root_noise
from vcf import Position, find_vcf, with_vcf


def random_start(rng: np.random.Generator) -> GomokuBoard:
    """（已写好）空棋盘上随机放 0 到 2 颗子。"""
    board = GomokuBoard()
    for action in rng.choice(81, int(rng.integers(0, 3)), replace=False):
        board.play(int(action))
    return board


def play_game_vcf(evaluate, n_sims: int, rng: np.random.Generator, c_puct: float = 2.5, board: GomokuBoard = None) -> list:
    """自己和自己下一整盘，返回 [(planes, pi, z), ...]，和 play_game 的格式一样。

    evaluate 是网络原来的 evaluate，还没有带检查。
    board 是开局，没有给就用 random_start(rng)。

    每一步按这个顺序：
        1. 棋局已经结束：停。赢家看 game_result()
        2. 轮到的人有连续冲四：停。赢家就是他。这个局面不用搜索，也不放进数据
        3. 其他情况和 play_game 一样：搜索（带检查，根上再加噪声），得到 pi，记下数据，选一步走
    最后回头给每条数据填上 z，视角还是【当时轮到走的人】。
    """
    board = board or random_start(rng)
    games = []
    terminated = False
    while True:
        if board.game_result()[0]:
            break
        if find_vcf(Position(board), board.current_player) is not None:
            terminated = True
            break
        # 搜索得到 pi
        noisy_evaluate = with_vcf(with_root_noise(evaluate, rng))
        root = run_search(board, noisy_evaluate, n_sims, c_puct=c_puct)
        pi = visit_policy(root, board.size)

        # 记录当前局面和策略
        planes = board.get_planes()
        games.append((planes, pi, board.current_player))

        # 选择下一步
        action = choose_action(pi, board.move_count, rng)
        board.play(action)

    # 回填输赢结果
    if terminated:
        winner = board.current_player
    else:
        is_over, winner = board.game_result()
        assert is_over, "游戏应该结束了"
    new_games = [(planes, pi, winner * player) for planes, pi, player in games]
    return new_games