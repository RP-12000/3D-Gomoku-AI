"""自我对弈，产生训练数据。

一条训练数据是 (planes, pi, z)：
    planes  当时的局面，就是 board.get_planes()
    pi      搜索之后，每个位置的搜索次数比例（比网络的直觉更可靠，所以拿来当老师）
    z       这盘棋最后的输赢，视角是【当时轮到走的人】
"""
import numpy as np

from gomoku_board import GomokuBoard
from search import Node, run_search
from vcf import Position, find_vcf, with_vcf


def with_root_noise(evaluate, rng: np.random.Generator, alpha: float = 0.15, fraction: float = 0.25):
    """返回一个新的 evaluate：只在【第一次】被调用时，往先验概率里掺噪声。

    run_search 每次搜索，第一个评估的一定是根局面。所以只掺第一次，就等于只在根上加噪声，
    而且 run_search 一个字都不用改。之后的调用原样返回。

    新先验 = (1 - fraction) * 原先验 + fraction * 噪声
    噪声用 rng.dirichlet 产生，只给合法位置，参数全是 alpha。
    """
    first_call = True

    def evaluate_with_noise(board):
        nonlocal first_call
        if first_call:
            first_call = False
            # 产生噪声
            noise = rng.dirichlet([alpha] * len(board.legal_actions()))
            # 将噪声应用到先验概率上
            priors, value = evaluate(board)
            for i, action in enumerate(board.legal_actions()):
                priors[action] = (1 - fraction) * priors[action] + fraction * noise[i]
        else:
            priors, value = evaluate(board)
        return priors, value

    return evaluate_with_noise


def visit_policy(root: Node, size: int) -> np.ndarray:
    """把根节点每个孩子的搜索次数变成比例，返回长度 size*size、总和为 1 的数组。"""
    pi = np.zeros(size * size)
    total_visits = sum(child.visits for child in root.children.values())
    if total_visits > 0:
        for action, child in root.children.items():
            pi[action] = child.visits / total_visits
    return pi


def choose_action(pi: np.ndarray, move_count: int, rng: np.random.Generator, n_random_moves: int = 8) -> int:
    """前 n_random_moves 步按 pi 的概率随机选，让每盘棋不一样；之后都选 pi 最大的。"""
    if move_count < n_random_moves:
        return rng.choice(len(pi), p=pi)
    else:
        return int(np.argmax(pi))


def random_start(rng: np.random.Generator) -> GomokuBoard:
    """空棋盘上随机放 0 到 2 颗子。"""
    board = GomokuBoard()
    for action in rng.choice(81, int(rng.integers(0, 3)), replace=False):
        board.play(int(action))
    return board


def play_game(evaluate, n_sims: int, rng: np.random.Generator, c_puct: float = 2.5, board: GomokuBoard = None) -> list:
    """自己和自己下一整盘，返回 [(planes, pi, z), ...]，每一步一条。

    evaluate 是网络原来的 evaluate，还没有带检查。
    board 是开局，没有给就用 random_start(rng)。

    每一步按这个顺序：
        1. 棋局已经结束：停。赢家看 game_result()
        2. 轮到的人有连续冲四：停。赢家就是他。这个局面不用搜索，也不放进数据
        3. 其他情况：搜索（带检查，根上再加噪声），得到 pi，记下数据，选一步走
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


def augment(planes: np.ndarray, pi: np.ndarray) -> list:
    """返回 8 个 (planes, pi)：4 种旋转，每种再加上左右翻转。

    五子棋转一转、翻一翻，道理不变，所以一条数据可以当 8 条用。
    planes 的形状是 (3, size, size)，要转的是后两维。pi 要先变成棋盘形状，做同样的变换，再变回一维。
    """
    res = []
    size = planes.shape[1]
    pi_board = pi.reshape(size, size)
    for k in range(4):  # 旋转 0、90、180、270 度
        rotated_planes = np.rot90(planes, k=k, axes=(1, 2))
        rotated_pi_board = np.rot90(pi_board, k=k)
        res.append((rotated_planes, rotated_pi_board.reshape(-1)))
        # 左右翻转
        flipped_planes = np.flip(rotated_planes, axis=2)
        flipped_pi_board = np.flip(rotated_pi_board, axis=1)
        res.append((flipped_planes, flipped_pi_board.reshape(-1)))
    return res
