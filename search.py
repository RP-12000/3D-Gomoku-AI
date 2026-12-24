"""蒙特卡洛树搜索（MCTS）。第 2 课的作业文件：把 4 个 TODO 写完。

全文件只有一条视角约定，请先记住：

    value 永远表示“在这个局面里，接下来轮到谁走，对谁有多好”：+1 必胜，-1 必败，0 平。
    Node 里的 value_sum 表示“对走出这一步的人有多好”，因为是走这一步的人在做选择。

这两个人正好是对手，所以从 value 记到 Node 时要取反。旧代码错的就是这里。

写完一个 TODO 就运行一次 check_search.py。
"""
import math

import numpy as np

from gomoku_board import GomokuBoard


class Node:
    """搜索树上的一个节点，代表“走了某一步之后”的局面。"""

    def __init__(self, prior: float):
        self.prior = prior        # P：还没搜索时，觉得这一步有多值得看
        self.visits = 0           # N：搜索了多少次
        self.value_sum = 0.0      # 累计价值，视角是走出这一步的人
        self.children = {}        # action -> Node

    @property
    def q(self) -> float:
        """平均价值 Q。没搜索过时当作 0。"""
        return self.value_sum / self.visits if self.visits else 0.0

    def select_child(self, c_puct: float) -> tuple:
        """返回得分最高的 (action, child)。

        得分 = child.q + c_puct * child.prior * sqrt(self.visits) / (1 + child.visits)
        """
        score = {a: (child.q + c_puct * child.prior * math.sqrt(self.visits) / (1 + child.visits))
                 for a, child in self.children.items()}
        best_action = max(score, key=score.get)
        return best_action, self.children[best_action]


def rollout(board: GomokuBoard, rng: np.random.Generator) -> float:
    """从 board 开始双方随机下到结束，返回这一局的 value。

    视角：调用这个函数时的 board.current_player。那个人赢了是 1.0，输了是 -1.0，平局是 0.0。
    不能改动传进来的 board。传进来的 board 有可能已经结束了。
    """
    new_board = board.copy()
    is_over, winner = new_board.game_result()
    active_player = new_board.current_player #现在的视角，针对于当前局面，和后续模拟落子无关
    if is_over:
        return winner * new_board.current_player
    actions = rng.permutation(new_board.legal_actions())
    for action in actions:
        new_board.play(action)
        is_over, winner = new_board.game_result()
        if is_over:
            return winner * active_player
    raise RuntimeError("不可能走到这里")



def backup(path: list, value: float) -> None:
    """把一次模拟的结果记到走过的每个节点上。

    path 是从根到叶子的节点列表：[根, ..., 叶子]。
    value 的视角：叶子局面里接下来轮到走的人。
    每个节点要做两件事：visits 加 1，value_sum 加上【它自己视角】的价值。
    """
    value = - value  # 叶子局面里接下来轮到走的人，和叶子节点的父亲是对手
    for i in range(len(path) - 1, -1, -1):
        node = path[i]
        node.visits += 1
        node.value_sum += value
        value = -value  # 换视角

def run_search(board: GomokuBoard, evaluate, n_sims: int = 1000, c_puct: float = 5.0) -> Node:
    """从 board 开始搜索 n_sims 次，返回根节点。不能改动传进来的 board。

    evaluate(board) 返回 (priors, value)：
        priors  长度 size*size 的数组，每个 action 的先验概率
        value   视角是 board.current_player
    这一课的 evaluate 用随机模拟。第 4 课换成神经网络，这个函数一个字都不用改。
    """
    root = Node(prior=1.0)
    for _ in range(n_sims):
        # 1. 选择：复制一份棋盘，从根开始，只要节点有孩子就 select_child 往下走，
        #    每走一步都要在棋盘上落子，并把节点加进 path
        # 2. 看叶子局面结束了没有
        #      结束了：不扩展，自己算出 value
        #      没结束：用 evaluate 得到 priors 和 value，给每个合法 action 建一个孩子
        # 3. 回传：backup(path, value)
        new_board = board.copy()
        path = [root]
        while path[-1].children:
            action, child = path[-1].select_child(c_puct)
            new_board.play(action)
            path.append(child)
        is_over, winner = new_board.game_result()
        if is_over:
            value = winner * new_board.current_player
        else:
            priors, value = evaluate(new_board)
            legal = new_board.legal_actions()
            for action in legal:
                path[-1].children[action] = Node(prior=priors[action])
        backup(path, value)
    return root


# ---------- 下面已经写好，可以直接用 ----------

def make_rollout_evaluator(seed=None):
    """这一课的 evaluate：每个合法位置的先验都一样，价值来自一局随机模拟。"""
    rng = np.random.default_rng(seed)

    def evaluate(board):
        legal = board.legal_actions()
        priors = np.zeros(board.size ** 2)
        priors[legal] = 1.0 / len(legal)
        return priors, rollout(board, rng)

    return evaluate


def best_action(root: Node) -> int:
    """最终走搜索次数最多的那一步。次数比平均价值更稳，不容易被一两次运气骗到。"""
    return max(root.children, key=lambda a: root.children[a].visits)
