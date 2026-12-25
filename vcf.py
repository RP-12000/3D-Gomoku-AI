"""连续冲四（VCF）：每一步都逼对手只能堵一个点，一直逼到赢。第 7 课的作业文件：把 5 个 TODO 写完。

几个词：
    五连线    棋盘上任意连着的 5 格，横、竖、两种斜线都算。9×9 棋盘一共有 140 条
    冲四      走一步以后，某条五连线里有自己的 4 颗子和 1 个空格，下一步就能赢
    成五点    冲四里的那个空格。对手必须马上堵在这里，不然就输

写完一个 TODO 就运行一次 check_vcf.py。
"""
from functools import lru_cache

import numpy as np

from gomoku_board import BLACK, DIRECTIONS, WHITE, GomokuBoard

MAX_DEPTH = 10        # 最多连续冲四多少次
MAX_NODES = 300       # 一次最多看多少个局面，免得遇到很乱的棋时算太久


def make_lines(size: int, n_in_row: int) -> list:
    """列出棋盘上所有的五连线，每条是一个列表，里面是 n_in_row 个 action。

    从每一格出发，沿 DIRECTIONS 的每个方向走 n_in_row 格，全部在棋盘里才算。
    """
    lines = []
    for action in range(size * size):
        row, col = action // size, action % size
        for dr, dc in DIRECTIONS:
            line = []
            for i in range(n_in_row):
                r, c = row + i * dr, col + i * dc
                if 0 <= r < size and 0 <= c < size:
                    line.append(r * size + c)
                else:
                    break
            if len(line) == n_in_row:
                lines.append(line)
    return lines


@lru_cache(maxsize=None)
def get_lines(size: int, n_in_row: int) -> tuple:
    """返回 (lines, lines_at)。lines_at[action] 是经过这一格的所有五连线的编号。算一次就记住，不会重复算。"""
    lines = make_lines(size, n_in_row)
    lines_at = [[i for i, line in enumerate(lines) if action in line] for action in range(size * size)]
    return lines, lines_at


class Position:
    """专门用来找冲四的棋盘。

    stones[action]     这一格的棋子：BLACK、WHITE 或 0
    count[player][i]   第 i 条五连线里，player 有几颗子
    """

    def __init__(self, board: GomokuBoard):
        self.n_in_row = board.n_in_row
        self.lines, self.lines_at = get_lines(board.size, board.n_in_row)
        self.stones = [0] * board.size ** 2
        self.count = {BLACK: [0] * len(self.lines), WHITE: [0] * len(self.lines)}
        self.nodes = 0                              # 已经看过多少个局面
        for action, stone in enumerate(board.stones.reshape(-1).tolist()):
            if stone:
                self.place(action, stone)

    def place(self, action: int, player: int) -> None:
        """player 在 action 落子：更新 stones，再把经过这一格的每条线的 count 加 1。"""
        self.stones[action] = player
        for i in self.lines_at[action]:
            self.count[player][i] += 1

    def undo(self, action: int) -> None:
        """把 action 上的棋子拿走，stones 和 count 都要恢复成落子以前的样子。"""
        player = self.stones[action]
        self.stones[action] = 0
        for i in self.lines_at[action]:
            self.count[player][i] -= 1

    def open_cells(self, player: int, have: int, line_ids=None) -> set:
        """找出这样的五连线：里面正好有 player 的 have 颗子，没有对手的子。返回这些线上所有的空格。

        have = 4：返回的是 player 的成五点，走上去就赢
        have = 3：返回的是 player 能冲四的点
        line_ids 是要检查的线的编号。不给就检查全部的线。
        """
        if line_ids is None:
            line_ids = range(len(self.lines))
        open_cells = set()
        for i in line_ids:
            if self.count[player][i] == have and self.count[-player][i] == 0:
                for a in self.lines[i]:
                    if self.stones[a] == 0:
                        open_cells.add(a)
        return open_cells


def find_vcf(position: Position, player: int, depth: int = MAX_DEPTH):
    """轮到 player 走。能靠连续冲四赢，就返回第一步的 action；找不到就返回 None。

    1. 自己有成五点：直接返回它
    2. depth 是 0：返回 None
    3. 对手有成五点：有两个以上就返回 None。只有一个的话，这一步必须走在那里
    4. 逐个试自己能冲四的点：落子，再看自己有几个成五点
           两个以上：对手堵不住，这一步就能赢
           正好一个：对手堵在那里，然后用 depth - 1 接着找
       试完要把落下的子都拿走，不管有没有找到
    """
    position.nodes += 1
    if position.nodes > MAX_NODES:
        return None
    open_cells = position.open_cells(player, 4)
    if open_cells:
        return open_cells.pop()                      # 1. 自己有成五点：直接返回它
    if depth == 0:
        return None                                  # 2. depth 是 0：返回 None
    open_cells = position.open_cells(-player, 4)
    if len(open_cells) > 1:
        return None                                  # 3. 对手有成五点：有两个以上就返回 None
    candidates = position.open_cells(player, 3)                # 4. 逐个试自己能冲四的点
    if len(open_cells) > 0:
        candidates = open_cells & candidates                  # 对手只有一个成五点，这一步必须走在那里
    for action in candidates:
        position.place(action, player)
        open_cells2 = position.open_cells(player, 4)
        if len(open_cells2) > 1:                            # 两个以上：对手堵不住，这一步就能赢
            position.undo(action)
            return action
        if len(open_cells2) == 1:                           # 正好一个：对手堵在那里，然后用 depth - 1 接着找
            action2 = open_cells2.pop()
            position.place(action2, -player)
            new_action = find_vcf(position, player, depth - 1)
            position.undo(action2)
            if new_action is not None:
                position.undo(action)
                return action
        position.undo(action)                               # 试完要把落下的子都拿走，不管有没有找到


def with_vcf(evaluate):
    """给 evaluate 加上连续冲四检查，返回一个新的 evaluate，可以直接交给 run_search。

    找到了：这一步的先验是 1，其他都是 0；value 是 1.0，因为接下来轮到走的人必胜。不用再问原来的 evaluate
    找不到：原样返回 evaluate(board)
    """
    def evaluate_with_vcf(board: GomokuBoard) -> tuple:
        position = Position(board)
        action = find_vcf(position, board.current_player)
        if action is not None:
            size = board.size
            priors = np.zeros(size * size, dtype=np.float32)
            priors[action] = 1.0
            return priors, 1.0
        return evaluate(board)

    return evaluate_with_vcf
