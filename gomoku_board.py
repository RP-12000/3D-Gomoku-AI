"""五子棋棋盘（无禁手）。第 1 课的作业文件：把 4 个 TODO 写完。

约定（后面每一课都靠它，请先读懂）：
    黑棋 = +1，白棋 = -1，空 = 0
    stones[row, col] 存棋子
    action 是 0 ~ size*size-1 的整数，action = row * size + col
    current_player 永远表示“接下来轮到谁走”

写完一个 TODO 就运行一次 check_board.py，它会告诉你对不对。
"""
import numpy as np

BLACK = 1
WHITE = -1
EMPTY = 0

# 四条线：横、竖、主对角、副对角。每条线只写一个方向，反方向取负号即可。
DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]


class GomokuBoard:
    def __init__(self, size: int = 9, n_in_row: int = 5):
        self.size = size
        self.n_in_row = n_in_row
        self.stones = np.zeros((size, size), dtype=np.int8)
        self.current_player = BLACK
        self.last_action = None
        self.move_count = 0

    # ---------- 下面三个已经写好，可以直接用 ----------

    def copy(self) -> "GomokuBoard":
        """复制棋盘。MCTS 每次模拟都要复制一次，所以只复制必要的东西。"""
        new = GomokuBoard(self.size, self.n_in_row)
        new.stones = self.stones.copy()
        new.current_player = self.current_player
        new.last_action = self.last_action
        new.move_count = self.move_count
        return new

    def legal_actions(self) -> np.ndarray:
        """所有空位的 action。"""
        return np.flatnonzero(self.stones == EMPTY)

    def __str__(self) -> str:
        symbols = {BLACK: "X", WHITE: "O", EMPTY: "."}
        lines = ["  " + " ".join(str(c) for c in range(self.size))]
        for r in range(self.size):
            row = " ".join(symbols[int(v)] for v in self.stones[r])
            lines.append(f"{r} {row}")
        return "\n".join(lines)

    # ---------- 下面四个由你来写 ----------

    def is_legal(self, action: int) -> bool:
        """action 在棋盘范围内，并且那个位置是空的，才返回 True。"""
        row, col = divmod(action, self.size)
        if 0 <= row < self.size and 0 <= col < self.size:
            return self.stones[row, col] == EMPTY
        return False

    def play(self, action: int) -> None:
        """当前玩家在 action 落子，然后轮到对手。

        不合法时抛出 ValueError，并且棋盘不能有任何改变。
        需要更新 4 样东西：stones、last_action、move_count、current_player。
        """
        if not self.is_legal(action):
            raise ValueError("Invalid action")

        row, col = divmod(action, self.size)
        self.stones[row, col] = self.current_player
        self.last_action = action
        self.move_count += 1
        self.current_player = -self.current_player

    def game_result(self) -> tuple:
        """返回 (is_over, winner)。

        还没结束：(False, None)
        有人赢了：(True, BLACK) 或 (True, WHITE)
        平局：    (True, 0)

        无禁手规则：连成 n_in_row 个或更多都算赢。
        """
        if self.last_action is None:
            return False, None  # 游戏还没开始
        row, col = divmod(self.last_action, self.size)
        player = self.stones[row, col]
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in [-1, 1]:
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < self.size and 0 <= c < self.size and self.stones[r, c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= self.n_in_row:
                return True, player
        if self.move_count == self.size * self.size:
            return True, 0  # 平局
        return False, None

    def get_planes(self) -> np.ndarray:
        """给神经网络看的棋盘，形状 (3, size, size)，类型 np.float32。

        第 0 层：当前玩家的【全部】棋子，有子为 1，其余为 0
        第 1 层：对手的【全部】棋子
        第 2 层：上一步落子的位置（开局没有上一步，整层为 0）
        """
        planes = np.zeros((3, self.size, self.size), dtype=np.float32)
        planes[0] = (self.stones == self.current_player).astype(np.float32)
        planes[1] = (self.stones == -self.current_player).astype(np.float32)
        if self.last_action is not None:
            row, col = divmod(self.last_action, self.size)
            planes[2, row, col] = 1.0
        return planes
