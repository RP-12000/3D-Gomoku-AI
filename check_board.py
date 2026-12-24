"""第 1 课自测。直接运行这个文件，不需要改它。

每个 TODO 单独检查，写完一个就可以运行一次。
唯一的关联：如果你的 play() 调用了 is_legal()，要先让 TODO 1 通过。
"""
import sys
import traceback

import numpy as np

from gomoku_board import BLACK, EMPTY, WHITE, GomokuBoard

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class CheckFailed(Exception):
    pass


def expect(condition, message, board=None):
    if not condition:
        if board is not None:
            message += "\n当时的棋盘（X 黑，O 白）：\n" + str(board)
        raise CheckFailed(message)


def make(black, white, last, to_move, size=9, n_in_row=5):
    """直接摆出一个局面，不经过 play()。坐标是 (row, col)。"""
    b = GomokuBoard(size, n_in_row)
    for r, c in black:
        b.stones[r, c] = BLACK
    for r, c in white:
        b.stones[r, c] = WHITE
    b.last_action = None if last is None else last[0] * size + last[1]
    b.move_count = len(black) + len(white)
    b.current_player = to_move
    return b


def result_of(board):
    out = board.game_result()
    expect(isinstance(out, tuple) and len(out) == 2,
           f"game_result() 应该返回 (is_over, winner) 两个值，你返回了 {out!r}")
    return bool(out[0]), out[1]


def has_five_anywhere(stones, n):
    """用最笨的办法扫描全盘，拿来和你的快速写法对答案。"""
    size = stones.shape[0]
    windows = []
    for r in range(size):
        for c in range(size):
            if c + n <= size:
                windows.append(stones[r, c:c + n])
            if r + n <= size:
                windows.append(stones[r:r + n, c])
            if c + n <= size and r + n <= size:
                square = stones[r:r + n, c:c + n]
                windows.append(square.diagonal())
                windows.append(square[:, ::-1].diagonal())
    return any(abs(int(w.sum())) == n for w in windows)


# ---------------------------------------------------------------- TODO 1
def check_is_legal():
    b = make([(4, 4)], [(0, 0)], (0, 0), BLACK)
    expect(b.is_legal(1), "空位 action=1 应该合法")
    expect(b.is_legal(80), "右下角 action=80 应该合法")
    expect(not b.is_legal(40), "(4,4) 已经有黑子，不应该合法")
    expect(not b.is_legal(0), "(0,0) 已经有白子，不应该合法")
    expect(not b.is_legal(81), "action=81 超出 9×9 棋盘，不应该合法")
    expect(not b.is_legal(-1), "action=-1 不应该合法。注意 Python 的负数下标不会报错，会取到最后一格")


# ---------------------------------------------------------------- TODO 2
def check_play():
    b = GomokuBoard()
    b.play(13)
    expect(b.stones[1, 4] == BLACK, "action=13 应该落在第 1 行第 4 列，而且是黑子（黑先）", b)
    expect(int(np.abs(b.stones).sum()) == 1, "落一步棋后，棋盘上应该只有 1 颗子", b)
    expect(b.current_player == WHITE, "黑棋走完，current_player 应该变成 WHITE")
    expect(b.last_action == 13, f"last_action 应该是 13，现在是 {b.last_action}")
    expect(b.move_count == 1, f"move_count 应该是 1，现在是 {b.move_count}")
    b.play(0)
    expect(b.stones[0, 0] == WHITE, "第二步应该是白子", b)
    expect(b.current_player == BLACK, "白棋走完，current_player 应该变回 BLACK")

    for bad in (0, 81, -1):
        before = (b.stones.copy(), b.current_player, b.last_action, b.move_count)
        try:
            b.play(bad)
        except ValueError:
            pass
        else:
            raise CheckFailed(f"play({bad}) 不合法，应该抛出 ValueError，但是没有")
        same = (np.array_equal(before[0], b.stones)
                and before[1:] == (b.current_player, b.last_action, b.move_count))
        expect(same, f"play({bad}) 被拒绝后，棋盘不应该有任何改变。先检查合法性，再改数据")


# ---------------------------------------------------------------- TODO 3
def check_game_result():
    far = [(8, 0), (8, 2), (8, 4), (8, 6)]   # 对手的散子，连不起来

    b = GomokuBoard()
    expect(result_of(b) == (False, None), "空棋盘还没结束，应该返回 (False, None)")

    cases = [
        ("横向五连", [(2, c) for c in range(3, 8)], (2, 7)),
        ("竖向五连", [(r, 5) for r in range(1, 6)], (1, 5)),
        ("主对角五连", [(i, i) for i in range(5)], (4, 4)),
        ("副对角五连", [(i, 8 - i) for i in range(5)], (0, 8)),
        ("最后一子落在中间，把两边连起来", [(2, c) for c in range(5)], (2, 2)),
        ("六连（无禁手，长连也算赢）", [(2, c) for c in range(6)], (2, 3)),
    ]
    for name, line, last in cases:
        b = make(line, far, last, WHITE)
        expect(result_of(b) == (True, BLACK),
               f"{name}：应该是 (True, BLACK)，你返回 {b.game_result()}", b)
        b = make(far, line, last, BLACK)
        expect(result_of(b) == (True, WHITE),
               f"{name}（白棋）：应该是 (True, WHITE)，你返回 {b.game_result()}", b)

    b = make([(2, c) for c in range(4)], far[:3], (2, 3), WHITE)
    expect(result_of(b) == (False, None), "只有四连，还没结束", b)
    b = make([(2, 0), (2, 1), (2, 2), (2, 4), (2, 5)], far, (2, 5), WHITE)
    expect(result_of(b) == (False, None), "中间断开了，不算五连", b)
    b = make([(2, 6), (2, 7), (2, 8), (3, 0), (3, 1)], far, (3, 0), WHITE)
    expect(result_of(b) == (False, None),
           "这些子的 action 编号连续，但是跨了行，不算五连。要用 row、col 判断边界", b)

    b = make([(0, c) for c in range(4)], [(6, 0), (6, 2), (6, 4)], (0, 3), WHITE, size=7, n_in_row=4)
    expect(result_of(b) == (True, BLACK),
           "7×7 四子棋里四连应该赢。不要把 5 写死，用 self.n_in_row", b)

    full = np.array([[BLACK if ((c + 2 * r) // 2) % 2 == 0 else WHITE for c in range(9)]
                     for r in range(9)], dtype=np.int8)
    b = GomokuBoard()
    b.stones, b.move_count, b.last_action = full.copy(), 81, 80
    b.current_player = -int(full[8, 8])
    expect(result_of(b) == (True, 0), f"棋盘满了又没有五连，是平局 (True, 0)，你返回 {b.game_result()}", b)

    b.stones[8, 4:9] = BLACK
    b.current_player = WHITE
    expect(result_of(b) == (True, BLACK), "最后一子填满棋盘的同时连成五子，是赢，不是平局。先判断赢，再判断平局", b)

    rng = np.random.default_rng(0)
    for _ in range(60):
        b = GomokuBoard()
        for action in rng.permutation(81):
            player = b.current_player
            b.stones[action // 9, action % 9] = player
            b.last_action, b.move_count, b.current_player = int(action), b.move_count + 1, -player
            if has_five_anywhere(b.stones, 5):
                answer = (True, player)
            else:
                answer = (True, 0) if b.move_count == 81 else (False, None)
            expect(result_of(b) == answer,
                   f"随机对局中结果不对：上一步是 ({action // 9},{action % 9})，"
                   f"应该是 {answer}，你返回 {b.game_result()}", b)
            if answer[0]:
                break


# ---------------------------------------------------------------- TODO 4
def check_planes():
    b = GomokuBoard()
    p = b.get_planes()
    expect(isinstance(p, np.ndarray), "get_planes() 应该返回 numpy 数组")
    expect(p.shape == (3, 9, 9), f"形状应该是 (3, 9, 9)，你的是 {p.shape}")
    expect(p.dtype == np.float32, f"类型应该是 float32，你的是 {p.dtype}")
    expect(not p.any(), "空棋盘的三层应该全是 0")

    black = [(0, 0), (0, 1), (0, 2), (3, 3), (5, 5), (7, 1), (6, 8)]
    white = [(8, 8), (8, 6), (7, 7), (1, 4), (2, 6), (4, 0), (5, 2)]
    b = make(black, white, (5, 2), BLACK)
    p = b.get_planes()
    expect(p.min() >= 0, "三层里只应该有 0 和 1，你的结果里出现了负数", b)
    expect(int(p[0].sum() + p[1].sum()) == 14,
           f"棋盘上有 14 颗子，前两层加起来却是 {int(p[0].sum() + p[1].sum())} 颗。"
           "旧代码就错在这里：网络只看得见最近几步", b)
    expect(all(p[0][s] == 1 for s in black), "轮到黑棋走，第 0 层应该是黑棋的全部棋子", b)
    expect(all(p[1][s] == 1 for s in white), "轮到黑棋走，第 1 层应该是白棋的全部棋子", b)
    expect(p[2].sum() == 1 and p[2][5, 2] == 1, "第 2 层应该只有上一步 (5,2) 是 1", b)

    b.current_player = WHITE
    q = b.get_planes()
    expect(np.array_equal(q[0], p[1]) and np.array_equal(q[1], p[0]),
           "同一个棋盘换成白棋走，第 0 层和第 1 层应该互换。第 0 层是“当前玩家”，不是“黑棋”", b)

    before = b.stones.copy()
    q[:] = 9
    expect(np.array_equal(before, b.stones), "修改 planes 不应该影响棋盘本身")


CHECKS = [
    ("TODO 1  is_legal", check_is_legal),
    ("TODO 2  play", check_play),
    ("TODO 3  game_result", check_game_result),
    ("TODO 4  get_planes", check_planes),
]


def main():
    passed = 0
    for name, check in CHECKS:
        try:
            check()
        except NotImplementedError as e:
            print(f"○ {name}：还没写（{e}）")
        except CheckFailed as e:
            print(f"✗ {name}：{e}")
        except Exception:
            print(f"✗ {name}：运行时报错了，完整信息如下")
            traceback.print_exc(file=sys.stdout)
        else:
            passed += 1
            print(f"✓ {name}")
    print(f"\n通过 {passed}/{len(CHECKS)}")
    if passed == len(CHECKS):
        print("第 1 课完成！回到对话里告诉 Claude，一起看你的代码，然后开始第 2 课。")


if __name__ == "__main__":
    main()
