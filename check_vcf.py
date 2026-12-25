"""第 7 课自测。直接运行这个文件，不需要改它。"""
import sys
import time
import traceback

import numpy as np

from gomoku_board import BLACK, DIRECTIONS, WHITE, GomokuBoard
from search import best_action, run_search
from vcf import Position, find_vcf, make_lines, with_vcf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 下面的局面都来自真实的对局：把 action 从左到右依次落子，黑棋先走。
# 每一项：名称、落子顺序、所有正确的第一步（空的表示没有连续冲四）
POSITIONS = [
    ("自己已经有四，直接赢，不用管对手的四", [40, 30, 0, 39, 1, 48, 21, 57, 66, 49, 2, 29, 3, 19], {4}),
    ("走一步就变成活四", [41, 48, 31, 21, 39, 47, 49, 29, 40, 38], {22, 42, 43, 58}),
    ("走一步就变成双四", [49, 50, 41, 33, 39, 40, 29, 59, 30, 48, 32, 31, 19, 9, 22, 42, 38, 14, 20, 21], {11, 46, 47, 54}),
    ("要连续冲四两次", [48, 41, 30, 49, 39, 57, 21, 12, 33, 65, 73, 31, 40, 50, 32, 24, 56, 64, 38, 37, 46, 54, 22, 14, 47, 51], {20}),
    ("对手有四，堵的那一步正好也赢", [30, 32, 50, 40, 48, 42, 39, 57, 21, 12, 22, 49, 38, 46, 58, 68, 28, 18, 41, 67, 66, 47, 37,
                                      36, 29, 45, 31], {27}),
    ("对手有四，边堵边冲四，一共三次", [40, 50, 48, 32, 30, 41, 59, 49, 57, 21, 39, 66, 58, 56, 38, 28, 60, 61, 68, 78, 37, 36, 51,
                                        23, 14, 22, 20, 46, 76, 52, 42, 25, 24], {33}),
    ("对手有一个成五点，堵的那一步不能冲四", [30, 49, 32, 41, 31, 33, 29], set()),
    ("对手有两个成五点，来不及了", [30, 39, 22, 38, 32, 40, 41, 37, 36, 29, 49, 47, 57, 56], set()),
    ("能冲四，但是对手每次都堵得住（一）", [41, 30, 31, 21, 39, 47, 40, 38, 22, 13], set()),
    ("能冲四，但是对手每次都堵得住（二）", [41, 32, 31, 51, 49, 33, 40, 58, 39, 42], set()),
]
CORNER = [31, 49, 30, 32, 48, 39, 29, 41, 28, 27, 38, 58, 20, 47, 22, 46, 14, 6, 40, 50, 10, 59]    # 黑棋走 0 就赢


class CheckFailed(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise CheckFailed(message)


def setup(moves):
    board = GomokuBoard()
    for action in moves:
        board.play(action)
    return board


def cell(action):
    return f"{action}（第 {action // 9} 行第 {action % 9} 列）"


def recount(lines, stones):
    """用最笨的办法重新数一遍每条线上的棋子，拿来核对。"""
    return {p: [sum(stones[a] == p for a in line) for line in lines] for p in (BLACK, WHITE)}


# ---------------------------------------------------------------- TODO 1
def check_make_lines():
    for size, n, total in ((9, 5, 140), (5, 4, 28), (3, 3, 8)):
        lines = make_lines(size, n)
        expect(isinstance(lines, list) and lines, "应该返回一个列表")
        expect(all(np.ndim(a) == 0 for line in lines for a in line),
               "每条线里应该是 action（一个整数），不是 (row, col)。action = row * size + col")
        expect(all(len(set(line)) == n for line in lines), f"n_in_row={n} 时，每条线应该有 {n} 个不同的格子")
        for line in lines:
            cells = sorted(divmod(int(a), size) for a in line)
            steps = {(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells, cells[1:])}
            expect(all(0 <= r < size and 0 <= c < size for r, c in cells) and len(steps) == 1
                   and steps <= {(0, 1), (1, 0), (1, 1), (1, -1)},
                   f"{size}×{size} 棋盘上，{cells} 不是一条直线。是不是从棋盘右边绕到了下一行？要分别检查 row 和 col")
        expect(len({frozenset(line) for line in lines}) == len(lines), "有的线重复了。DIRECTIONS 的反方向不用再走一遍")
        expect(len(lines) == total, f"{size}×{size} 棋盘、{n} 子连线，一共应该有 {total} 条，你有 {len(lines)} 条")


# ---------------------------------------------------------------- TODO 2
def check_place_undo():
    rng = np.random.default_rng(0)
    for _ in range(20):
        position = Position(GomokuBoard())
        stones, history = [0] * 81, []
        for step in range(60):
            if history and rng.random() < 0.4:
                action = history.pop()
                position.undo(action)
                stones[action], what = 0, f"undo({action})"
            else:
                action = int(rng.choice([a for a in range(81) if stones[a] == 0]))
                player = BLACK if rng.random() < 0.5 else WHITE
                position.place(action, player)
                history.append(action)
                stones[action], what = player, f"place({action}, {player})"
            expect(list(position.stones) == stones, f"{what} 以后，stones 不对")
            right = recount(position.lines, stones)
            for player, name in ((BLACK, "黑棋"), (WHITE, "白棋")):
                expect(list(position.count[player]) == right[player],
                       f"{what} 以后，{name}的 count 不对。只有经过这一格的线（lines_at）、只有这颗子的颜色，才要改")


# ---------------------------------------------------------------- TODO 3
def check_open_cells():
    for _, moves, _ in POSITIONS:
        board = setup(moves)
        position = Position(board)
        stones = board.stones.reshape(-1).tolist()
        for line_ids in (None, position.lines_at[moves[-1]]):
            ids = range(len(position.lines)) if line_ids is None else line_ids
            for player in (BLACK, WHITE):
                for have in (3, 4):
                    right = set()
                    for i in ids:
                        on_line = [stones[a] for a in position.lines[i]]
                        if on_line.count(player) == have and on_line.count(-player) == 0:
                            right |= {a for a in position.lines[i] if stones[a] == 0}
                    out = position.open_cells(player, have, line_ids)
                    expect(isinstance(out, set), "应该返回一个 set")
                    where = "" if line_ids is None else f"，只检查经过 {moves[-1]} 的线"
                    expect(out == right, f"player={player}，have={have}{where}：应该是 {sorted(right)}，"
                                         f"你的是 {sorted(out)}\n{board}")


# ---------------------------------------------------------------- TODO 4
def check_find_vcf():
    def ask(name, moves, answers, depth):
        board = setup(moves)
        position = Position(board)
        out = find_vcf(position, board.current_player, depth)
        who = "黑棋 X" if board.current_player == BLACK else "白棋 O"
        text = f"“{name}”，轮到{who}走，depth={depth}："
        if answers:
            expect(out is not None, f"{text}应该走 {'、'.join(map(cell, sorted(answers)))}，你返回了 None\n{board}")
            expect(not isinstance(out, bool) and np.ndim(out) == 0, f"{text}应该返回 action，你返回了 {out!r}")
            expect(int(out) in answers, f"{text}应该走 {'、'.join(map(cell, sorted(answers)))}，你走了 {cell(int(out))}\n{board}")
        else:
            expect(out is None, f"{text}没有连续冲四，应该返回 None，你返回了 {out!r}\n{board}")
        clean = Position(board)
        expect(position.stones == clean.stones and position.count == clean.count,
               f"{text}找完以后，棋盘上多了或少了棋子。每个 place 都要有对应的 undo，找到了也一样")

    for name, moves, answers in POSITIONS:
        ask(name, moves, answers, 10)
    ask(POSITIONS[0][0], POSITIONS[0][1], POSITIONS[0][2], 0)
    ask(POSITIONS[5][0], POSITIONS[5][1], POSITIONS[5][2], 3)
    ask(POSITIONS[5][0] + "，但只准冲四两次", POSITIONS[5][1], set(), 2)


# ---------------------------------------------------------------- TODO 5
def check_with_vcf():
    asked = []

    def plain(board):
        asked.append(board)
        return np.full(81, 1 / 81), 0.25

    evaluate = with_vcf(plain)
    for name, moves, answers in POSITIONS + [("走 action 0 就赢", CORNER, {0})]:
        board = setup(moves)
        before = board.stones.copy()
        asked.clear()
        priors, value = evaluate(board)
        who = "黑棋" if board.current_player == BLACK else "白棋"
        text = f"“{name}”，轮到{who}走："
        expect(np.array_equal(board.stones, before) and board.move_count == len(moves), f"{text}传进来的 board 被改动了")
        found = find_vcf(Position(setup(moves)), board.current_player)
        expect(found in answers if answers else found is None, "find_vcf 的结果还不对，先让 TODO 4 通过")
        if not answers:
            expect(asked and value == 0.25 and np.allclose(priors, 1 / 81), f"{text}没有连续冲四，应该原样返回 evaluate(board)")
            continue
        expect(not asked, f"{text}有连续冲四时，priors 和 value 都由你给，不用再问原来的 evaluate。"
                          + ("0 也是一个正确的 action，但它在 if 里算 False" if answers == {0} else ""))
        expect(value == 1.0, f"{text}value 应该是 1.0，你的是 {value}。它是接下来轮到走的人的视角，和颜色无关")
        priors = np.asarray(priors)
        expect(priors.shape == (81,), f"{text}priors 应该有 81 个数")
        expect(abs(priors.sum() - 1) < 1e-6 and priors.max() > 0.999 and int(priors.argmax()) in answers,
               f"{text}priors 应该只有 {'或'.join(map(cell, sorted(answers)))} 是 1，其他都是 0")

    _, moves, answers = POSITIONS[4]
    choice = int(best_action(run_search(setup(moves), evaluate, 50)))
    expect(choice in answers, f"接上 run_search 以后，应该走 {cell(min(answers))}，结果走了 {cell(choice)}")


CHECKS = [
    ("TODO 1  make_lines", check_make_lines),
    ("TODO 2  place 和 undo", check_place_undo),
    ("TODO 3  open_cells", check_open_cells),
    ("TODO 4  find_vcf", check_find_vcf),
    ("TODO 5  with_vcf", check_with_vcf),
]


def main():
    passed = 0
    for name, check in CHECKS:
        try:
            check()
        except NotImplementedError as e:
            print(f"○ {name}：还差 {e}")
        except CheckFailed as e:
            print(f"✗ {name}：{e}")
        except Exception:
            print(f"✗ {name}：运行时报错了，完整信息如下")
            traceback.print_exc(file=sys.stdout)
        else:
            passed += 1
            print(f"✓ {name}", flush=True)
    print(f"\n通过 {passed}/{len(CHECKS)}")
    if passed == len(CHECKS):
        boards = [setup(moves[:n]) for _, moves, _ in POSITIONS for n in range(len(moves) + 1)]
        start = time.perf_counter()
        for board in boards:
            find_vcf(Position(board), board.current_player)
        ms = (time.perf_counter() - start) / len(boards) * 1000
        print(f"平均每个局面用 {ms:.2f} 毫秒。" + ("够快了。" if ms < 0.3 else "有点慢，应该在 0.1 毫秒左右，把代码发给我看看。"))
        print("可以比赛了：先停下 train.py，再运行 vs_gobang.py。")


if __name__ == "__main__":
    main()
