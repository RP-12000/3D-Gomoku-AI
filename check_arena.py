"""第 6 课自测。直接运行这个文件，不需要改它。"""
import sys
import traceback

import numpy as np

from arena import play_pair, standard_error, top_moves
from gomoku_board import BLACK, WHITE, GomokuBoard
from search import make_rollout_evaluator, run_search

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class CheckFailed(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise CheckFailed(message)


# ---------------------------------------------------------------- TODO 1
def check_play_pair():
    seen = []

    def strong(board):
        """专心在第 0 行连四个。"""
        seen.append((board.current_player, board.stones.tobytes()))
        return next(a for a in (0, 1, 2, 3, 5, 6, 7, 8) if board.is_legal(a))

    def weak(board):
        """专门下在连不起来的地方。"""
        return next(a for a in (10, 12, 14, 16, 18, 21, 23) if board.is_legal(a))

    def black_only(board):
        """执黑时很强，执白时很弱。"""
        return strong(board) if board.current_player == BLACK else weak(board)

    def any_move(board):
        return int(board.legal_actions()[0])

    opening = GomokuBoard(5, 4)
    opening.play(24)
    opening.play(20)
    before = opening.stones.copy()

    out = play_pair(strong, weak, opening)
    expect(isinstance(out, tuple) and len(out) == 2, "应该返回 (A 执黑的得分, A 执白的得分)")
    expect(np.array_equal(opening.stones, before) and opening.move_count == 2,
           "opening 被改动了。两盘都要先 opening.copy()，在副本上下")
    colours = [c for c, _ in seen]
    expect(set(colours) == {BLACK, WHITE}, "A 应该两种颜色各执一盘")
    expect(colours[0] == BLACK, "第一盘应该是 A 执黑")
    expect(seen[0][1] == before.tobytes(), "第一盘应该从 opening 这个局面开始")
    expect(out == (1.0, 1.0), f"A 两盘都赢，应该返回 (1.0, 1.0)，你返回 {out}。"
                              "game_result 返回的是颜色，要看这一盘 A 执什么颜色")
    out = play_pair(weak, strong, opening)
    expect(out == (0.0, 0.0), f"A 两盘都输，应该返回 (0.0, 0.0)，你返回 {out}")
    out = play_pair(black_only, black_only, opening)
    expect(out == (1.0, 0.0), f"两边都是执黑必赢，应该返回 (1.0, 0.0)，你返回 {out}。检查两个得分的顺序")
    out = play_pair(any_move, any_move, GomokuBoard(3, 4))
    expect(out == (0.5, 0.5), f"两盘都是平局，应该返回 (0.5, 0.5)，你返回 {out}")

# ---------------------------------------------------------------- TODO 2
def check_standard_error():
    for wins, n in ((16, 32), (90, 100), (300, 400)):
        out = standard_error([1.0] * wins + [0.0] * (n - wins))
        right = (wins / n * (1 - wins / n) / n) ** 0.5
        expect(np.isscalar(out) or np.ndim(out) == 0, "应该返回一个数")
        expect(abs(out - right) < 0.03 * right, f"{n} 盘赢 {wins} 盘，标准误差应该约是 {right:.4f}，你的是 {float(out):.4f}")
    expect(standard_error([1.0] * 10) == 0, "10 盘全赢时，所有得分都一样，标准误差应该是 0")


# ---------------------------------------------------------------- TODO 3
def check_top_moves():
    board = GomokuBoard(5, 4)
    root = run_search(board, make_rollout_evaluator(0), 300)
    visits = {int(a): c.visits for a, c in root.children.items()}
    out = top_moves(root, 4)
    expect(isinstance(out, list) and len(out) == 4 and all(len(m) == 3 for m in out),
           "k=4 时应该返回 4 项，每项是 (action, 比例, q)")
    actions = [int(a) for a, _, _ in out]
    expect(len(set(actions)) == 4 and [visits[a] for a in actions] == sorted(visits.values(), reverse=True)[:4],
           f"应该按搜索次数从多到少排。你给的几步搜索次数是 {[visits[a] for a in actions]}，"
           f"最多的几个是 {sorted(visits.values(), reverse=True)[:4]}")
    total = sum(visits.values())
    for action, share, q in out:
        expect(abs(share - visits[int(action)] / total) < 1e-9,
               f"action {int(action)} 搜索了 {visits[int(action)]} 次，所有孩子一共 {total} 次，"
               f"比例应该是 {visits[int(action)] / total:.4f}，你的是 {share:.4f}。分母是孩子们的次数之和，不是 root.visits")
        expect(abs(q - root.children[action].q) < 1e-9, "第三项应该是这个孩子的平均价值 q，不用取反")
    expect(len(top_moves(root, 100)) == len(visits), "k 比孩子还多时，有几个就返回几个")


CHECKS = [
    ("TODO 1  play_pair", check_play_pair),
    ("TODO 2  standard_error", check_standard_error),
    ("TODO 3  top_moves", check_top_moves),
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
            print(f"✓ {name}", flush=True)
    print(f"\n通过 {passed}/{len(CHECKS)}")
    if passed == len(CHECKS):
        print("可以比赛了：运行 arena.py。想自己和它下，就运行 play_net.py。")


if __name__ == "__main__":
    main()
