"""第 2 课自测。直接运行这个文件，不需要改它。

TODO 1、2、3 单独检查。TODO 4 会用到前三个，所以请最后写。
"""
import math
import sys
import time
import traceback

import numpy as np

from gomoku_board import BLACK, WHITE, GomokuBoard
from search import Node, backup, best_action, make_rollout_evaluator, rollout, run_search

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class CheckFailed(Exception):
    pass


def expect(condition, message, board=None):
    if not condition:
        if board is not None:
            message += "\n当时的棋盘（X 黑，O 白）：\n" + str(board)
        raise CheckFailed(message)


def make(rows, to_move, last, n_in_row=5):
    """用文字摆出一个局面。last 是上一步的 (row, col)。"""
    size = len(rows)
    b = GomokuBoard(size, n_in_row)
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            b.stones[r, c] = {"X": BLACK, "O": WHITE, ".": 0}[ch]
    b.move_count = int(np.count_nonzero(b.stones))
    b.last_action = last[0] * size + last[1]
    b.current_player = to_move
    # 黑先，所以轮到黑棋时双方子数相同，轮到白棋时黑棋多一颗
    assert int(b.stones.sum()) == (0 if to_move == BLACK else 1), "自测本身的局面不合理，请告诉 Claude"
    return b


def snapshot(b):
    return b.stones.tobytes(), b.current_player, b.last_action, b.move_count


# ---------------------------------------------------------------- TODO 1
def check_rollout():
    rng = np.random.default_rng(0)

    def run(b):
        """在 b 上调用 rollout，并确认 b 没有被改动。"""
        original = b.copy()
        got = rollout(b, rng)
        expect(snapshot(b) == snapshot(original),
               f"rollout 改动了传进来的棋盘。先 copy() 一份，在复制品上下。\n被改动后变成：\n{b}\n", original)
        return got

    for b, winner in (
        (make(["XXXX", "OOO.", "....", "...."], WHITE, (0, 3), 4), "黑"),
        (make(["OOOO", "XXX.", "X...", "...."], BLACK, (0, 3), 4), "白"),
    ):
        got = run(b)
        expect(got == -1, f"{winner}棋已经赢了，接下来轮到走的人是输家，应该返回 -1，你返回 {got}", b)

    for b, me in (
        (make(["XX.", "OOX", "OXO"], BLACK, (2, 2), 3), "黑"),
        (make(["OOO.", "XXOX", "XOXX", "OXXO"], WHITE, (2, 3), 4), "白"),
    ):
        got = run(b)
        expect(got == 1,
               f"连成 {b.n_in_row} 个就赢。轮到{me}棋走，只剩一格，走上去就赢，应该返回 +1，你返回 {got}。"
               "注意 play() 之后 current_player 会换成对手", b)

    b = make(["XO.", "XOO", "OXX"], BLACK, (1, 2), 3)
    got = run(b)
    expect(got == 0, f"连成 3 个就赢。只剩一格，走完是平局，应该返回 0，你返回 {got}", b)

    for b, me in (
        (make([".OOO", "XXXO", "XOXO", "OXX."], BLACK, (0, 3), 4), "黑"),
        (make(["XX.", "OXO", "XO."], WHITE, (1, 1), 3), "白"),
    ):
        got = {run(b) for _ in range(20)}
        expect(got == {-1.0},
               f"连成 {b.n_in_row} 个就赢。轮到{me}棋走，剩下两格，堵住一个，对手走另一个就赢，"
               f"应该总是返回 -1，你返回过 {got}。赢家要和【开始模拟时】的 current_player 比较", b)

    b = GomokuBoard()
    results = [run(b) for _ in range(200)]
    expect(1 in results and -1 in results,
           f"从空棋盘随机下 200 局，应该有赢有输，你的结果只有 {set(results)}。旧代码 mcts_pure.py 就是这样错的")


# ---------------------------------------------------------------- TODO 2
def check_select_child():
    def parent(children, visits):
        p = Node(1.0)
        p.visits = visits
        for action, (prior, n, q) in children.items():
            child = Node(prior)
            child.visits, child.value_sum = n, q * n
            p.children[action] = child
        return p

    p = parent({3: (0.5, 10, 0.1), 7: (0.5, 10, 0.6)}, 21)
    out = p.select_child(1.0)
    expect(isinstance(out, tuple) and len(out) == 2 and out[1] is p.children.get(out[0]),
           f"应该返回 (action, child) 两个值，你返回了 {out!r}")
    expect(out[0] == 7, "先验和次数都一样时，应该选 Q 更高的")
    expect(parent({3: (0.2, 5, 0.0), 7: (0.6, 5, 0.0)}, 11).select_child(1.0)[0] == 7,
           "Q 和次数都一样时，应该选先验更高的")
    expect(parent({3: (0.5, 50, 0.1), 7: (0.5, 1, 0.0)}, 52).select_child(2.0)[0] == 7,
           "很少搜索过的孩子应该得到机会，检查 (1 + child.visits) 那一项")

    rng = np.random.default_rng(0)
    for _ in range(200):
        kids = {a: (rng.random(), int(rng.integers(0, 30)), rng.uniform(-1, 1)) for a in range(6)}
        total = 1 + sum(k[1] for k in kids.values())
        c = rng.uniform(0.5, 5)
        score = {a: (q if n else 0) + c * prior * math.sqrt(total) / (1 + n) for a, (prior, n, q) in kids.items()}
        expect(parent(kids, total).select_child(c)[0] == max(score, key=score.get),
               "随机数据下选出的孩子和公式不一致。根号里是父节点 self.visits，分母里是 child.visits")


# ---------------------------------------------------------------- TODO 3
def check_backup():
    path = [Node(1.0) for _ in range(4)]
    backup(path, 1.0)
    expect(all(n.visits == 1 for n in path), "路径上的每个节点，visits 都应该加 1")
    got = [n.value_sum for n in path]
    expect(got[-1] != 1,
           "叶子的 value_sum 应该是 -1。value=+1 是说“接下来轮到走的人必胜”，"
           "那么走出这一步的人就是必败。这正是旧代码 mcts.py 第 126 行的错误")
    expect(got == [1, -1, 1, -1], f"从根到叶子应该是 [1, -1, 1, -1]，你的是 {got}。每往上一层，视角换一次")
    backup(path[:2], 0.5)
    got = [(n.visits, n.value_sum) for n in path]
    expect(got == [(2, 1.5), (2, -1.5), (1, 1), (1, -1)],
           f"第二次回传后，(visits, value_sum) 应该是 [(2, 1.5), (2, -1.5), (1, 1), (1, -1)]，你的是 {got}。"
           "要累加，不要覆盖")


# ---------------------------------------------------------------- TODO 4
def know_nothing(board):
    """什么都不懂的 evaluate：只能靠搜索自己走到终局。结果没有随机性，适合找错。"""
    legal = board.legal_actions()
    priors = np.zeros(board.size ** 2)
    priors[legal] = 1 / len(legal)
    return priors, 0.0


def check_run_search():
    empty = GomokuBoard(4, 4)
    before = snapshot(empty)
    root = run_search(empty, know_nothing, 100)
    expect(isinstance(root, Node), "应该返回根节点")
    expect(snapshot(empty) == before, "run_search 改动了传进来的棋盘。每次模拟都要重新 copy()")
    expect(root.visits == 100, f"搜索 100 次，根节点的 visits 应该是 100，你的是 {root.visits}")
    total = sum(c.visits for c in root.children.values())
    expect(total == 99, f"第一次模拟只扩展了根，所以孩子的 visits 加起来应该是 99，你的是 {total}")
    expect(set(root.children) == set(range(16)), "空的 4×4 棋盘，根应该有 16 个孩子，对应 16 个合法位置")

    seen = []

    def spy(board):
        seen.append(board.game_result()[0])
        return know_nothing(board)

    for b in (
        make(["XXX..", "OO...", ".....", "..O..", "....."], BLACK, (3, 2), 4),
        make(["OOO..", "XX...", ".....", "..X.X", "....."], WHITE, (3, 2), 4),
    ):
        root = run_search(b, spy, 300)
        share = root.children[3].visits / root.visits
        expect(best_action(root) == 3 and share > 0.5,
               f"走 (0,3) 立刻获胜，应该把大部分搜索都放在这里，你只放了 {share:.0%}。"
               "检查终局时的 value：轮到走的人是输家，应该是 -1", b)
        expect(root.children[3].q == 1, f"必胜的一步，Q 应该正好是 1，你的是 {root.children[3].q}", b)
        expect(not root.children[3].children, "棋局已经结束的节点不应该再扩展", b)
    expect(not any(seen), "棋局已经结束的局面不需要调用 evaluate，直接算 value")

    for b in (
        make(["OXXX.", "O....", ".....", ".....", "....."], WHITE, (0, 3), 4),
        make(["XOOO.", "XX...", ".....", ".....", "....."], BLACK, (0, 3), 4),
    ):
        root = run_search(b, know_nothing, 3000)
        expect(best_action(root) == 4, f"对手下一步走 (0,4) 就赢，必须堵住，你选了 {divmod(best_action(root), 5)}", b)


def check_strength():
    """真正用随机模拟下 9×9 五子棋。"""
    print("   实战检查大约需要十几秒……", flush=True)
    rows = ["O........", ".........", ".........", ".........", "OXXXX....",
            ".........", ".........", ".........", "........O"]
    win = make(rows[:7] + ["O........"] + rows[8:], BLACK, (7, 0))
    root = run_search(win, make_rollout_evaluator(0), 1500)
    expect(best_action(root) == 41, f"走 (4,5) 就能连成五子，你选了 {divmod(best_action(root), 9)}", win)
    block = make(rows, WHITE, (4, 4))
    picks = [best_action(run_search(block, make_rollout_evaluator(s), 6000)) for s in range(5)]
    expect(picks.count(41) >= 3, f"必须堵 (4,5)，搜索了 5 次，你分别选了 {[divmod(a, 9) for a in picks]}", block)

    rng = np.random.default_rng(0)
    evaluate = make_rollout_evaluator(1)
    wins, sims, start = 0, 0, time.perf_counter()
    for game in range(6):
        me = BLACK if game % 2 == 0 else WHITE
        b = GomokuBoard()
        while not b.game_result()[0]:
            if b.current_player == me:
                b.play(best_action(run_search(b, evaluate, 200)))
                sims += 200
            else:
                b.play(int(rng.choice(b.legal_actions())))
        wins += b.game_result()[1] == me
    speed = sims / (time.perf_counter() - start)
    print(f"   对随机对手：黑白各 3 局，一共赢了 {wins}/6 局。速度：每秒 {speed:.0f} 次模拟")
    expect(wins >= 5, "对随机乱下的对手应该几乎全赢")


CHECKS = [
    ("TODO 1  rollout", check_rollout),
    ("TODO 2  select_child", check_select_child),
    ("TODO 3  backup", check_backup),
    ("TODO 4  run_search", check_run_search),
    ("实战  9×9 五子棋", check_strength),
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
        print("第 2 课完成！运行 play_human.py，和你自己写的 AI 下一盘，然后回来告诉 Claude。")


if __name__ == "__main__":
    main()
