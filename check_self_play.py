"""第 4 课自测。直接运行这个文件，不需要改它。

TODO 1、2、3、5 单独检查。TODO 4 会用到前三个。
"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import self_play
from gomoku_board import GomokuBoard
from search import Node
from self_play import augment, choose_action, play_game, visit_policy, with_root_noise

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class CheckFailed(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise CheckFailed(message)


def know_nothing(board):
    """什么都不懂的 evaluate：先验平均，价值 0。"""
    legal = board.legal_actions()
    priors = np.zeros(board.size ** 2)
    priors[legal] = 1 / len(legal)
    return priors, 0.0


# ---------------------------------------------------------------- TODO 1
def check_noise():
    b = GomokuBoard()
    for action in (40, 41, 31, 50):
        b.play(action)
    taken = [40, 41, 31, 50]
    plain, _ = know_nothing(b)

    def evaluate(board):
        return know_nothing(board)[0], 0.25

    noisy = with_root_noise(evaluate, np.random.default_rng(0))
    expect(callable(noisy), "with_root_noise 应该返回一个函数，用法和 evaluate 一样")
    out = noisy(b)
    expect(isinstance(out, tuple) and len(out) == 2, "新的 evaluate 也要返回 (priors, value) 两个值")
    first, value = out
    expect(value == 0.25, "噪声只加在先验上，value 要原样返回")
    expect(not np.allclose(first, plain), "第一次调用时，先验应该掺进噪声，你的没有变化")
    expect(not np.any(first[taken]), "已经有子的位置不能分到噪声，概率必须还是 0")
    expect(abs(first.sum() - 1) < 1e-6, f"掺完噪声，概率加起来还应该是 1，你的是 {first.sum():.4f}")
    expect(np.all(first >= 0.75 * plain - 1e-9), "原先验要保留 1 - fraction 的份量")
    for _ in range(3):
        expect(np.allclose(noisy(b)[0], plain),
               "第二次以后的调用应该原样返回。旧代码每个节点都加噪声，搜索到处受干扰")

    same = with_root_noise(evaluate, np.random.default_rng(0), fraction=0.0)(b)[0]
    expect(np.allclose(same, plain), "fraction=0 时应该和原来一样，检查 fraction 有没有用对")
    spiky = with_root_noise(evaluate, np.random.default_rng(0), alpha=0.05, fraction=1.0)(b)[0]
    smooth = with_root_noise(evaluate, np.random.default_rng(0), alpha=100.0, fraction=1.0)(b)[0]
    expect(smooth.max() < 0.03 < 0.1 < spiky.max(), "dirichlet 的参数应该全是 alpha：alpha 小噪声集中，alpha 大噪声平均")


# ---------------------------------------------------------------- TODO 2
def check_visit_policy():
    root = Node(1.0)
    root.visits = 11
    for action, n in {3: 6, 10: 4, 80: 0}.items():
        root.children[action] = Node(0.3)
        root.children[action].visits = n
    pi = visit_policy(root, 9)
    expect(isinstance(pi, np.ndarray) and pi.shape == (81,), "应该返回长度 81 的 numpy 数组")
    expect(abs(pi.sum() - 1) < 1e-6,
           f"比例加起来应该是 1，你的是 {pi.sum():.4f}。要除以孩子们的 visits 之和，它比 root.visits 少 1")
    expect(abs(pi[3] - 0.6) < 1e-6 and abs(pi[10] - 0.4) < 1e-6 and pi[80] == 0,
           "搜索次数是 6 和 4，比例应该是 0.6 和 0.4，并且放在对应 action 的位置上")


# ---------------------------------------------------------------- TODO 3
def check_choose_action():
    rng = np.random.default_rng(0)
    pi = np.zeros(81, dtype=np.float32)
    pi[[5, 40, 77]] = 0.6, 0.3, 0.1
    late = [choose_action(pi, 8, rng) for _ in range(50)]
    expect(set(late) == {5}, "move_count=8 时，前 8 步（第 0 到 7 步）已经过去，应该总是选最大的")
    early = [choose_action(pi, 7, rng) for _ in range(3000)]
    expect(set(early) <= {5, 40, 77}, "不能选到概率为 0 的位置")
    share = [early.count(a) / 3000 for a in (5, 40, 77)]
    expect(np.allclose(share, [0.6, 0.3, 0.1], atol=0.05),
           f"前 8 步应该按 0.6、0.3、0.1 的概率随机选，你选出来的比例是 {[round(s, 2) for s in share]}")


# ---------------------------------------------------------------- TODO 4
def check_play_game():
    wrapped = []
    original = self_play.with_root_noise

    def counting(*args, **kwargs):
        wrapped.append(1)
        return original(*args, **kwargs)

    counts = []
    original_choose = self_play.choose_action

    def recording(pi, move_count, *args, **kwargs):
        counts.append(move_count)
        return original_choose(pi, move_count, *args, **kwargs)

    self_play.with_root_noise, self_play.choose_action = counting, recording
    try:
        games = [play_game(know_nothing, 80, np.random.default_rng(s), size=5, n_in_row=4) for s in range(6)]
    finally:
        self_play.with_root_noise, self_play.choose_action = original, original_choose
    total = sum(len(g) for g in games)
    expect(not any(g and isinstance(g[0], list) for g in games) and (not counts or total != 8 * len(counts)),
           "这里每一步只放一条 (planes, pi, z)，不要在 play_game 里调用 augment。"
           "变成 8 条是第 5 课放进经验池时才做的")
    expect(all(isinstance(g, list) and g and len(g[0]) == 3 for g in games), "应该返回 [(planes, pi, z), ...]")
    expect(len(wrapped) == total,
           f"6 盘棋一共 {total} 步，with_root_noise 应该调用 {total} 次，你调用了 {len(wrapped)} 次。"
           "它只对第一次评估有效，所以每一步搜索前都要重新包一次")

    for g in games:
        first = g[0][0]
        expect(first.shape == (3, 5, 5) and not first.any(),
               "第一条数据应该是空棋盘。要在落子【之前】保存 get_planes()")
        for i, (planes, pi, z) in enumerate(g):
            stones = planes[0] + planes[1]
            expect(int(stones.sum()) == i, f"第 {i} 条数据的棋盘上应该有 {i} 颗子，你的有 {int(stones.sum())} 颗")
            expect(abs(pi.sum() - 1) < 1e-5 and not np.any(pi.reshape(5, 5)[stones > 0]),
                   "pi 加起来应该是 1，并且有子的位置是 0。每条数据的 planes 和 pi 必须来自同一个局面")
            expect(z in (-1, 0, 1), f"z 只能是 1、-1 或 0，你的是 {z!r}")
            if i + 1 < len(g):
                expect(z == -g[i + 1][2], "相邻两步是不同的人走的，z 的正负号应该相反（平局都是 0）")
        expect(g[-1][2] in (0, 1), "最后一步是赢家走的，所以最后一条数据的 z 应该是 +1，你的是 -1。"
                                   "z 的视角是【走这一步时】的 current_player，要在落子之前记下来")
    expect(any(g[-1][2] == 1 for g in games), "6 盘棋没有一盘分出胜负，检查 z 的计算")
    expect(len({b"".join(p.tobytes() for p, _, _ in g) for g in games}) > 1,
           "用不同的随机数下的 6 盘棋完全一样，检查 choose_action 有没有用上 rng 和 move_count")

    want = [i for g in games for i in range(len(g))]
    expect(counts == want, f"choose_action 的 move_count 应该是落子前棋盘上的子数，第一步是 0。"
                           f"你第一盘传的是 {counts[:len(games[0])]}。直接用 board.move_count 最稳")

    draw = play_game(know_nothing, 20, np.random.default_rng(0), size=3, n_in_row=4)
    expect(len(draw) == 9 and all(z == 0 for _, _, z in draw), "3×3 棋盘不可能连成 4 个，应该下满 9 步，z 全是 0")


# ---------------------------------------------------------------- TODO 5
def check_augment():
    rng = np.random.default_rng(0)
    planes = rng.random((3, 9, 9)).astype(np.float32)
    pi = planes[0].reshape(-1).copy()           # 让 pi 和第 0 层一模一样，变换后也必须一模一样
    out = augment(planes, pi)
    expect(len(out) == 8, f"应该返回 8 条，你返回了 {len(out)} 条")
    expect(all(p.shape == (3, 9, 9) and q.shape == (81,) for p, q in out), "每条的形状应该还是 (3, 9, 9) 和 (81,)")
    expect(all(np.array_equal(p[0].reshape(-1), q) for p, q in out),
           "planes 和 pi 的变换不一致。这会让网络学到“好棋在别的位置”，而且程序不会报错")
    expect(len({p.tobytes() for p, _ in out}) == 8,
           "8 条里有重复的。旧代码也漏了一种：不旋转、只翻转")

    def canonical(layer):
        return {np.rot90(m, k).tobytes() for m in (layer, np.fliplr(layer)) for k in range(4)}

    expect(all(p[i].tobytes() in canonical(planes[i]) for p, _ in out for i in range(3)),
           "变换应该作用在后两维（棋盘的行和列）。np.rot90 要写 axes=(1, 2)")
    expect(all(np.array_equal(np.stack([p[1], p[2]]), t) for (p, _), t in
               zip(out, [_same_move(planes, p) for p, _ in out])), "三层必须做同一种变换")


def _same_move(planes, moved):
    """找出第 0 层做了哪种变换，返回第 1、2 层做同样变换的结果。"""
    for flip in (False, True):
        for k in range(4):
            change = [np.rot90(np.fliplr(m) if flip else m, k) for m in planes]
            if np.array_equal(change[0], moved[0]):
                return np.stack(change[1:])
    return None


def show_real_game():
    """用真正的网络下一盘 9×9，看看你的电脑有多快。"""
    import torch
    from policy_value_net import PolicyValueNet, load_net, make_net_evaluator

    torch.set_num_threads(1)
    path = Path(__file__).with_name("taught_net.pt")
    net = load_net(path) if path.exists() else PolicyValueNet()
    start = time.perf_counter()
    game = play_game(make_net_evaluator(net), 100, np.random.default_rng())
    seconds = time.perf_counter() - start
    name = {1: "赢", 0: "平", -1: "输"}[int(game[0][2])]
    print(f"   每步搜索 100 次，下了 {len(game)} 步，黑棋{name}，用时 {seconds:.1f} 秒，"
          f"得到 {len(game)} 条数据，增强后 {8 * len(game)} 条")


CHECKS = [
    ("TODO 1  with_root_noise", check_noise),
    ("TODO 2  visit_policy", check_visit_policy),
    ("TODO 3  choose_action", check_choose_action),
    ("TODO 4  play_game", check_play_game),
    ("TODO 5  augment", check_augment),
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
        print("用真正的网络自我对弈一盘：", flush=True)
        show_real_game()
        print("第 4 课完成！把上面这一行的用时告诉 Claude，第 5 课要用它来安排训练。")


if __name__ == "__main__":
    main()
