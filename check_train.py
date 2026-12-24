"""第 5 课自测。直接运行这个文件，不需要改它。"""
import inspect
import sys
import traceback

import numpy as np
import torch

import self_play
import train
from gomoku_board import BLACK, WHITE, GomokuBoard
from policy_value_net import PolicyValueNet, make_optimizer
from train import ReplayBuffer, play_match, train_on_buffer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class CheckFailed(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise CheckFailed(message)


def fake_game(rng, n):
    """造一盘假棋：pi 和第 0 层一样，z 等于第 1 层每一格的值。这样抽出来以后还能核对有没有配错。"""
    game = []
    for _ in range(n):
        planes = np.zeros((3, 9, 9), dtype=np.float32)
        planes[0] = rng.random((9, 9))
        planes[0] /= planes[0].sum()
        z = float(rng.choice([-1.0, 0.0, 1.0]))
        planes[1] = z
        game.append((planes, planes[0].reshape(-1).copy(), z))
    return game


# ---------------------------------------------------------------- 准备
def check_c_puct():
    used = []
    original = self_play.run_search

    def recording(board, evaluate, *args, **kwargs):
        bound = inspect.signature(original).bind(board, evaluate, *args, **kwargs)
        bound.apply_defaults()
        used.append(bound.arguments["c_puct"])
        return original(board, evaluate, *args, **kwargs)

    self_play.run_search = recording
    try:
        for c_puct in (2.5, 1.25):
            used.clear()
            try:
                self_play.play_game(lambda b: (np.full(9, 1 / 9), 0.0), 12, np.random.default_rng(0), 3, 3, c_puct=c_puct)
            except TypeError as e:
                if "c_puct" in str(e):
                    raise CheckFailed("self_play.py 的 play_game 还没有 c_puct 参数，见讲义开头") from None
                raise
            expect(set(used) == {c_puct}, f"play_game(..., c_puct={c_puct}) 里，run_search 实际用的 c_puct 是 {set(used)}。"
                                          "加了参数以后，还要把它传给 run_search")
    finally:
        self_play.run_search = original


# ---------------------------------------------------------------- TODO 1
def check_add_game():
    rng = np.random.default_rng(0)
    buffer = ReplayBuffer(100)
    buffer.add_game(fake_game(rng, 5))
    expect(len(buffer) == 40, f"5 条数据，每条增强成 8 条，应该有 40 条，你的有 {len(buffer)} 条")
    buffer.add_game(fake_game(rng, 10))
    expect(len(buffer) == 100, f"容量是 100，放进 120 条后应该只留最近的 100 条，你的有 {len(buffer)} 条。"
                               "往 self.data 里添加，不要给它重新赋值，否则容量限制就没了")


# ---------------------------------------------------------------- TODO 2
def check_sample():
    rng = np.random.default_rng(0)
    buffer = ReplayBuffer(1000)
    buffer.add_game(fake_game(rng, 20))
    out = buffer.sample(64, rng)
    expect(isinstance(out, tuple) and len(out) == 3, "应该返回 (planes, pi, z) 三个张量")
    expect(all(torch.is_tensor(t) for t in out), "三个都应该是 torch 张量，可以先 np.stack 再 torch.from_numpy")
    planes, pi, z = out
    shapes = [tuple(t.shape) for t in out]
    expect(shapes == [(64, 3, 9, 9), (64, 81), (64,)], f"形状应该是 (64, 3, 9, 9)、(64, 81)、(64,)，你的是 {shapes}")
    expect(all(t.dtype == torch.float32 for t in out), f"都应该是 float32，你的是 {[t.dtype for t in out]}")
    expect(torch.equal(planes[:, 0].reshape(64, 81), pi), "planes 和 pi 没有配对。三样东西要用同一组随机下标")
    expect(torch.equal(planes[:, 1, 0, 0], z), "planes 和 z 没有配对。三样东西要用同一组随机下标")
    expect(len({p.numpy().tobytes() for p in pi}) > 30, "抽出来的数据重复太多，应该从整个经验池里随机抽")
    again = buffer.sample(64, rng)
    expect(not torch.equal(again[1], pi), "两次抽到的完全一样，检查有没有用上 rng")
    expect(buffer.sample(500, rng)[0].shape[0] == 500, "池里只有 160 条时，抽 500 条也应该可以（允许重复）")


# ---------------------------------------------------------------- TODO 3
def check_train_on_buffer():
    rng = np.random.default_rng(0)
    buffer = ReplayBuffer(1000)
    buffer.add_game(fake_game(rng, 20))
    seen = []

    def fake_step(net, optimizer, planes, pi, z):
        seen.append(pi.numpy().tobytes())
        return float(len(seen)), 10.0 * len(seen)

    original, train.train_step = train.train_step, fake_step
    try:
        out = train_on_buffer(None, None, buffer, 4, 32, rng)
    finally:
        train.train_step = original
    expect(len(seen) == 4, f"n_steps=4，train_step 应该调用 4 次，你调用了 {len(seen)} 次")
    expect(len(set(seen)) == 4, "每一步都要重新抽一批，不能反复用同一批")
    expect(out is not None and len(out) == 2 and np.allclose(out, (2.5, 25.0)),
           f"4 步的损失是 1、2、3、4 和 10、20、30、40，平均应该是 (2.5, 25.0)，你返回 {out!r}")

    torch.set_num_threads(1)          # 网络很小，一个线程反而更快
    torch.manual_seed(0)
    net = PolicyValueNet(channels=16, n_blocks=1)
    optimizer = make_optimizer(net)
    first = train_on_buffer(net, optimizer, buffer, 5, 64, rng)
    for _ in range(3):
        last = train_on_buffer(net, optimizer, buffer, 20, 64, rng)
    expect(last[1] < first[1], f"训练之后价值损失应该下降，你的从 {first[1]:.3f} 变成 {last[1]:.3f}")


# ---------------------------------------------------------------- TODO 4
def check_play_match():
    colours, openings = [], []

    def fixed_opening(rng):
        openings.append(1)
        b = GomokuBoard(5, 4)
        b.play(24)
        b.play(20)
        return b

    def strong(board):
        """专心在第 0 行（不行就第 1 行）连四个。"""
        colours.append(board.current_player)
        return next(a for a in (0, 1, 2, 3, 5, 6, 7, 8) if board.is_legal(a))

    def weak(board):
        """专门下在连不起来的地方。"""
        return next(a for a in (10, 12, 14, 16, 18, 21, 23) if board.is_legal(a))

    def no_line(rng):
        openings.append(1)
        return GomokuBoard(3, 4)

    def any_move(board):
        return int(board.legal_actions()[0])

    rng = np.random.default_rng(0)
    original = train.random_opening
    try:
        train.random_opening = fixed_opening
        score = play_match(strong, weak, 4, rng)
        expect(len(openings) == 4, f"4 盘棋应该调用 4 次 random_opening，你调用了 {len(openings)} 次")
        starts = colours[::4]
        expect(set(colours) == {BLACK, WHITE}, "A 应该黑白轮流执，你的 A 一直执同一种颜色")
        expect(starts == [BLACK, WHITE, BLACK, WHITE], "第 0、2 盘 A 执黑，第 1、3 盘 A 执白")
        expect(score == 1.0, f"A 每盘都赢，得分应该是 1.0，你的是 {score}。"
                             "game_result 返回的是颜色，要看这一盘 A 执什么颜色")
        score = play_match(weak, strong, 4, rng)
        expect(score == 0.0, f"A 每盘都输，得分应该是 0.0，你的是 {score}")
        train.random_opening = no_line
        score = play_match(any_move, any_move, 4, rng)
        expect(score == 0.5, f"全部平局，得分应该是 0.5，你的是 {score}")
    finally:
        train.random_opening = original


CHECKS = [
    ("准备    play_game 的 c_puct", check_c_puct),
    ("TODO 1  add_game", check_add_game),
    ("TODO 2  sample", check_sample),
    ("TODO 3  train_on_buffer", check_train_on_buffer),
    ("TODO 4  play_match", check_play_match),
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
        print("第 5 课的零件都对了！现在可以运行 train.py，开始真正的训练。")


if __name__ == "__main__":
    main()
