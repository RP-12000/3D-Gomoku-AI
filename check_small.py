"""第 8 课自测。直接运行这个文件，不需要改它。

TODO 1、3、4 单独检查。TODO 2 会用到 1。
"""
import sys
import time
import traceback

import numpy as np
import torch

import self_play_vcf
import train_small
from gomoku_board import BLACK, WHITE, GomokuBoard
from policy_value_net import make_net_evaluator
from self_play_vcf import play_game_vcf
from small_net import SmallNet, count_parameters, global_pool
from vcf import Position, find_vcf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class CheckFailed(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise CheckFailed(message)


def close(a, b) -> bool:
    return a.shape == b.shape and torch.allclose(a, b, atol=1e-5)


# ---------------------------------------------------------------- TODO 1
def check_pool():
    x = torch.tensor([[[[1.0, 2, 3], [4, 5, 9]], [[-6, -5, -4], [-3, -2, -4]]]])      # 1 个局面，2 个通道，2×3 的棋盘
    out = global_pool(x)
    expect(torch.is_tensor(out), f"应该返回一个张量，你返回了 {type(out)}")
    expect(out.shape == (1, 4), f"输入 (1, 2, 2, 3)，应该返回 (1, 4)，你的形状是 {tuple(out.shape)}。"
                                "要在 dim=(2, 3) 上缩掉整张棋盘，再把两份结果在 dim=1 上接起来")
    want = [4.0, -4.0, 9.0, -2.0]
    got = [round(v, 3) for v in out[0].tolist()]
    expect(got != want[2:] + want[:2], "顺序反了：前 C 个是平均值，后 C 个是最大值")
    expect(got == want, f"两个通道的平均值是 4 和 -4，最大值是 9 和 -2，应该返回 {want}，你返回了 {got}")
    x = torch.rand(5, 16, 9, 9)
    out = global_pool(x)
    expect(out.shape == (5, 32), f"输入 (5, 16, 9, 9)，应该返回 (5, 32)，你的形状是 {tuple(out.shape)}")
    expect(close(out[3:4], global_pool(x[3:4])), "每个局面要各算各的，不能混在一起")


# ---------------------------------------------------------------- TODO 2
def check_forward():
    torch.manual_seed(0)
    net = SmallNet().eval()
    with torch.no_grad():
        net.value_fc2.bias.fill_(1.0)                     # 让价值离 0 远一点，才看得出有没有 tanh
    given, made, times = {}, {}, {}

    def remember(name):
        def hook(_, inputs, output):
            given[name], made[name] = inputs[0].detach(), output.detach()
            times[name] = times.get(name, 0) + 1
        return hook

    for name, layer in net.named_children():
        layer.register_forward_hook(remember(name))
    x = torch.rand(5, 3, 9, 9)
    with torch.no_grad():
        out = net(x)
    expect(isinstance(out, tuple) and len(out) == 2, f"forward 应该返回 (log_p, v) 两个值，你返回了 {type(out)}")
    log_p, v = out
    names = [name for name, _ in net.named_children()]
    missing = [name for name in names if name not in times]
    expect(not missing, f"这些层没有用到：{missing}")
    twice = [name for name in names if times[name] > 1]
    expect(not twice, f"这些层用了不止一次：{twice}")

    expect(close(given["blocks"], made["stem"]), "blocks 的输入应该是 stem 的输出")
    for name in ("policy_conv", "value_conv"):
        expect(close(given[name], made["blocks"]), f"{name} 的输入应该是主干（blocks）的输出，两个头都从那里开始")

    # 策略头
    expect(given["policy_pool"].shape == (5, 64), f"policy_pool 的输入应该是 (5, 64)，你的是 {tuple(given['policy_pool'].shape)}")
    p = made["policy_conv"].clamp(min=0)
    expect(not close(given["policy_pool"], global_pool(made["policy_conv"])), "policy_conv 后面少了 relu")
    expect(close(given["policy_pool"], global_pool(p)), "policy_pool 的输入应该是 global_pool(p)，p 是 policy_conv 再 relu 的结果")
    mixed, g = given["policy_out"], made["policy_pool"][:, :, None, None]
    expect(mixed.shape == p.shape, f"policy_out 的输入应该是 {tuple(p.shape)}，你的是 {tuple(mixed.shape)}")
    expect(not close(mixed, p), "策略头没有用上 g：要把它加到 p 的每一格上")
    expect(not close(mixed, p + g), "p 加上 g 以后，少了 relu")
    expect(close(mixed, (p + g).clamp(min=0)), "policy_out 的输入不对，应该是 p 加上 g（每一格都加同样的 g），再 relu")
    expect(log_p.shape == (5, 81), f"5 个局面的 log_p 形状应该是 (5, 81)，你的是 {tuple(log_p.shape)}")
    expect(torch.allclose(log_p.exp().sum(dim=1), torch.ones(5), atol=1e-4),
           "每个局面的 exp(log_p) 加起来应该是 1。先展平，再 F.log_softmax(..., dim=1)")
    raw = made["policy_out"].flatten(1)
    expect(torch.allclose(log_p - log_p[:, :1], raw - raw[:, :1], atol=1e-4), "log_p 和 policy_out 的输出对不上")

    # 价值头
    expect(given["value_fc1"].shape == (5, 64), f"value_fc1 的输入应该是 (5, 64)，你的是 {tuple(given['value_fc1'].shape)}")
    expect(not close(given["value_fc1"], global_pool(made["value_conv"])), "value_conv 后面少了 relu")
    expect(close(given["value_fc1"], global_pool(made["value_conv"].clamp(min=0))),
           "value_fc1 的输入应该是 global_pool 的结果，它的输入是 value_conv 再 relu")
    expect(not close(given["value_fc2"], made["value_fc1"]), "value_fc1 和 value_fc2 之间少了 relu")
    expect(close(given["value_fc2"], made["value_fc1"].clamp(min=0)), "value_fc2 的输入应该是 value_fc1 再 relu")
    expect(v.shape == (5,), f"v 的形状应该是 (5,)，你的是 {tuple(v.shape)}。用 squeeze(1) 去掉最后一维")
    expect(not close(v, made["value_fc2"][:, 0]), "价值最后要经过 tanh，变成 -1 到 1 之间")
    expect(close(v, made["value_fc2"][:, 0].tanh()), "v 应该是 value_fc2 的输出再 tanh")

    for height, width in ((13, 13), (6, 8)):
        try:
            with torch.no_grad():
                log_p, v = net(torch.rand(2, 3, height, width))
        except RuntimeError as e:
            raise CheckFailed(f"换成 {height}×{width} 的棋盘就出错了：{e}。不要把 9 或 81 写死，展平用 flatten(1)")
        expect(log_p.shape == (2, height * width) and v.shape == (2,),
               f"{height}×{width} 的棋盘，log_p 应该是 (2, {height * width})，你的是 {tuple(log_p.shape)}。不要把 9 或 81 写死")


# ---------------------------------------------------------------- TODO 3
def play(actions) -> GomokuBoard:
    board = GomokuBoard()
    for action in actions:
        board.play(action)
    return board


def has_vcf(board) -> bool:
    return find_vcf(Position(board), board.current_player) is not None


def check_play_game():
    # 1. 一开始就有连续冲四
    four = [1, 40, 2, 60, 3, 70, 4, 5]                    # 黑棋第 0 行有四颗，右边被堵，只能走 (0, 0) 成五
    asked = []

    def know_nothing(board):
        asked.append(has_vcf(board))
        legal = board.legal_actions()
        priors = np.zeros(board.size ** 2, dtype=np.float32)
        priors[legal] = 1 / len(legal)
        return priors, 0.0

    out = play_game_vcf(know_nothing, 20, np.random.default_rng(0), board=play(four))
    expect(isinstance(out, list), f"应该返回一个列表，你返回了 {type(out)}")
    expect(not out, f"这个局面里黑棋走 (0, 0) 就赢，应该马上停，返回空列表 []，你返回了 {len(out)} 条数据。"
                    "判断有没有找到要写 is not None，因为 action 可能是 0。有连续冲四的局面也不放进数据")

    draw = play_game_vcf(know_nothing, 20, np.random.default_rng(0), board=GomokuBoard(size=3, n_in_row=4))
    expect(len(draw) == 9 and all(z == 0 for _, _, z in draw),
           "3×3 的棋盘不可能连成 4 个，应该下满 9 步，z 全是 0")

    # 2. 下很多盘，记下每一步，再逐条核对
    wrapped, searched, chosen = [], [], []
    originals = {name: getattr(self_play_vcf, name) for name in ("with_root_noise", "run_search", "choose_action")}

    def noise(*args, **kwargs):
        wrapped.append(1)
        return originals["with_root_noise"](*args, **kwargs)

    def search(board, evaluate, n_sims=1000, c_puct=5.0):
        searched.append((n_sims, c_puct))
        return originals["run_search"](board, evaluate, n_sims, c_puct)

    def choose(pi, move_count, *args, **kwargs):
        action = originals["choose_action"](pi, move_count, *args, **kwargs)
        chosen.append((int(move_count), int(action)))
        return action

    starts = [None] * 12
    games = []
    self_play_vcf.with_root_noise, self_play_vcf.run_search, self_play_vcf.choose_action = noise, search, choose
    try:
        for seed, board in enumerate(starts):
            chosen.clear()
            asked.clear()
            wrapped.clear()
            searched.clear()
            game = play_game_vcf(know_nothing, 60, np.random.default_rng(seed), 1.7, board)
            games.append((game, list(chosen), any(asked), len(wrapped), list(searched)))
    finally:
        for name, function in originals.items():
            setattr(self_play_vcf, name, function)

    expect(not all(g and m and int(g[0][0][:2].sum()) == m[0][0] + 1 for g, m, *_ in games),
           "数据里的棋子比选棋的时候多一颗。要在落子【之前】保存 get_planes()")
    ended_early = 0
    for game, moves, asked_vcf, n_wrapped, args in games:
        expect(game and all(len(item) == 3 for item in game), "应该返回 [(planes, pi, z), ...]，每一步一条")
        n = len(game)
        expect(len(moves) == n, f"这盘棋有 {n} 条数据，choose_action 却调用了 {len(moves)} 次。每一步记一条数据，走一步棋")
        expect(len(args) == n, f"这盘棋有 {n} 条数据，run_search 却调用了 {len(args)} 次")
        expect(all(a == (60, 1.7) for a in args), f"run_search 要用传进来的 n_sims 和 c_puct，应该是 (60, 1.7)，你传的是 {args[0]}")
        expect(n_wrapped == n, f"这盘棋搜索了 {n} 次，with_root_noise 调用了 {n_wrapped} 次。每一步搜索前都要重新包一次")
        first = int(game[0][0][:2].sum())
        for i, (planes, pi, z) in enumerate(game):
            stones = planes[0] + planes[1]
            expect(int(stones.sum()) == first + i, "每条数据应该比上一条多一颗子")
            expect(moves[i][0] == first + i, "choose_action 的 move_count 应该是 board.move_count，也就是落子前棋盘上的子数")
            expect(abs(pi.sum() - 1) < 1e-5 and not np.any(pi.reshape(9, 9)[stones > 0]),
                   "pi 加起来应该是 1，并且有子的位置是 0。每条数据的 planes 和 pi 必须来自同一个局面")
            if i:
                expect(z == -game[i - 1][2], "相邻两步是不同的人走的，z 的正负号应该相反")
        # 按记下来的每一步重新摆一遍
        planes = game[0][0]
        board = GomokuBoard()
        black_first = first % 2 == 0
        board.stones[(planes[0] if black_first else planes[1]) > 0] = BLACK
        board.stones[(planes[1] if black_first else planes[0]) > 0] = WHITE
        board.current_player, board.move_count = (BLACK if black_first else WHITE), first
        for i, (_, action) in enumerate(moves):
            expect(not has_vcf(board), f"第 {i} 条数据里，轮到的人已经有连续冲四了，应该在搜索之前就停下来")
            board.play(action)
        is_over, winner = board.game_result()
        if not is_over:
            expect(has_vcf(board), "这盘棋还没有分出胜负，轮到的人也没有连续冲四，却停下来了")
            winner = board.current_player
            ended_early += 1
        mover = BLACK if black_first else WHITE
        expect(game[0][2] == winner * mover,
               f"{'黑' if winner == BLACK else '白'}棋赢了这盘棋{'（轮到他走，而且他有连续冲四）' if not is_over else ''}，"
               f"第一条数据轮到{'黑' if mover == BLACK else '白'}棋走，z 应该是 {winner * mover:+d}，你的是 {game[0][2]:+.0f}")
        expect(not asked_vcf, "搜索时问了网络一个已经有连续冲四的局面。交给 run_search 的 evaluate 要先用 with_vcf 包一次")
    expect(ended_early, "12 盘棋没有一盘因为连续冲四提前结束")
    expect({int(g[0][0][:2].sum()) for g, *_ in games} == {0, 1, 2}, "没有给 board 时，要用 random_start(rng) 得到开局")
    expect(len({tuple(m) for _, m, *_ in games}) == len(games), "用不同的随机数下的棋不应该一样，检查有没有用上 rng")


# ---------------------------------------------------------------- TODO 4
def check_learning_rate():
    lr, start, end = train_small.learning_rate, train_small.LR_START, train_small.LR_END
    a, b = train_small.DECAY_FROM, train_small.DECAY_TO
    same = lambda x, y: isinstance(x, float) and abs(x / y - 1) < 1e-6
    for n in (1, a // 2, a):
        expect(same(lr(n), start), f"第 {n} 轮还没有开始降，学习率应该是 {start}，你的是 {lr(n)}")
    for n in (b, b + 1, 10 * b):
        expect(same(lr(n), end), f"第 {n} 轮已经降完了，学习率应该是 {end}，你的是 {lr(n)}")
    middle = (start * end) ** 0.5
    n = (a + b) // 2
    expect(not same(lr(n), (start + end) / 2), "你用的是每轮【减去】同样多。这里要的是每轮【乘上】同样的比例")
    expect(same(lr(n), middle), f"第 {n} 轮正好走到一半，学习率应该是 {middle:.6f}，你的是 {lr(n)}")
    values = [lr(n) for n in range(a, b + 1)]
    ratios = [y / x for x, y in zip(values, values[1:])]
    expect(max(ratios) - min(ratios) < 1e-6, "从开始降到降完，每一轮乘的比例应该都一样")


def show_real_game():
    """用刚刚生成的小网络下几盘，估计训练一轮要多久。"""
    torch.set_num_threads(1)
    net = SmallNet()
    start = time.perf_counter()
    games = [play_game_vcf(make_net_evaluator(net), 200, np.random.default_rng(s)) for s in range(2)]
    seconds = time.perf_counter() - start
    n = sum(len(g) for g in games)
    print(f"   小网络有 {count_parameters(net):,} 个参数。每步搜索 200 次，平均 {seconds / max(n, 1):.2f} 秒一步。")
    print(f"   train_small.py 用 {train_small.N_WORKERS} 个进程，按每盘 30 步算，一轮大约 "
          f"{seconds / max(n, 1) * 30 * train_small.GAMES_PER_ROUND / train_small.N_WORKERS:.0f} 秒。")


CHECKS = [
    ("TODO 1  global_pool", check_pool),
    ("TODO 2  SmallNet.forward", check_forward),
    ("TODO 3  play_game_vcf", check_play_game),
    ("TODO 4  learning_rate", check_learning_rate),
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
            print(f"✗ {name}：运行时出错了，最后一行是原因")
            traceback.print_exc(limit=-3, file=sys.stdout)
        else:
            print(f"✓ {name}")
            passed += 1
    print(f"\n通过 {passed}/{len(CHECKS)}")
    if passed == len(CHECKS):
        show_real_game()
        print("可以运行 train_small.py 开始训练了。")


if __name__ == "__main__":
    main()
