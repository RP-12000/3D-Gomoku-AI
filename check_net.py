"""第 3 课自测。直接运行这个文件，不需要改它。

TODO 1、2 单独检查。TODO 3 会用到 1 和 2，TODO 4 会用到 1。
"""
import math
import sys
import traceback

import numpy as np
import torch

from gomoku_board import GomokuBoard
from policy_value_net import PolicyValueNet, compute_loss, make_net_evaluator, make_optimizer, train_step
from search import run_search

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class CheckFailed(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise CheckFailed(message)


def random_board(rng, n_moves):
    """随机下 n_moves 步，保证还没有分出胜负。"""
    while True:
        b = GomokuBoard()
        for action in rng.permutation(81)[:n_moves]:
            b.play(int(action))
            if b.game_result()[0]:
                break
        else:
            return b


# ---------------------------------------------------------------- TODO 1
def check_forward():
    torch.manual_seed(0)
    net = PolicyValueNet().eval()
    x = torch.rand(5, 3, 9, 9)

    used = set()
    hooks = [m.register_forward_hook(lambda *_, name=name: used.add(name)) for name, m in net.named_children()]
    with torch.no_grad():
        out = net(x)
    for h in hooks:
        h.remove()
    expect(isinstance(out, tuple) and len(out) == 2, f"forward 应该返回 (log_p, v) 两个值，你返回了 {type(out)}")
    log_p, v = out
    missing = [name for name, _ in net.named_children() if name not in used]
    expect(not missing, f"这些层没有用到：{missing}")
    expect(log_p.shape == (5, 81), f"5 个局面的 log_p 形状应该是 (5, 81)，你的是 {tuple(log_p.shape)}")
    total = log_p.exp().sum(dim=1)
    expect(torch.allclose(total, torch.ones(5), atol=1e-4),
           f"每个局面的 exp(log_p) 加起来应该是 1，你的是 {total.tolist()}。检查 F.log_softmax 和 dim=1")
    expect(v.shape == (5,), f"v 的形状应该是 (5,)，你的是 {tuple(v.shape)}。用 squeeze(1) 去掉最后一维，"
                            "否则算损失时会悄悄变成 5×5 的错误结果")
    with torch.no_grad():
        single = net(x[2:3])
    expect(torch.allclose(single[0][0], log_p[2], atol=1e-4) and torch.allclose(single[1][0], v[2], atol=1e-4),
           "同一个局面单独算和放在一批里算，结果应该一样。展平时要用 flatten(1)，保留第 0 维")

    with torch.no_grad():
        net.value_fc2.bias.fill_(50.0)
        expect(bool((net(x)[1].abs() <= 1).all()), "v 应该在 -1 到 1 之间，最后要经过 tanh")
        net.value_fc1.weight.zero_()
        net.value_fc1.bias.fill_(-5.0)
        net.value_fc2.weight.fill_(1.0)
        net.value_fc2.bias.zero_()
        expect(bool((net(x)[1].abs() < 1e-6).all()), "value_fc1 和 value_fc2 之间少了 relu")


# ---------------------------------------------------------------- TODO 2
def check_loss():
    p = torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.1, 0.8]])
    pi = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]])
    v, z = torch.tensor([0.5, -0.5]), torch.tensor([1.0, 1.0])
    out = compute_loss(p.log(), v, pi, z)
    expect(isinstance(out, tuple) and len(out) == 2, "应该返回 (policy_loss, value_loss) 两个值")
    want_p = (math.log(2) - 0.5 * math.log(0.1) - 0.5 * math.log(0.8)) / 2
    want_v = (0.25 + 2.25) / 2
    expect(all(torch.is_tensor(t) and t.dim() == 0 for t in out), "两个损失都应该是只有一个数的张量，不要用 .item()，否则没法反向传播")
    expect(abs(float(out[0]) - want_p) < 1e-4,
           f"策略损失应该是 {want_p:.4f}，你的是 {float(out[0]):.4f}。先在 dim=1 上求和，再对局面取平均，别忘了负号")
    expect(abs(float(out[1]) - want_v) < 1e-4, f"价值损失应该是 {want_v:.4f}，你的是 {float(out[1]):.4f}")


# ---------------------------------------------------------------- TODO 3
class RecordingOptimizer(torch.optim.SGD):
    """不更新参数，只在 step() 被调用的那一刻记下梯度。"""

    def __init__(self, params):
        super().__init__(params, lr=0.0)
        self.seen = []

    def step(self, closure=None):
        self.seen.append([None if p.grad is None else p.grad.clone() for p in self.param_groups[0]["params"]])


def check_train_step():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    boards = [random_board(rng, int(rng.integers(4, 30))) for _ in range(64)]
    x = torch.from_numpy(np.stack([b.get_planes() for b in boards]))
    pi = torch.zeros(64, 81)
    for i, b in enumerate(boards):
        picks = rng.choice(b.legal_actions(), 3, replace=False)
        pi[i, torch.from_numpy(picks)] = torch.tensor([0.6, 0.3, 0.1])
    z = torch.from_numpy(rng.choice([-1.0, 1.0], 64).astype(np.float32))

    net = PolicyValueNet()
    recorder = RecordingOptimizer(net.parameters())
    net.eval()
    out = train_step(net, recorder, x, pi, z)
    expect(isinstance(out, tuple) and len(out) == 2 and all(isinstance(t, float) for t in out),
           f"应该返回两个普通的 float，用 .item() 转换，你返回了 {out!r}")
    expect(net.training, "训练前要先 net.train()，否则 BatchNorm 不会学习")
    expect(len(recorder.seen) == 1, f"每次 train_step 应该调用一次 optimizer.step()，你调用了 {len(recorder.seen)} 次")
    names = [name for name, _ in net.named_parameters()]
    empty = [name for name, g in zip(names, recorder.seen[0]) if g is None or not g.any()]
    expect(not empty, f"调用 optimizer.step() 时，这些参数没有梯度：{empty}。"
                      "要先对 policy_loss + value_loss 反向传播，再 step()，中间不能清空梯度")
    train_step(net, recorder, x, pi, z)
    which = names.index("policy_fc.weight")
    expect(torch.allclose(recorder.seen[1][which], recorder.seen[0][which], rtol=1e-2, atol=1e-5),
           "同一批数据算两次，梯度应该一样，你的越来越大。每一步反向传播之前都要 optimizer.zero_grad()")

    floor = -(0.6 * math.log(0.6) + 0.3 * math.log(0.3) + 0.1 * math.log(0.1))
    optimizer = make_optimizer(net)
    start = train_step(net, optimizer, x, pi, z)
    for _ in range(200):
        end = train_step(net, optimizer, x, pi, z)
    print(f"   背 64 个局面：策略损失 {start[0]:.3f} 降到 {end[0]:.3f}（理论下限 {floor:.3f}），"
          f"价值损失 {start[1]:.3f} 降到 {end[1]:.3f}")
    expect(end[0] < floor + 0.1, "200 步后策略损失离理论下限还很远，网络没有学进去")
    expect(end[1] < 0.05, "200 步后价值损失离 0 还很远，网络没有学进去")


# ---------------------------------------------------------------- TODO 4
def check_evaluator():
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    net = PolicyValueNet()
    evaluate = make_net_evaluator(net)

    grad_on = []
    hook = net.register_forward_hook(lambda *_: grad_on.append(torch.is_grad_enabled()))
    for n_moves in (0, 1, 12, 33):
        b = random_board(rng, n_moves)
        before = (b.stones.tobytes(), b.current_player, b.last_action, b.move_count)
        batches = int(net.stem.norm.num_batches_tracked)
        net.train()
        priors, value = evaluate(b)
        expect(int(net.stem.norm.num_batches_tracked) == batches, "下棋时不能处于训练模式，evaluate 里要先 net.eval()")
        expect(before == (b.stones.tobytes(), b.current_player, b.last_action, b.move_count), "evaluate 不应该改动棋盘")
        expect(isinstance(priors, np.ndarray) and priors.shape == (81,),
               f"priors 应该是长度 81 的 numpy 数组，你的是 {type(priors)}，形状 {getattr(priors, 'shape', None)}")
        expect(isinstance(value, float), f"value 应该是普通的 float，你的是 {type(value)}")
        illegal = np.setdiff1d(np.arange(81), b.legal_actions())
        expect(not priors[illegal].any(), "已经有子的位置，概率应该是 0")
        expect(abs(float(priors.sum()) - 1) < 1e-4,
               f"合法位置的概率加起来应该是 1，你的是 {float(priors.sum()):.4f}。去掉不合法的位置之后要重新归一化")
        net.eval()
        with torch.no_grad():
            log_p, v = net(torch.from_numpy(b.get_planes()).unsqueeze(0))
        want = log_p[0].exp().numpy().copy()
        want[illegal] = 0
        expect(np.allclose(priors, want / want.sum(), atol=1e-4), "priors 和网络输出不一致。log_p 要先取 exp")
        expect(abs(value - float(v[0])) < 1e-4,
               "value 和网络输出不一致。网络的 v 已经是 current_player 的视角，不需要再取反")
    hook.remove()
    expect(not any(grad_on[::2]), "下棋时不需要梯度，前向要放在 with torch.no_grad(): 里，否则又慢又占内存")

    root = run_search(GomokuBoard(), evaluate, 50)
    expect(root.visits == 50 and len(root.children) == 81, "把 evaluate 交给 run_search 后，搜索不正常")


CHECKS = [
    ("TODO 1  forward", check_forward),
    ("TODO 2  compute_loss", check_loss),
    ("TODO 3  train_step", check_train_step),
    ("TODO 4  make_net_evaluator", check_evaluator),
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
        print("第 3 课的零件都对了！接下来运行 teach_net.py，看看网络能不能真的学会一点东西。")


if __name__ == "__main__":
    main()
