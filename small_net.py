"""2 万参数的小网络。第 8 课的作业文件之一：把 2 个 TODO 写完。

主干和以前一样，只是更窄。变化在两个头：以前用全连接层看整个棋盘，参数很多；
现在用 1×1 卷积和全局池化，参数很少，而且同一份权重可以用在任何大小的棋盘上。

输入和输出跟以前的 PolicyValueNet 完全一样，所以 train_step、make_net_evaluator、save_net 都能直接用。

写完一个 TODO 就运行一次 check_small.py。
"""
import time

import torch
import torch.nn.functional as F
from torch import nn

from policy_value_net import ConvBlock, PolicyValueNet, ResBlock


def global_pool(x: torch.Tensor) -> torch.Tensor:
    """把整张棋盘缩成几个数。输入 (B, C, H, W)，返回 (B, 2C)。

    前 C 个：每个通道在整张棋盘上的平均值（大概有多少）
    后 C 个：每个通道在整张棋盘上的最大值（有没有）
    """
    avg = F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
    max_val = F.adaptive_max_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
    return torch.cat([avg, max_val], dim=1)


class SmallNet(nn.Module):
    def __init__(self, channels: int = 16, n_blocks: int = 3, head: int = 32):
        super().__init__()
        self.config = {"channels": channels, "n_blocks": n_blocks, "head": head}

        self.stem = ConvBlock(3, channels, 3)                                       # (B, 3, 9, 9) 变成 (B, 16, 9, 9)
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(n_blocks)])  # 形状不变

        self.policy_conv = nn.Conv2d(channels, head, 1)      # (B, 32, 9, 9)
        self.policy_pool = nn.Linear(2 * head, head)         # (B, 64) 变成 (B, 32)
        self.policy_out = nn.Conv2d(head, 1, 1)              # (B, 1, 9, 9)

        self.value_conv = nn.Conv2d(channels, head, 1)       # (B, 32, 9, 9)
        self.value_fc1 = nn.Linear(2 * head, head)           # (B, 64) 变成 (B, 32)
        self.value_fc2 = nn.Linear(head, 1)                  # (B, 1)

    def forward(self, x: torch.Tensor) -> tuple:
        """输入 (B, 3, H, W)，返回 (log_p, v)，形状 (B, H*W) 和 (B,)。

        主干：stem，然后 blocks

        策略头：
            1. p = policy_conv，再 relu
            2. g = policy_pool(global_pool(p))，形状 (B, 32)：整张棋盘的情况
            3. 把 g 加到 p 的每一格上，再 relu。要先把 g 变成 (B, 32, 1, 1)，加的时候会自动铺满 9×9
            4. policy_out，展平成 (B, H*W)，最后 F.log_softmax(..., dim=1)

        价值头：
            value_conv，relu，global_pool，value_fc1，relu，value_fc2，tanh，最后变成 (B,)
        """
        x = self.stem(x)
        x = self.blocks(x)
        p = F.relu(self.policy_conv(x))
        g = self.policy_pool(global_pool(p)).unsqueeze(-1).unsqueeze(-1)
        p = F.relu(p + g)
        log_p = F.log_softmax(self.policy_out(p).flatten(1), dim=1)
        v = torch.tanh(self.value_fc2(F.relu(self.value_fc1(global_pool(F.relu(self.value_conv(x))))))).flatten(0)
        return log_p, v


# ---------- 下面已经写好，可以直接用 ----------

def count_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def build_net(config: dict) -> nn.Module:
    """看配置就知道是新的小网络，还是以前的 PolicyValueNet。"""
    return SmallNet(**config) if "head" in config else PolicyValueNet(**config)


def load_any_net(path) -> nn.Module:
    """两种网络的文件都能读。path 可以是文件名，也可以是已经读进内存的文件。"""
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = build_net(data["config"])
    net.load_state_dict(data["weights"])
    return net


def main():
    """比一比新旧两种网络：多少参数，评估一个局面要多久。"""
    torch.set_num_threads(1)
    x = torch.zeros(1, 3, 9, 9)
    for name, net in (("以前的网络", PolicyValueNet()), ("小网络", SmallNet())):
        net.eval()
        with torch.no_grad():
            for _ in range(50):
                net(x)
            start = time.perf_counter()
            for _ in range(500):
                net(x)
        print(f"{name}：{count_parameters(net):,} 个参数，评估一个局面 {(time.perf_counter() - start) * 2:.2f} 毫秒")


if __name__ == "__main__":
    main()
