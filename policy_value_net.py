"""策略价值网络。第 3 课的作业文件：把 4 个 TODO 写完。

网络看一个局面，同时回答两个问题：
    策略 log_p：每个位置有多值得下（对数概率，形状 (B, size*size)）
    价值 v    ：对【接下来轮到走的人】有多好，-1 到 +1（形状 (B,)）

B 是一批里有多少个局面。写完一个 TODO 就运行一次 check_net.py。
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------- 下面两个积木来自你的旧代码，写法是对的，直接保留 ----------

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return F.relu(self.norm(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return F.relu(out + x)


class PolicyValueNet(nn.Module):
    def __init__(self, size: int = 9, channels: int = 64, n_blocks: int = 3):
        super().__init__()
        # 把配置和权重存在一起，以后加载时就不会对不上
        self.config = {"size": size, "channels": channels, "n_blocks": n_blocks}
        cells = size * size

        self.stem = ConvBlock(3, channels, 3)                                       # (B, 3, 9, 9) 变成 (B, 64, 9, 9)
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(n_blocks)])  # 形状不变

        self.policy_conv = ConvBlock(channels, 2, 1)     # (B, 2, 9, 9)
        self.policy_fc = nn.Linear(2 * cells, cells)     # (B, 81)

        self.value_conv = ConvBlock(channels, 1, 1)      # (B, 1, 9, 9)
        self.value_fc1 = nn.Linear(cells, 64)            # (B, 64)
        self.value_fc2 = nn.Linear(64, 1)                # (B, 1)

    def forward(self, x: torch.Tensor) -> tuple:
        """输入 (B, 3, size, size)，返回 (log_p, v)。

        主干：stem，然后 blocks
        策略头：policy_conv，展平，policy_fc，最后 F.log_softmax(..., dim=1)
        价值头：value_conv，展平，value_fc1，relu，value_fc2，tanh，最后把形状 (B, 1) 变成 (B,)
        两个头都从主干的输出开始。
        """
        x = self.stem(x)
        x = self.blocks(x)
        # 策略头
        log_p = F.log_softmax(self.policy_fc(self.policy_conv(x).view(-1, 2 * self.config["size"] ** 2)), dim=1)
        # 价值头
        v = torch.tanh(self.value_fc2(F.relu(self.value_fc1(self.value_conv(x).view(-1, self.config["size"] ** 2)))))
        return log_p, v.squeeze(1)


def compute_loss(log_p: torch.Tensor, v: torch.Tensor, pi: torch.Tensor, z: torch.Tensor) -> tuple:
    """返回 (policy_loss, value_loss)，两个都是只有一个数的张量。

    pi (B, 81)：目标策略，也就是 MCTS 搜索次数的比例
    z  (B,)   ：目标价值，最后真正的输赢

    策略损失：每个局面算 -(pi * log_p) 在 81 个位置上的【和】，再对 B 个局面取【平均】
    价值损失：(v - z) 的平方，对 B 个局面取平均
    """
    policy_loss = -(pi * log_p).sum(dim=1).mean()
    value_loss = (v.squeeze() - z).pow(2).mean()
    return policy_loss, value_loss


def train_step(net: PolicyValueNet, optimizer, planes: torch.Tensor, pi: torch.Tensor, z: torch.Tensor) -> tuple:
    """用一批数据训练一步，返回 (策略损失, 价值损失) 两个普通的 float。

    顺序：切到训练模式，清空旧梯度，前向，算损失（两项相加），反向，更新参数。
    """
    net.train()
    optimizer.zero_grad()
    log_p, v = net(planes)
    policy_loss, value_loss = compute_loss(log_p, v, pi, z)
    (policy_loss + value_loss).backward()
    optimizer.step()
    optimizer.zero_grad()
    return policy_loss.item(), value_loss.item()


def make_net_evaluator(net: PolicyValueNet):
    """返回一个 evaluate(board)，可以直接交给第 2 课的 run_search 使用。"""

    def evaluate(board) -> tuple:
        """返回 (priors, value)。

        1. 切到评估模式 net.eval()，并且放在 torch.no_grad() 里面
        2. board.get_planes() 变成张量，再加上 B=1 那一维
        3. log_p 取 exp 变回概率，转成 numpy，长度 size*size
        4. 不合法的位置概率设为 0，剩下的重新除以总和，让它们加起来是 1
        5. value 转成普通的 float
        """
        net.eval()
        with torch.no_grad():
            planes = torch.tensor(board.get_planes(), dtype=torch.float32).unsqueeze(0)
            log_p, v = net(planes)
        priors = log_p.exp().detach().numpy().reshape(-1)
        priors[board.stones.reshape(-1) != 0] = 0
        total = priors.sum()
        if total > 0:
            priors /= total
        value = float(v.item())
        return priors, value

    return evaluate


# ---------- 下面已经写好，可以直接用 ----------

def make_optimizer(net: PolicyValueNet, lr: float = 2e-3):
    return torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)


def save_net(net: PolicyValueNet, path) -> None:
    torch.save({"config": net.config, "weights": net.state_dict()}, path)


def load_net(path) -> PolicyValueNet:
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = PolicyValueNet(**data["config"])
    net.load_state_dict(data["weights"])
    return net
