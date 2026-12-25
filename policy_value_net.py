"""策略价值网络，只有 19,794 个参数。

网络看一个局面，同时回答两个问题：
    策略 log_p：每个位置有多值得下（对数概率，形状 (B, size*size)）
    价值 v    ：对【接下来轮到走的人】有多好，-1 到 +1（形状 (B,)）

B 是一批里有多少个局面。两个头都用 1×1 卷积和全局池化，没有看整个棋盘的全连接层，
所以参数很少，而且同一份权重可以用在任何大小的棋盘上。
"""
import torch
import torch.nn.functional as F
from torch import nn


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


def global_pool(x: torch.Tensor) -> torch.Tensor:
    """把整张棋盘缩成几个数。输入 (B, C, H, W)，返回 (B, 2C)。

    前 C 个：每个通道在整张棋盘上的平均值（大概有多少）
    后 C 个：每个通道在整张棋盘上的最大值（有没有）
    """
    avg = F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
    max_val = F.adaptive_max_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
    return torch.cat([avg, max_val], dim=1)


class PolicyValueNet(nn.Module):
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
    """返回一个 evaluate(board)，可以直接交给 run_search 使用。"""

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


def count_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def save_net(net: PolicyValueNet, path) -> None:
    torch.save({"config": net.config, "weights": net.state_dict()}, path)


def load_net(path) -> PolicyValueNet:
    """path 可以是文件名，也可以是已经读进内存的文件。"""
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = PolicyValueNet(**data["config"])
    net.load_state_dict(data["weights"])
    return net
