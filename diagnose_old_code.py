"""亲眼看看旧代码错在哪里。直接运行即可。

只读取归档在 E 盘的旧代码，不修改、不新增任何旧文件。
配合《旧代码诊断.md》一起看。
"""
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 旧代码的归档位置。如果以后又搬了，改这一行就行。
OLD = Path(r"E:\Documents\PythonProject")
if not (OLD / "mcts.py").exists():
    print(f"找不到旧代码：{OLD}\n请确认 E 盘已经连接，或者修改本文件里的 OLD 路径。")
    sys.exit(1)
sys.path.insert(0, str(OLD))

import numpy as np
import torch

import mcts as old_mcts
from board import ChessBoard
from mcts_pure import PureMCTS
from network import PolicyValueNet

old_backup = old_mcts.Node.backup


def fixed_backup(self, value):
    """等价于把 mcts.py 第 126 行改成 node.backup(-value)。"""
    node, value = self, -value
    while node is not None:
        node.update(value)
        node, value = node.parent, -value


def board_from(actions):
    b = ChessBoard()
    for a in actions:
        b.do_action(a)
    return b


def load_net():
    path = OLD / "best_model.pth"
    if path.exists():
        weights = torch.load(path, map_location="cpu", weights_only=True)
        filters = weights["conv.conv.weight"].shape[0]
        blocks = len({k.split(".")[1] for k in weights if k.startswith("residues.")})
        net = PolicyValueNet(7, 6, blocks, filters, is_use_gpu=False)
        net.load_state_dict(weights)
        return net, "你 8 月训练的 best_model.pth"
    return PolicyValueNet(7, 6, 2, 32, is_use_gpu=False), "随机初始化的网络"


def against_random(net, n_games, n_iters):
    wins = 0
    for _ in range(n_games):
        b = ChessBoard()
        ai = old_mcts.AlphaZeroMCTS(net, n_iters=n_iters)
        while True:
            if b.current_player == ChessBoard.BLACK:
                b.do_action(ai.get_action(b))
            else:
                b.do_action(int(np.random.choice(b.available_actions)))
            over, winner = b.is_game_over()
            if over:
                wins += winner == ChessBoard.BLACK
                break
    return wins


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    net, net_name = load_net()

    print("【1】MCTS 回传的正负号反了")
    b = board_from([0, 21, 1, 30, 2, 40])
    print("   黑棋已有 (0,0) (0,1) (0,2)，走 (0,3) 立刻获胜。搜索 300 次，看它把多少注意力放在这步：")
    for label, backup in (("旧代码", old_backup), ("加一个负号", fixed_backup)):
        old_mcts.Node.backup = backup
        _, pi = old_mcts.AlphaZeroMCTS(net, n_iters=300, is_self_play=True).get_action(b)
        print(f"     {label}：{pi[3]:.1%}")
    print(f"   用{net_name} 和“随机乱下”的对手各下 10 局（AI 执黑），大约要半分钟：", flush=True)
    for label, backup in (("旧代码", old_backup), ("加一个负号", fixed_backup)):
        old_mcts.Node.backup = backup
        print(f"     {label}：赢 {against_random(net, 10, 80)} 局", flush=True)
    old_mcts.Node.backup = old_backup

    print("\n【2】网络看不见整盘棋")
    a = board_from([0, 7, 1, 8, 2, 13, 45, 20, 33, 27, 47, 34])
    c = board_from([0, 7, 12, 8, 24, 13, 45, 20, 33, 27, 47, 34])
    print(f"   棋盘上有 {len(a.state)} 颗子，网络输入里只有 {int(a.get_feature_planes().sum())} 颗")
    same = torch.equal(a.get_feature_planes(), c.get_feature_planes())
    a.do_action(3)
    c.do_action(3)
    print(f"   两个不同的局面，黑棋走 (0,3)：甲局赢了吗？{a.is_game_over()[0]}；乙局赢了吗？{c.is_game_over()[0]}")
    print(f"   可是网络收到的输入完全相同吗？{same}")

    print("\n【3】mcts_pure.py 的随机模拟永远说“赢了”")
    pure = PureMCTS(n_iters=100, rollout_len=60)
    pure._get_heuristic_moves = lambda board: []
    results = Counter(pure._rollout(ChessBoard()) for _ in range(300))
    print(f"   从空棋盘随机下 300 局，返回值统计：{dict(results)}")

    print("\n【4】mcts_pure.py 的“堵棋”逻辑是反的")
    b = board_from([0, 21, 1, 30, 2, 45, 40])
    moves = PureMCTS()._get_heuristic_moves(b)
    print(f"   白棋必须堵 (0,3)。它推荐了 {len(moves)} 个位置，包含 (0,3) 吗？{3 in moves}")

    print("\n【5】play.py 里人永远下不了棋")
    print(f"   play.py 调用了 board.is_valid_move，ChessBoard 有这个方法吗？{hasattr(ChessBoard, 'is_valid_move')}")


if __name__ == "__main__":
    main()
