"""和你自己写的 AI 下棋。直接运行即可。你执黑（X）先走。

输入“行 列”，例如 4 4。输入 q 退出。
"""
import sys
from pathlib import Path

from gomoku_board import BLACK, WHITE, GomokuBoard
from search import best_action, make_rollout_evaluator, run_search

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HUMAN = BLACK      # 想执白就改成 WHITE
N_SIMS = 10000     # 越大越强，也越慢
NET_FILE = None    # 用网络时改成文件名，例如 "taught_net.pt"，同时把 N_SIMS 改成 500 左右


def ask_human(board):
    while True:
        text = input("你走（行 列）：").strip()
        if text == "q":
            sys.exit()
        try:
            row, col = map(int, text.split())
        except ValueError:
            print("格式不对，请输入两个数字，例如 4 4")
            continue
        if not (0 <= row < board.size and 0 <= col < board.size):
            print("超出棋盘了")
        elif not board.is_legal(row * board.size + col):
            print("那里已经有子了")
        else:
            return row * board.size + col


def main():
    board = GomokuBoard()
    if NET_FILE is None:
        evaluate = make_rollout_evaluator()
    else:
        from policy_value_net import load_net, make_net_evaluator
        evaluate = make_net_evaluator(load_net(Path(__file__).parent / NET_FILE))
    print(board)
    while not board.game_result()[0]:
        if board.current_player == HUMAN:
            action = ask_human(board)
        else:
            print("AI 正在想……", flush=True)
            root = run_search(board, evaluate, N_SIMS)
            action = best_action(root)
            child = root.children[action]
            row, col = divmod(action, board.size)
            print(f"AI 走 ({row}, {col})，它估计自己的平均价值是 {child.q:+.2f}（+1 必胜，-1 必败）")
        board.play(action)
        print(board)
    winner = board.game_result()[1]
    print("平局！" if winner == 0 else "你赢了！" if winner == HUMAN else "AI 赢了！")


if __name__ == "__main__":
    main()
