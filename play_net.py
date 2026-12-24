"""和你训练出来的网络下棋，同时看它在想什么。直接运行即可。

输入“行 列”，例如 4 4。输入 q 退出。要先写完 arena.py 的 TODO 3。
"""
import sys
from pathlib import Path

from arena import top_moves
from gomoku_board import BLACK, WHITE, GomokuBoard
from play_human import ask_human
from policy_value_net import load_net, make_net_evaluator
from search import run_search
from train import C_PUCT

NET_FILE = "best_net.pt"
N_SIMS = 800          # 越大越强，也越慢


def describe(action: int, size: int) -> str:
    return f"({action // size}, {action % size})"


def main():
    evaluate = make_net_evaluator(load_net(Path(__file__).parent / NET_FILE))
    board = GomokuBoard()
    human = WHITE if input("你想执黑先走吗？（y / n）：").strip().lower() == "n" else BLACK
    print(board)
    while not board.game_result()[0]:
        if board.current_player == human:
            action = ask_human(board)
        else:
            priors, value = evaluate(board)
            guess = int(priors.argmax())
            print(f"AI 不搜索时的直觉：想走 {describe(guess, board.size)}（{priors[guess]:.0%}），"
                  f"觉得局面是 {value:+.2f}（+1 必胜，-1 必败）", flush=True)
            moves = top_moves(run_search(board, evaluate, N_SIMS, C_PUCT), 3)
            print(f"AI 搜索 {N_SIMS} 次以后：")
            for action, share, q in moves:
                print(f"   {describe(action, board.size)}  占 {share:.0%}，平均价值 {q:+.2f}")
            action = moves[0][0]
            print(f"AI 走 {describe(action, board.size)}")
        board.play(action)
        print(board)
    winner = board.game_result()[1]
    print("平局！" if winner == 0 else "你赢了！" if winner == human else "AI 赢了！")


if __name__ == "__main__":
    main()
