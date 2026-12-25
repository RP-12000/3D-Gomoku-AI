"""可视化界面：在浏览器里和 AI 下棋，看它在想什么，看训练曲线。

直接运行这个文件，浏览器会自动打开。用完以后，点 PyCharm 的停止按钮，或者按 Ctrl+C。
只用 Python 自带的功能，不需要安装任何东西。网页只有这台电脑自己能打开。

    play_ui.py    后台：搜索、读训练记录
    play_ui.html  界面：棋盘、曲线、按钮
"""
import csv
import io
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from gomoku_board import GomokuBoard
from policy_value_net import make_net_evaluator
from search import best_action, make_rollout_evaluator, run_search
from self_play import visit_policy
from small_net import load_any_net
from train import C_PUCT, GAMES_PER_ROUND, LOG
from vcf import Position, find_vcf, with_vcf

try:                                # 原作者的网络是可选的，没有 gobang_zero.py 也能运行
    from gobang_zero import GOBANG_C_PUCT, HistoryBoard, load_gobang, make_gobang_evaluator
    HAS_GOBANG = True
except ModuleNotFoundError:
    HistoryBoard = GomokuBoard
    HAS_GOBANG = False

FOLDER = Path(__file__).parent
SMALL_LOG = FOLDER / "small_log.csv"      # 第 8 课 train_small.py 的训练记录
PORT = 8765
PURE_MCTS = "pure"      # 第 2 课的纯 MCTS，没有网络
MAX_SIMS = 20000

search_lock = threading.Lock()      # 一次只做一个搜索
loaded = {}                         # 文件名 -> (修改时间, evaluate)


def list_players() -> list:
    """可以选的 AI：文件夹里所有的网络，再加上纯 MCTS。small_best.pt 和 best_net.pt 排在最前面。"""
    names = [p.name for p in FOLDER.glob("*.pt") if HAS_GOBANG or not p.name.startswith("gobang_zero")]
    names.sort(key=lambda n: (n != "small_best.pt", n != "best_net.pt", n))
    return names + [PURE_MCTS]


def get_evaluate(name: str):
    """返回 (evaluate, c_puct)。网络文件有更新时会重新读，所以可以一边训练一边下。"""
    if name == PURE_MCTS:
        return make_rollout_evaluator(), 5.0
    if name not in list_players():
        raise ValueError(f"找不到网络 {name}")
    path = FOLDER / name
    original = name.startswith("gobang_zero")         # 原作者的网络，结构和输入都不一样
    if original:
        load, wrap, c_puct = load_gobang, make_gobang_evaluator, GOBANG_C_PUCT
    else:
        load, wrap, c_puct = load_any_net, make_net_evaluator, C_PUCT
    modified = path.stat().st_mtime_ns
    if name not in loaded or loaded[name][0] != modified:
        # 先一次读进内存，文件马上就关掉，不会妨碍 train.py 保存新的网络
        loaded[name] = modified, wrap(load(io.BytesIO(path.read_bytes())))
    return loaded[name][1], c_puct


def analyse(request: dict) -> dict:
    """按 moves 摆好棋盘。没结束而且指定了 player 的话，就搜索一次，返回它的想法。"""
    board = HistoryBoard()
    for action in request["moves"]:
        if board.game_result()[0]:
            raise ValueError("棋局已经结束了")
        board.play(int(action))
    is_over, winner = board.game_result()
    answer = {"over": bool(is_over), "winner": int(winner) if is_over else None}
    name = request.get("player")
    if is_over or not name:
        return answer

    n_sims = min(max(int(request["sims"]), 2), MAX_SIMS)
    with search_lock:
        torch.set_num_threads(1)                      # 网络很小，一个线程就够，也不会和训练抢
        evaluate, c_puct = get_evaluate(name)
        start = time.perf_counter()
        use_vcf = bool(request.get("vcf"))
        forced = find_vcf(Position(board), board.current_player) if use_vcf else None     # 现在就能连续冲四赢的话，第一步走哪里
        root = run_search(board, with_vcf(evaluate) if use_vcf else evaluate, n_sims, c_puct)
        seconds = time.perf_counter() - start
        priors = None if name == PURE_MCTS else evaluate(board)[0]      # 直觉只看网络，不带连续冲四检查
    action = int(best_action(root))
    size = board.size
    answer.update({
        "action": action,
        "sims": n_sims,
        "seconds": seconds,
        "vcf": use_vcf,
        "forced": forced is not None,
        "visits": visit_policy(root, size).tolist(),
        "priors": None if priors is None else [float(p) for p in priors],
        "q": {int(a): float(child.q) for a, child in root.children.items() if child.visits},
        # q 是走棋的人的视角，乘上他的颜色，就变成黑棋的视角
        "black_value": float(root.children[action].q) * int(board.current_player),
    })
    return answer


def read_log() -> dict:
    """读训练记录。train.py 和 train_small.py 的都有时，读最近更新的那一份。空着的格子变成 None。"""
    logs = [path for path in (LOG, SMALL_LOG) if path.exists()]
    if not logs:
        return {"rows": [], "games_per_round": GAMES_PER_ROUND, "age": None}
    log = max(logs, key=lambda path: path.stat().st_mtime)

    def number(text):
        return float(text) if text not in ("", "nan", None) else None

    with log.open(encoding="utf-8", newline="") as f:
        rows = [{key: number(value) for key, value in row.items()} for row in csv.DictReader(f)]
    return {"rows": rows, "games_per_round": GAMES_PER_ROUND, "age": time.time() - log.stat().st_mtime,
            "name": "小网络" if log == SMALL_LOG else "第 5 课的网络"}


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, content_type="application/json", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def answer(self, make):
        try:
            self.reply(make())
        except (BrokenPipeError, ConnectionError):
            pass                                      # 网页已经关掉或换了一局，不用回答
        except Exception as error:
            self.reply({"error": f"{type(error).__name__}: {error}"}, status=400)

    def do_GET(self):
        if self.path == "/":
            self.reply((FOLDER / "play_ui.html").read_bytes(), "text/html")
        elif self.path == "/players":
            self.answer(list_players)
        elif self.path == "/log":
            self.answer(read_log)
        else:
            self.reply({"error": "没有这个页面"}, status=404)

    def do_POST(self):
        if self.path != "/analyse":
            self.reply({"error": "没有这个页面"}, status=404)
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.answer(lambda: analyse(json.loads(body)))

    def log_message(self, *args):
        pass                                          # 不用每次请求都打印一行


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:                                   # 端口被占用（例如已经开了一个），就换一个空的
        server = Server(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"界面已经打开：{url}\n如果浏览器没有自动弹出，就把这个地址复制进去。用完后点停止按钮，或者按 Ctrl+C。", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n界面已经关闭。")


if __name__ == "__main__":
    main()
