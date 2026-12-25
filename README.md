# 3D Gomoku AI

目标是一步步走到三维围棋。这个文件夹现在只做第一步：一个能跑起来、真的会变强的 9×9 五子棋 AI（无禁手）。

## 从哪里开始

1. 运行 `diagnose_old_code.py`（约半分钟，要连着 E 盘），亲眼看到旧代码错在哪里，再读《旧代码诊断.md》。
2. 每一课都一样：先读讲义（例如《第2课_MCTS.md》），再写作业文件里的 TODO，每写完一个就运行对应的 `check_….py`。

用 PyCharm 打开文件后点右上角的运行按钮就行，或者在终端里：

```
cd "C:\Users\kelvi\PycharmProjects\3D Gomoku AI"
.venv\Scripts\python.exe check_board.py
```

## 八节课

每一课只加一个零件，并且先单独测对，再装到一起。旧项目最大的困难是所有零件一起跑，结果不对时不知道该怪谁。

| 课 | 你要写的 | 怎样算通过 |
|---|---|---|
| 1 | 棋盘 `gomoku_board.py` | `check_board.py` 全部通过 |
| 2 | 不带神经网络的 MCTS `search.py` | `check_search.py` 全部通过：有一步能赢时一定会走，对手要赢时几乎总会堵 |
| 3 | 策略价值网络和损失函数 `policy_value_net.py` | `check_net.py` 全部通过，`teach_net.py` 里的考卷分数明显提高 |
| 4 | 网络 + MCTS 自我对弈，生成训练数据 `self_play.py` | `check_self_play.py` 全部通过：胜负视角、8 种对称都正确 |
| 5 | 训练循环和评估 `train.py` | `check_train.py` 全部通过，运行 `train.py` 后考卷稳定在 36/40 以上 |
| 6 | 正式比赛 `arena.py`，人机对弈 `play_net.py` | `check_arena.py` 全部通过，`arena.py` 里执黑执白都稳定赢第 2 课的纯 MCTS |
| 7 | 连续冲四检查 `vcf.py` | `check_vcf.py` 全部通过，带上检查以后，对原作者的 4400 盘模型得分明显超过 50% |
| 8 | 2 万参数的小网络 `small_net.py`、`self_play_vcf.py`、`train_small.py` | `check_small.py` 全部通过，运行 `train_small.py` 练 80 轮后，双方都带检查时，对原作者的 4400 盘模型得分超过 55% |

第一步整体完成的标准：执黑和执白都算，训练后的 AI 稳定战胜第 2 课的纯 MCTS。只赢随机对手不算数。

## 可视化界面

运行 `play_ui.py`，浏览器会自动打开：点棋盘和任何一个网络下棋，看它的直觉和搜索结果，让两个 AI 对下，或者看训练曲线。不需要安装任何东西，用完点停止按钮。

## 约定

- 旧项目归档在 `E:\Documents\PythonProject`，内容没有改动。这里的文件名都和旧文件不同，避免导入时拿错。
- `.venv` 是从旧项目搬过来的，不用装新环境。以后装包请用 `.venv\Scripts\python.exe -m pip install 包名`，不要直接用 `pip`，因为它还记着旧位置。训练时只保留“最新”和“最好”两个模型文件，节省 C 盘。
- 先用 CPU。9×9 的小网络用 CPU 就可以起步，暂时不需要装几个 GB 的 GPU 版 PyTorch。
