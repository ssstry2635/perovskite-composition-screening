# Perovskite Composition Screening

**化学组成驱动的钙钛矿候选筛选：代理模型、化学描述符与可核验的八位整数 QUBO 优化。**

[阅读论文（PDF）](paper/main.pdf) · [结果总览](results/main_results.json) · [数据说明](data/README.md) · [复现计算](#运行与复现)

---

## 这个项目解决什么问题

本项目研究立方钙钛矿 $\mathrm{ABX_3}$ 的候选筛选。组成空间包含 52 种 A 位元素、52 种 B 位元素和 7 类 X 位阴离子组成，共 **52 × 52 × 7 = 18,928** 个候选。目标是在仅有化学组成信息时预测目标违反程度 $V$，并在指定候选范围内寻找低 $V$ 材料。

$V$ 由形成能、带隙、价带顶和导带底相对目标区间的偏离组成：

$$
V=\sum_{j=1}^{5}\left[\frac{\max(0,d_j)}{0.5}\right]^2.
$$

其中，五个偏离量依次为 $e_{\rm form}-0.21$、$1.4-\mathrm{gap}$、$\mathrm{gap}-3.1$、$5.73-\mathrm{VBM}$ 和 $\mathrm{CBM}-4.50$。理想目标为 $V=0$。候选的物性特征并非在预测时都可用，因此模型不能直接把这些量作为待预测样本的输入。

项目同时完成三项工作：为 3,703 个未标注组成生成预测；在固定 $\mathrm{NO_2}$ 的候选集合中寻找最优化学组成；以及在 $\mathrm{O_3}$、$\mathrm{NO_2}$、$\mathrm{FO_2}$ 三类候选的并集中寻找最优化学组成。

## 方法思路

![Surrogate screening and QUBO workflow](figures/fig_roadmap.png)

整套流程围绕“**先学习组成与目标的关系，再以保存下来的代理代价进行离散优化**”展开。

1. **组成特征与化学描述符。** 基础模型使用元素类别、周期表属性和阴离子组成。增强模型进一步加入名义电荷失配、离子态相容性以及电负性相关的电子结构描述符。特征由 `code/fit_chemistry_surrogate.py` 中的固定元素配置计算。
2. **分组拟合与模型选择。** 元素对 `(A,B)` 被作为分组单位，避免同一元素对横跨拟合与验证过程。极端随机树与直方图梯度提升分别建模，交叉拟合的 NDCG 和验证集指标共同决定融合权重；最终增强模型权重为 0.65。
3. **从树集成到有限代价表。** 对每个合法组成 $(A,B,X)$ 计算代理预测，得到离散代价表。优化直接针对这一阶段保存的代理目标，不把树集成硬套成一个未经检验的低阶多项式。
4. **树前缀下界与分阶段评分。** 已遍历的决策树与剩余树的叶结点下界共同构成候选分数下界。当该下界超过当前保留阈值时，不再计算其余树。共享的 $\mathrm{NO_2}$ 候选只完整评分一次。
5. **联合整数 QUBO。** 每个候选字典以稠密整数序位表示局部代价顺序，并加入单选约束。固定 $\mathrm{NO_2}$ 分支与多阴离子分支共享参考自旋，因此每类候选范围只需一次 Kaiwu 调用即可同时给出两项选择。求解采用 Kaiwu SDK 的本地经典模拟退火接口。
6. **独立核验。** 对返回的自旋重新解码，独立枚举代价表，并检查矩阵对称性、整数系数范围、候选归属和最终分数。两个候选范围、三个种子、六次试验均已保存原始返回并完成核验。

## 预测模型结果

以下结果来自 3,969 行的验证集。排序分数为 NDCG@50 与 NDCG@100 的均值，Top-50 命中数是前 50 个预测中实际 $V<1$ 的候选数量。所有指标越低越好的方向和排序指标的用途均保持一致。

| 模型 | RMSE | $R^2$ | 排序分数 | Top-50 命中数 |
|---|---:|---:|---:|---:|
| 基础直接集成 | 4.8238 | 0.8071 | 0.5789 | 15 / 27 |
| 化学描述符增强模型 | **4.6306** | **0.8223** | **0.7729** | **21 / 27** |

增强模型的 Spearman 相关系数为 0.9367。分组交叉拟合中的平均排序分数为 0.8190，RMSE 为 4.6021。逐折预测、验证结果与融合过程保存在 [`results/problem1`](results/problem1)。

## 最终候选解

下表给出固定代理模型目标下的最优化学组成。这里的“全部候选”与“受限候选”对应 `data` 目录中的不同候选文件，数值取自 [`results/main_results.json`](results/main_results.json)。

| 选择范围 | 候选数量 | 最优组成 | ID | 代理目标分数 | 已记录的实际 $V$ |
|---|---:|---|---:|---:|---:|
| 全部候选，固定 $\mathrm{NO_2}$ | 2,704 | $\mathrm{LaSiO_2N}$ | 15668 | 0.132563 | 0.0324 |
| 全部候选，三类阴离子 | 8,112 | $\mathrm{SrInO_2F}$ | 12077 | 0.068838 | 0.0004 |
| 受限候选，固定 $\mathrm{NO_2}$ | 529 | $\mathrm{LaTiO_2N}$ | 13153 | 0.733411 | — |
| 受限候选，三类阴离子 | 1,587 | $\mathrm{LaTiO_2N}$ | 13153 | 0.733411 | — |

这些结果回答的是**固定代理目标下的离散优化问题**。已记录物理量与真实零违反目标之间的差异在论文中单独讨论，模型最优化不等同于材料稳定性验证。

## 计算效率

筛选计数比较的是相同代理模型下的候选—树遍历次数，而不是不同类型的计算硬件之间的速度。完整评分的候选也已计入所有部分遍历开销。

| 候选范围 | 候选数量 | 完整评分候选数 | 实际遍历数 | 完整遍历数 | 遍历节省 |
|---|---:|---:|---:|---:|---:|
| 全部候选 | 8,112 | 16 | 2,859,500 | 11,356,800 | **74.8%** |
| 受限候选 | 1,587 | 17 | 831,840 | 2,221,800 | **62.6%** |

各矩阵的最大绝对耦合系数分别为 29 和 31，位于有符号八位整数范围内。每类候选范围使用一次联合求解调用，并通过完整代价表复核所得最优解。

## 论文与主要文件

[论文 `paper/main.pdf`](paper/main.pdf) 为英文完整版本，共 44 页，包含问题形式化、误差界推导、模型比较、八位整数编码、分阶段优化、结果讨论及核心源码附录。LaTeX 源文件位于 `paper/`，复现计算与图件生成程序位于 `code/`。

| 路径 | 内容 |
|---|---|
| `code/` | 数据处理、代理模型、化学增强、优化、精度检查、绘图与核验程序 |
| `data/` | 带标签数据、未标注预测数据和四类候选集合 |
| `results/problem1/chemistry/candidate_holdout.csv` | 3,703 个组成的代理预测 |
| `results/optimization/chemistry_joint/` | 联合矩阵、原始自旋、候选评分及六次试验记录 |
| `figures/` | 论文使用的 PDF、PNG 和 SVG 图件 |
| `paper/main.pdf` | 完整论文 |

仓库不包含可由训练脚本重建的大型模型缓存。Kaiwu 的许可文件、账号信息和本地运行环境也不纳入版本控制。

## 运行与复现

完整拟合与优化建议使用 Python 3.12，并准备 Kaiwu SDK 的本地运行环境。锁定依赖见 [`requirements-kaiwu.lock.txt`](requirements-kaiwu.lock.txt)。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-kaiwu.lock.txt -r requirements-verification.txt
```

在项目根目录依次执行以下命令。前几次模型拟合耗时较长，后续程序会读取已保存的结果。

```powershell
python code/prepare_data.py
python code/train_surrogate.py
python code/evaluate_surrogate.py
python code/compare_ensemble.py
python code/fit_chemistry_surrogate.py
python code/optimize_joint.py
python code/precision_checks.py
python code/analyze_results.py
python code/plot_results.py
python code/source_files.py
python code/check_results.py
python code/check_paper.py
```

`precision_checks.py` 使用 `results/optimization` 中随仓库提供的四组编译矩阵、目标表和允许状态掩码，重算舍入前后的能量。联合优化部分则由 `optimize_joint.py` 根据代理模型重新生成筛选结果、矩阵与原始返回。图件可以导出为 PDF、SVG 和 300-dpi PNG。

论文采用 XeLaTeX，进入 `paper/` 后运行两次 `xelatex main.tex`。只核验已有结果时，无需 Kaiwu 环境；安装 `numpy`、`pandas` 和 `pypdf` 后运行两个检查脚本即可。

## 数据与许可

数据整理与来源说明见 [`data/README.md`](data/README.md)。原始数据文件保持原格式，`data/sha256_public.json` 记录其 SHA-256。第三方数据集、LaTeX 模板和依赖库沿用各自的来源与许可说明；详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

项目原创代码采用 [MIT License](LICENSE)。
