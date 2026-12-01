# 数据集说明

本目录保存钙钛矿组成筛选项目使用的 CSV 数据。所有文件均围绕 $(A,B,X)$ 三元组组织，包含 52 种 A 位元素、52 种 B 位元素与 7 类 X 位组成，共 18,928 个唯一组合。

`X` 枚举为 `O3`、`NO2`、`FO2`、`N2O`、`N3`、`O2S`、`FNO`。带标签文件中的物理量依次为形成能 `e_form`、带隙 `gap`、价带顶 `vbm`、导带底 `cbm`。目标违反程度 `V` 对这些物理量相对于目标区间的偏离进行平方惩罚；`gap=0` 表示金属性，不应解释为缺失值。

## 文件内容

| 文件 | 行数 | 用途 |
|---|---:|---|
| `02_castelli_train.csv` | 11,256 | 组成特征、物理属性与目标值，用于训练 |
| `03_castelli_val.csv` | 3,969 | 独立验证与模型选择 |
| `04_castelli_test_holdout.csv` | 3,703 | 组成与标识符，用于生成预测 |
| `06_castelli_no_physics.csv` | 15,225 | 训练集与验证集的组成信息 |
| `07_castelli_q2_pool.csv` | 2,704 | 全部固定 `NO2` 候选 |
| `08_castelli_q3_pool.csv` | 8,112 | 全部 `O3`、`NO2`、`FO2` 候选 |
| `11_castelli_q2_pool_blind.csv` | 529 | 固定 `NO2` 的受限候选范围 |
| `12_castelli_q3_pool_blind.csv` | 1,587 | 三类阴离子的受限候选范围 |

未标注预测文件 `04_castelli_test_holdout.csv` 仅保留 `id`、`formula`、`A`、`B`、`X`、`a_eq_b`。程序只从化学组成构造预测特征，不把对应物性列作为这类候选的输入。

## 分组边界

数据切分以 `(A,B)` 元素对为单位，共 2,704 对。其中 1,608 对用于训练，567 对用于验证，529 对用于未标注预测。每个元素对的所有 X 归属都留在同一分区，三个分区互不重叠。

这一边界用于让验证过程评估组成外推，而不是通过同一元素对的其他阴离子组合填补信息。代码中的 `group` 交叉拟合与自助区间均沿用此分组单位。

## 候选范围

固定 `NO2` 的选择和三类阴离子的选择共享一部分候选。表中两个受限候选文件都对应未标注预测数据中的相应组成，原始文件名与数据格式未作更改。论文中使用“blind pool”指这一候选范围，模型在计算这些预测时不使用对应的物理目标。

## 来源与校验

项目数据来源于 Castelli 等人的立方钙钛矿研究及其公开计算材料记录。使用时请同时引用原始研究：

I. E. Castelli, D. D. Landis, K. S. Thygesen, S. Dahl, I. Chorkendorff, T. F. Jaramillo and K. W. Jacobsen. *New cubic perovskites for one- and two-photon water splitting using the computational materials repository*. **Energy & Environmental Science**, 5:9034–9043, 2012. [DOI: 10.1039/C2EE22341D](https://doi.org/10.1039/C2EE22341D)。

`sha256_public.json` 记录原始 CSV 文件的 SHA-256，可用 `code/prepare_data.py` 校验。数据及其原始字段的权利与使用要求依从来源方，不因本仓库代码许可而改变。
