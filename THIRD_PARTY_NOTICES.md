# Third-party notices

本项目的原创源代码适用根目录中的 MIT License。以下第三方材料、数据、模板与依赖不因此改变自身的来源和许可条件。

## 材料数据

Castelli 等人的立方钙钛矿数据与计算材料记录用于组成、物理属性和候选集合。原始论文为：

I. E. Castelli et al. *New cubic perovskites for one- and two-photon water splitting using the computational materials repository*. **Energy & Environmental Science**, 5:9034–9043, 2012. https://doi.org/10.1039/C2EE22341D

## 周期表与元素属性

固定元素属性使用 pymatgen v2024.10.29 中的周期表数据。数据文件与许可参见：

https://github.com/materialsproject/pymatgen/blob/v2024.10.29/src/pymatgen/core/periodic_table.json

https://github.com/materialsproject/pymatgen/blob/v2024.10.29/LICENSE

基础原子属性也使用 ASE 3.26.0 提供的原子序数、原子质量与共价半径数据，参见 https://docs.ase-lib.org/ase/data.html 。

## LaTeX 排版文件

`paper/apmcmthesis.cls` 与 `paper/apmcmthesis.cfg` 保留原类文件的作者信息和来源说明，来源为 LaTeX Studio：

http://www.latexstudio.net/

这些文件的著作权和适用条件以文件中原有声明和来源方说明为准，不纳入本项目原创代码版权的覆盖范围。

## 软件依赖

科学计算、机器学习、绘图与文档处理依赖见根目录中的两个 requirements 文件。Kaiwu SDK 是本项目的第三方计算依赖，使用条件和访问许可由其提供方规定：

https://kaiwu-sdk-docs.qboson.com/zh/latest/source/getting_started/introduction.html

本仓库不包含软件授权文件、账号凭据或从属的第三方安装包。
