# 工作流

moraine 的处理链是十个经过验证的 pipeline 文件（01 到 10），外加三个可选改正（决策 0038、0059）：每个文件改动前都在
样例数据集上完整跑一遍，指南里的数字和图都来自那次运行（`06_gacos` 除外，它的文件要由用户自己申请）。样例数据集是 Campi Flegrei：Sentinel-1 降轨 track 22，2019-01-02 到 2021-12-29
共 92 景，全分辨率 981 x 4160 像元，那不勒斯西边正在隆升的火山口（仓库里的 `data/CampiFlegrei/README.md` 说明
GAMMA 结果是怎样做出来的）。文件的 `[vars]` 默认值就是它的值；其他数据用 `--var` 给出你的值。`01_load` 写进
`raw/meta.toml` 的值（像元间距、雷达波长）直接从这个文件读。这些文件共用一个工作目录、互相读取输出，所以要按顺序运行：

```bash
moraine run examples/01_load.toml --workdir WORK --var gamma=/path/to/gamma --var reference=YYYYMMDD --var geo=YYYYMMDD
moraine run examples/02_ps.toml --workdir WORK --var shape=NLINES,WIDTH
moraine run examples/03_ds.toml --workdir WORK --var shape=NLINES,WIDTH
moraine run examples/04_refine.toml --workdir WORK
moraine run examples/05_unwrap.toml --workdir WORK --var shape=NLINES,WIDTH
moraine run examples/06_troposphere.toml --workdir WORK --var geoid=METERS
moraine run examples/07_displacement.toml --workdir WORK --var "ref_area=(lon > ...) & (lat > ...)"
moraine run examples/08_dem_error.toml --workdir WORK
moraine run examples/09_velocity.toml --workdir WORK
moraine run examples/10_export.toml --workdir WORK
```

| pipeline | 指南 | 做什么 | 输出 |
|---|---|---|---|
| `examples/01_load.toml` | [01 载入 GAMMA 结果](01_load.md) | GAMMA 结果转 zarr，坐标，web mercator | `WORK/raw/` |
| `examples/02_ps.toml` | [02 PS 候选点](02_ps.md) | 幅度离差 + Noise2Fringe 时间相干性 | `WORK/ps/` |
| `examples/03_ds.toml` | [03 DS 处理](03_ds.md) | SHP、DS 候选点、相干性、相位连接、DS 筛选 | `WORK/ds/` |
| `examples/04_refine.toml` | [04 合并与精化](04_refine.md) | PS + DS，Noise2Fringe Transformer，拟合相对邻域 DEM 误差后的时间相干性 | `WORK/pc/` |
| `examples/05_unwrap.toml` | [05 相位解缠](05_unwrap.md) | 像对网络上的 EMCF、相位闭合校正、每景的解缠相位 | `WORK/unw/` |
| `examples/06_troposphere.toml` | [06 对流层](06_troposphere.md) | 用 ERA5 计算对流层引起的位移 | `WORK/era5/`、`WORK/disp/` |
| `examples/07_displacement.toml` | [07 位移](07_displacement.md) | 视线向位移（毫米），减去各项改正，相对参考区 | `WORK/disp/` |
| `examples/08_dem_error.toml` | [08 DEM 误差](08_dem_error.md) | 每个点的 DEM 误差，以及去掉它之后的位移 | `WORK/disp/` |
| `examples/09_velocity.toml` | [09 速度](09_velocity.md) | 每个点的速度及其标准差 | `WORK/disp/` |
| `examples/10_export.toml` | [10 导出](10_export.md) | 供 GIS 软件打开的点文件 GeoPackage | `WORK/disp/` |

ISCE2（topsStack）的结果用 `examples/01_load_isce2.toml`（[指南](01_load_isce2.md)），GMTSAR 的结果用
`examples/01_load_gmtsar.toml`（[指南](01_load_gmtsar.md)），代替 `01_load` 载入，其余文件不变。

可选改正，彼此独立，由 `07_displacement` 一次减掉：

| pipeline | 指南 | 做什么 |
|---|---|---|
| `examples/06_gacos.toml` | [06 GACOS 对流层](06_gacos.md) | 用 GACOS 代替 ERA5，代替 `06_troposphere` 运行 |
| `examples/06_tide.toml` | [06 固体潮](06_tide.md) | 固体潮 |
| `examples/06_ionosphere.toml` | [06 电离层](06_ionosphere.md) | 用 JPL 全球电离层图计算电离层影响 |

要改参数，把文件复制到工作目录再改副本，或者用 `--var name=value` 覆盖 `[vars]` 里的值。再次运行时，参数和输入都没变
的步骤会被跳过，改动下游的步骤重跑；`moraine run FILE --dry-run` 显示计划，`moraine status FILE` 显示状态。失败的
步骤会打印错误和日志；修好原因后再运行一次文件。文件格式见 [Pipeline 文件约定](../contracts/pipeline-file.md)（英文）；
`moraine run FILE --json` 在 stdout 打印一个 JSON 对象，含计划、各步记录和输出摘要（[JSON 输出](../contracts/json-output.md)）。

指南目前是英文的。每份都列出步骤、要调的参数、样例数据集上的预期结果和那次运行的图，以及数字不对时怎么办。
指南就是 [AI agent](../agent/index.md) 读的文件；[那次会话记录](../agent/index.md)在样例数据集上运行的是 2026-10-08 时的 01-05 五个文件（当时的 05 用 `mcf-pc` 解缠序列干涉图）。
