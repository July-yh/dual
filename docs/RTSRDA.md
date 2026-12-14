# 运行 RTSRDA-LLM

从仓库根目录执行，使用 Python 3.10 及以上版本。先跑通下面的虚构案例。`runs/demo/bundle.json` 是可编辑的完整输入示例，`runs/demo/report.json` 是网页读取的发布包。输入、报告、地图与反馈可能含有敏感信息，保存在已忽略的 `runs/` 目录内。

```sh
python -m pip install -r forecasting/requirements.txt -r agent/requirements.txt
python -m rtsrda demo
python -m streamlit run agent/app.py --server.address 127.0.0.1 --server.port 8517
```

## 1. 用自己的数据发布和回测

```sh
python -m rtsrda beijing --data forecasting/03_data/Beijing_area_risk_corrected.xlsx --edges forecasting/03_data/street_adjacency_edges.csv --origin 48 --out runs/local/bundle.json
python -m rtsrda run runs/local/bundle.json --out runs/local
python -m rtsrda backtest runs/local/bundle.json --first-target 25 --out runs/local
```

`beijing` 按原北京工作簿的日期区间和区名、街道名生成 `区@街道` 编号。它按前 24 期密度的第 90 百分位固定阈值，默认取区域数的 10% 向上取整，也可指定 `--k`。拥堵指数滞后一期，月度指标用完整月内周还原并假设次月首日零时结算。静态属性假设在研究开始时已知，计数和拥堵假设在期末结清。这些是数据可用性的假设，正式研究需核实原始记录的发布时间。

工作簿内的天气列不进入新流程。有历史预报归档时向 `beijing` 传入 `--forecasts runs/local/weather.json`。每行需包含 `area_id`、目标 `period`、签发时间 `available_at` 及 `forecasting/02_code/dynamic_tweedie_state_space.py` 的 `WEATHER` 各字段，覆盖第 2 期至待预测期。禁止用事后观测充当预报。新入口使用固定树配置和一期预热，不能复用原 TPE 实验的指标。

`run` 读取到第 t 期为止的资料，输出第 t+1 期报告。仅有面板时可查看预测、归因和待补资料。若有脱敏明细、现场资料、边界和审核后的本地知识映射，可按需添加参数。`--library` 与 `--mappings` 必须同时提供。

```sh
python -m rtsrda run runs/local/bundle.json --events runs/local/events.json --sites runs/local/sites.json --geojson runs/local/areas.geojson --library runs/local/library.jsonl --mappings runs/local/mappings.json --out runs/review
```

网页侧栏可载入 `report.json`。有边界时画本地多边形，无边界时显示概率排序。现场复核页可下载 `review.json`。在下一批次使用 `run ... --feedback runs/local/review.json`。复核记录的 `available_at` 决定生效时间，把今天的复核导入历史发布包不会改写当时的判断。每次发布建议使用独立的 `--out` 目录，重复使用会覆盖同名输出。

<a id="tpe-replay"></a>
### 复现月末 TPE 对照

先运行上面的 `beijing` 生成无天气输入包。以下示例假设已运行 `forecasting/02_code/run_asof_tpe.py`，将输出目录换成自己的月末实验目录。

```sh
python -m rtsrda backtest runs/local/bundle.json --first-target 25 --tuning-dir runs/asof_tpe --out runs/tuned_no_weather
python -m rtsrda backtest runs/local/bundle.json --first-target 25 --tuning-dir runs/asof_tpe --assume-workbook-forecasts forecasting/03_data/Beijing_area_risk_corrected.xlsx --out runs/archive_replay
python -m rtsrda run runs/local/bundle.json --tuning-dir runs/asof_tpe --out runs/tuned_release
```

第一条只迁移树和状态候选配置，保留无天气输入。第二条只用于重放原研究的天气可得性假设。工作簿的气象值缺少签发时间，结果标记为 `workbook_assumed_forecast_unverified`，不可当作独立验证了签发时间的实时成绩。第三条发布下一期预警，沿用第一条的输入口径。实际发布需要天气时，用有签发时间的 `--forecasts` 重新生成输入包。

`--tuning-dir` 读取 `selected_tree.json` 和 `selected_state_study.json`，要求月末特征版本 `month_end_asof_v1`。恢复树配置、第 5 期开始训练的约定和完整候选网格（含 `extra_state_pairs`）。每期重训共享树，更新截距、持续参数与扰动方差，不载入旧状态、预测或分数。报告中 `overlaps_development` 表示评价时间是否与选参期重合。选参目标为 A-S2 时，三模型共享该树的比较只能解释共同基线下的状态增量。独立比较各模型的最优性能需要在相同的调参预算下分别选择配置并留出新时段。

## 2. 通用输入

其他研究区域可直接按示例创建 UTF-8 JSON，跳过北京转换。所有时间采用含 UTC 偏移量的 ISO 8601 格式。各表中的 `area_id` 是同一非空字符串，点位在区域内以 `site_id` 标识。所有面积与密度阈值使用一致的面积单位。

| 输入 | 字段和约束 |
| --- | --- |
| `settings` | `origin` 为最后一期 t，`issued_at` 是其结束时刻及下一期起点。`period_days` 是固定期长，`k` 是调查名额。设置正的 `threshold`，或指定初始历史截止期 `threshold_end` 计算 90% 分位数。若该分位数为零，需另行预定有意义的正阈值。 |
| `feature_groups` | 分别列出 `static`、`lagged`、`settled`、`forecast` 数值列名。字段无重名，禁止使用事故标签和结果衍生列。自定义字段的业务口径仍需人工审核。 |
| `areas` 和 `edges` | 每个区域一行 `area_id, area` 及静态字段。无向共享边界一对一行 `a, b, length`。每区至少一个邻居，长度为正。按行归一化，地理邻接不代表实际流量。 |
| `observations` | 1 至 t 期每区每期一行 `area_id, period, count, available_at` 及当期运行字段。`count` 为非负整数，缺行不补零。此版要求该行在期末结算。晚报数据需重新界定可用的预测起点。 |
| `settlements` | `area_id, available_at` 和全部结算字段。每期取发布前最近一次已结算值，早期空缺保留为缺失。 |
| `forecasts` | `area_id, period, available_at` 与预报字段。按目标期匹配，只用当时已签发的最新版本。最终输入需完整。 |
| `events` | `area_id, event_id, site_id, occurred_at, available_at, crash_type, time_band`，可加 `participant, narrative`。`event_id` 全局唯一，修订使用同一编号和较晚可用时间。 |
| `sites` | `area_id, site_id, available_at, facts`，可附 `source`。`facts` 是标量字段组成的对象，各字段按最新可用记录更新，显式 null 撤销旧值。 |
| `geojson` | 可选 FeatureCollection，每区一个 Polygon 或 MultiPolygon，`properties.area_id` 对齐编号。发布时仅保留编号和几何。 |
| `knowledge` | 适用于合成示例或自行管理的已审核结构化卡片。必填 `id, kind, crash_type, title, source, check, requires, available_at`。`kind` 为 `factor` 或 `measure`。可加 `finding, feature, time_band, participant`。内联卡片是调用方提供的可信输入，不自动验证文献真实性。 |

命令行 `--events`、`--sites` 追加对应 JSON 数组。`--geojson` 替换内嵌边界。内联与外部记录须使用相同编码。事故明细独立于计数表，只参与诊断。没有完整事故明细时，报告不能证明当地没有复发问题。

## 3. 如何从预测得到核查建议

**预测。** 基础树使用 Tweedie 损失，默认幂 1.5、60 棵树，可通过 `settings.power, trees, tree_params, rhos, qs` 配置。第 1 期提供邻域和运行滞后值。拟合第 2 期至 t 的事故密度，以面积乘校准密度得到基础次数。该次数乘以局地状态的指数构成泊松观测均值。每个预测起点重新拟合树、按一步预测似然选择共享截距和 AR(1) 参数，用 64 节点自适应 Gauss–Hermite 求积逐期更新各区状态。下一期对状态先验积分得到次数分布、零事故概率、95% 预测区间和密度超阈概率。等成本等价值条件下按概率取前 K 名，并列时按编号排序。

**归因。** `shap_base + sum(shap)` 重构基础树对数密度。`delta_probability` 只比较状态均值保留与置零的概率差，保持方差、基线、参数和阈值一致，两套排名都重排全体区域。历史曲线是当前树下的重新过滤结果。`scenarios` 以同一密度阈值区分基础密度和邻域密度高低，并按概率变化方向分组。`comparisons` 给出两类最小差值配对，分别比较基准相近且调整方向相反的区域，以及已入选且复发模式不同的区域。展示原始差值，不预设相似性或因果关系。

**证据。** 默认回溯 90 天，同一地点、事故类型、时段至少两起不同事故且跨两个本地日期才形成调查线索。`window_days, min_events, min_dates` 可在 `settings` 中调整。条目限定参与者时在该子集内重验。条件按 `requires` 与同点位事实逐项核对。符合、缺失、冲突分别对应 `supported, missing, conflict`。风险因素卡按关联特征贡献的绝对值排序，不会因归因值高就放宽现场条件。

**决策。** 同一地点相同核查事项合并，默认按不同事件数降序排列，平局时按点位和事项排序。缺证转为调查，冲突排除，满足条件的措施仅供工程评价。复核按区域、点位、措施卡及可用时间生效。暂缓和排除有否决权，采纳不能替代必要证据。

## 4. 可选知识导入与语言模型

本地 JSONL 文献库采用 `rtsrda/library.py` 的审核字段，完整合成样例见 [test_library.py](../tests/test_library.py)。映射文件为数组，下例仅展示格式。将本地编码和文献条件逐项对照后再制作映射，禁止把未核验的条目批量标成审核通过。

```json
[
  {
    "id": "EXAMPLE-FACTOR",
    "available_at": "2025-01-01T00:00:00+08:00",
    "crash_type": "追尾",
    "time_band": "晚高峰",
    "feature": "拥堵指数",
    "requires": {"signal": true}
  }
]
```

导入器要求来源及纳入审核通过，措施另需目录认可和非空条件。独立复核待完成的措施需提供真实的 `review` 对象，包括 `reviewer, reviewed_at, reason`。该映射的生效时间不会早于复核时间。保留原始研究对象、结局、出处和审核状态。代码无法鉴定人工签核的真实性。

默认离线。若获准使用模型端点，先在 `agent/.env` 配置兼容 OpenAI 的 `LLM_BASE_URL, LLM_MODEL, LLM_API_KEY`，再显式添加 `--llm`。调用前须自行完成脱敏。模型只收到入选区域有关的特征贡献、概率、证据卡及其适用事实、核查选项和对应的事件叙述。模型从现有选项中选择首查项并摘录原文，疑似反例可暂缓相应措施。程序核对事件与卡片的对应关系和逐字引文。无引文、错误编号、越权字段或接口故障均回退到规则。逐字命中不能保证语义判断正确，结果和报告中的短引文均需人工核对。

## 5. 如何解读验证结果

`backtest` 对每个目标期重新拟合，并在单独的 `evaluation.json` 内用实际结果评分。A-S0 固定状态为零，A-S1 只允许额外波动，A-S2 允许跨期记忆，也可能估得零持续性。`state_mean_zero` 是同次 A-S2 的解释对照。`mean_density` 只用于排序，没有 Brier 分数。`summary` 给出总命中和各期指标的等权平均。无阳性期不计算 AP 与召回。情境中调入和调出的真实高风险数均相对于同次均值置零名单。

`summary` 同时给出密度 MAE、RMSE、逐期 R²、计数预测对数评分、95% 计数区间覆盖率及按面积换算的平均区间宽度。每项先在各期独立计算，再等权平均。真实密度为常数的时期不计算 R²。汇总命中数相同也可能有不同名单和概率质量。可按 `periods[].parameters` 逐期核对动态模型实际选中的参数，并从 `periods[].metrics` 对照同一期的收益和损失。

自动测试覆盖时点、重复记录、概率复算、缺证和冲突、规则回退、工程反馈和网页操作。独立留出期的预测增益、专家盲评的首查适当性和干预后的安全效果需要分别检验。
