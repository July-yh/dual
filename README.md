# RTSRDA-LLM 区域交通事故风险预测与循证决策

当每期只能调查 K 个区域时，哪些区域下一期最可能达到高风险水平？到这些区域后，应先查什么？

[RTSRDA-LLM](rtsrda/) 用 Tweedie–LightGBM 估计当地交通条件下的基础事故密度，将其纳入泊松状态空间模型，根据本地事故历史更新下一期预警。随后核对当地反复出现的事故、道路条件和研究证据，列出核查事项和候选措施。预测概率、排名和入选名单均由程序计算。

## 从合成案例开始

在仓库根目录执行以下命令。示例使用虚构区域、事件和知识记录，默认离线运行，无需密钥或私有数据。

```sh
python -m pip install -r forecasting/requirements.txt -r agent/requirements.txt
python -m rtsrda demo
python -m streamlit run agent/app.py --server.address 127.0.0.1 --server.port 8517
```

网页默认打开 `runs/demo/report.json`，可切换区域查看预警依据、跨日事故模式、措施适用条件和现场复核表。其他运行生成的 `report.json` 可从侧栏载入。

用同一份示例输入分别生成下一期预警和历史回测，再执行自动测试。

```sh
python -m rtsrda run runs/demo/bundle.json --out runs/release
python -m rtsrda backtest runs/demo/bundle.json --first-target 21 --out runs/backtest
python -m pytest -q tests
```

`run` 生成 `report.json`。`backtest` 按历史发布时点重建预测，将实际结果与评分单独写入 `evaluation.json`。合成案例用于验证流程，不能说明模型在真实道路上的表现。

## 接入研究数据

- [运行说明与数据契约](docs/RTSRDA.md)列出输入格式、北京电动汽车事故研究面板的 `beijing` 转换入口及命令参数。
- [研究框架](docs/research-framework.md)说明模型如何从预警过渡到调查，以及如何区分预测、归因和工程评价。
- [知识库与工程复核](docs/knowledge-base.md)说明如何导入本地知识、判断适用条件和使用复核记录。

**复现月末 TPE 对照时**，请向 `run` 和 `backtest` 传入同一 `--tuning-dir`。省略此项会用输入包内的配置或通用默认值，训练起点和状态候选也可能不同。历史工作簿天气仅能通过回测专用参数显式启用，详见[复现实验](docs/RTSRDA.md#tpe-replay)。

默认由规则生成核查清单。显式使用 `run --llm` 时，程序会把入选区域的相关事故叙述等证据发送到配置的模型端点。先确认数据已脱敏且获准使用该端点。配置示例见 [agent/.env.example](agent/.env.example)。原始记录、真实知识库、复核文件、模型产物和密钥由研究人员本地管理，请勿提交。

## 保留的研究基线

**历史训练和调参。** [forecasting/](forecasting/) 保留原 TGB-SSM 月末特征与 TPE 搜索流程。需另备原始工作簿及邻接表，可通过 `--data` 和 `--edges` 指定。

```sh
python forecasting/02_code/run_asof_tpe.py --trials 24 --workers 3 --output runs/asof_tpe
```

**原智能体。** 在同一网页侧栏选择“MSAB-GWRF 历史基线”。该入口使用原始街道面板、空间文件和离线模型产物，准备方式见[原智能体说明](https://github.com/July-yh/risktoanalysis_agent/blob/7cb3c3ce5e334ffb5df37fb7ceaa5e39b90551ed/README.md)。这些数据与产物不参与新流程。可运行 `python -m pytest -q agent/tests` 检查旧版，部分集成用例需要本地研究数据。

## 代码来源

- [predictionandgovernance · 33cddff](https://github.com/July-yh/predictionandgovernance/commit/33cddff829027a66b84916d5e9574eed5102683c)
- [risktoanalysis_agent · 7cb3c3c](https://github.com/July-yh/risktoanalysis_agent/commit/7cb3c3ce5e334ffb5df37fb7ceaa5e39b90551ed)
