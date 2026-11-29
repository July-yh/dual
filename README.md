# 电动汽车事故风险预测与空间证据辅助决策

本项目面向街道周度道路安全分析。研究主线是估计道路环境和运行条件下的结构风险，识别本地事故历史带来的短期偏离，再结合空间证据和专家知识形成核查任务或候选治理措施。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| [forecasting/](forecasting/) | 当前 TGB-SSM 的四个核心文件，包括月末特征、滚动预测和参数搜索 |
| [agent/](agent/) | Streamlit 页面、空间图与证据包、治理知识草稿、报告校验与相关测试 |
| [docs/](docs/) | [研究框架与整合计划](docs/research-framework.md)及[治理知识库设计](docs/knowledge-base.md) |

当前提交建立统一的代码底座。预测和网页基线可各自运行。网页的离线模型读取仍采用原 MSAB-GWRF 接口。TGB-SSM 预测发布包和智能体接入属于下一阶段，研究计划中的诊断路由与措施审核规则也待实现。

## 运行现有基线

**预测。** 从仓库根目录运行以下命令。将有权使用的街道周面板和邻接表放在 `forecasting/03_data/`，也可用 `--data` 与 `--edges` 指定位置。

```sh
python -m pip install -r forecasting/requirements.txt
python forecasting/02_code/run_asof_tpe.py --trials 24 --workers 3 --output runs/asof_tpe
```

**智能体。** 先在 `agent/files/DATA/` 中准备历史街道面板及 GeoJSON、邻接边表，再在 `agent/model_assets/` 中准备 MSAB-GWRF 离线预测、回测、SHAP 与指标文件。路径和文件名见[原智能体说明](https://github.com/July-yh/risktoanalysis_agent/blob/7cb3c3ce5e334ffb5df37fb7ceaa5e39b90551ed/README.md)。

```sh
cd agent
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517
python -m pytest -q
```

独立用例可以在公开代码上测试，集成用例需要本地研究数据和模型产物。

## 代码来源

- [predictionandgovernance · 33cddff](https://github.com/July-yh/predictionandgovernance/commit/33cddff829027a66b84916d5e9574eed5102683c)
- [risktoanalysis_agent · 7cb3c3c](https://github.com/July-yh/risktoanalysis_agent/commit/7cb3c3ce5e334ffb5df37fb7ceaa5e39b90551ed)

本仓库公开源代码和研究设计。原始事故与空间数据、训练产物和服务密钥由研究人员本地管理。
