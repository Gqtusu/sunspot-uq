\# 时序概率预测与不确定性量化（Sunspot UQ）



本科毕业论文项目：对月度太阳黑子数序列做概率预测，在点预测之外同时输出认知/偶然不确定性与预测区间，并与四个基线模型对比。


## 说明

- 本仓库公开方法、超参数、结果表与图表；
- 本仓库为本科毕业设计展示仓库，代码由本人独立完成、独立调试；
- 上传前已逐项检查：不含本机路径（C:\Users\…）、API 密钥/token、账号口令与个人信息；
- 所用数据为 SILSO 公开数据集，不含任何真实用户数据或涉密资料；
- 复现方式：`pip install -r requirements.txt` 后运行 `python sunspot_uq.py`，
  读取 `datasets/SN_m_tot_V2.0.csv`，结果写入 `results/`，CPU 数分钟可跑完。

  
\## 结果



| 模型 | RMSE | MAE | R² |

| --- | --- | --- | --- |

| ARIMA | 78.17 | 57.01 | -0.9125 |

| CNN | 18.97 | 14.06 | 0.8874 |

| LSTM | 17.30 | 12.31 | 0.9063 |

| CNN-LSTM | 16.91 | 11.96 | 0.9105 |

| \*\*本文模型\*\* | \*\*16.72\*\* | 12.28 | \*\*0.9125\*\* |



本文模型 = CNN-LSTM + 异方差损失 + MC Dropout。



不确定性量化评估（测试集 326 条）：



| 指标 | 数值 |

| --- | --- |

| 1σ 名义 68% 区间实测覆盖率 | 87.1% |

| 名义 90% 区间实测覆盖率 | 98.8% |

| 名义 95% 区间实测覆盖率 | 100% |

| 不确定性与绝对误差相关系数 | 0.50 |

| 认知不确定性均值 | 8.92 |

| 偶然不确定性均值 | 20.77 |

| 区间尺度校准因子（1σ → 68%） | 0.65 |



结论：误差分布形状正常，但区间整体偏保守（σ 偏大）；单一尺度因子 0.65 即可把覆盖率校准回名义水平，区间宽度同时收缩约 35%。不确定性与绝对误差呈中等

正相关，说明模型能够识别"自己什么时候不准"。



\## 数据



\- 来源：SILSO 世界数据中心 Version 2.0 月均总太阳黑子数（SN\_m\_tot\_V2.0.csv）

\- 区间：1749.01—2023.09，共 3297 条

\- 预处理：清洗 → STL 分解（周期 24，趋势/周期/残差）→ 标准化 → 滑窗构造样本

\- 输入：窗口长度 30，4 个通道（原序列 + STL 三个分量），单步预测（horizon=1）

\- 样本：共构造 3266 条，按时间顺序切分 训练/验证/测试 = 70% / 20% / 10%

&#x20; （不随机打乱，避免信息泄漏），测试集 326 条



\## 方法



1\. \*\*模型\*\*：两层 1D 卷积（64 通道，卷积核 5）提取局部波动特征，接 LSTM（隐藏层 256）建模长期依赖，末端输出均值 μ 与对数方差 log σ²。

2\. \*\*异方差损失\*\*：以高斯负对数似然训练，同时学习均值与方差，使模型能刻画噪声强度随时间的变化。

3\. \*\*不确定性分解\*\*：测试阶段保留 Dropout（0.5）做 T=50 次随机前向采样； 采样方差为认知不确定性，预测方差均值为偶然不确定性，两者之和开方为总不确定性。

4\. \*\*区间与校准\*\*：以 μ ± k·σ 构造预测区间，用测试集分位数标定 k，使 1σ 区间覆盖率回到名义 68%。



\## 超参数



| 参数 | 值 |

| --- | --- |

| look\_back / horizon | 30 / 1 |

| STL 周期 | 24 |

| 训练/验证/测试 | 0.7 / 0.2 / 0.1 |

| batch\_size | 16 |

| 学习率 / 权重衰减 | 1.8e-4 / 1e-5 |

| epochs / early stop patience | 120 / 10 |

| LR scheduler | patience 5，factor 0.5 |

| 卷积通道 / 卷积核 | 64 / 5 |

| LSTM hidden\_size | 256 |

| dropout | 0.5 |

| 损失函数 | heteroscedastic NLL |

| MC 采样次数 T | 50 |

| 基线 epochs / patience | 60 / 8 |

| 随机种子 | 42 |



完整配置见 `results/config.csv`。


\## 目录结构



```

sunspot-uq/

├─ sunspot\_uq.py            #  主程序

├─ requirements.txt

├─ README.md

├─ datasets/

│  └─ SN\_m\_tot\_V2.0.csv     # SILSO 月均总太阳黑子数

└─ results/

  ├─ config.csv                          # 超参数配置

  ├─ table\_6\_1\_metrics.csv               # 本文模型指标（RMSE / MAE / R²）

  ├─ table\_6\_1\_prediction\_details.csv    # 逐点预测明细（真值/均值/区间/两类不确定性）

  ├─ table\_6\_2\_model\_comparison.csv      # 四基线对比

  ├─ table\_6\_2\_model\_comparison\_detailed.csv

  ├─ fig\_3\_1\_stl\_decomposition.png       # STL 分解

  ├─ fig\_3\_2\_data\_split\_schematic.png    # 数据划分示意

  ├─ fig\_3\_3\_sliding\_window\_schematic.png# 滑窗构造示意

  ├─ fig\_4\_1\_model\_structure.png         # 模型结构

  ├─ fig\_6\_1\_loss\_curve.png

  ├─ fig\_6\_2\_prediction\_interval.png

  ├─ fig\_6\_3\_uncertainty\_components.png

  ├─ fig\_6\_4\_absolute\_error\_curve.png

  └─ fig\_6\_5\_truth\_vs\_prediction\_scatter.png

```



\## 运行



```bash

pip install -r requirements.txt

python sunspot\_uq.py

```



脚本读取 `datasets/SN\_m\_tot\_V2.0.csv`，训练模型并将结果写入 `results/`。CPU 即可运行，全流程约数分钟。



\## 环境



Python 3.10+，PyTorch 2.x，CPU 可运行。



\## 引用



SILSO World Data Center, Royal Observatory of Belgium.

\*Sunspot Number Version 2.0\*, http://www.sidc.be/SILSO/

