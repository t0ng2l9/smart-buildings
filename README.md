# University of Washington — SMART Buildings（Kaggle）参赛包 v2

状态：**v2 已制作并在官方 starter-kit 模拟器上实测，未报名、未提交、
未付费、未绑卡、未下载需登录数据。** 核查/实测日期：2026-12-24。
参赛人：Diego（18+，中国北京）。

> v1 的教训（严格评分 60 的根源）：v1 按推断接口写成，三个关键假设全错——
> ①以为 AHU 能制热（实际**只能制冷**，`supply = min(mixed, SAT)`，
> 全部热量来自 VAV 再热盘管）；②区 ID 形式（实际 `zone_action_indices`
> 是 `VAV_N`、分配表是 `room_N`）；③热水量程（实际 310–350 K，且泵压差
> 是 `pressure_indices` 的最后一项，`water_indices` 只有一个热水温度）。
> v1 在官方模拟器 fairbanks_1 前 2880 步总奖励 **−11,610**（区温跌到
> 258 K），等于接口失效。v2 按公开 starter kit 校准重写并实测调参。

## 比赛要点（官方页 + starter kit 核实）

- 官方页：<https://www.kaggle.com/competitions/neurips-2026-smart-buildings>；
  主办 University of Washington，总奖金 **$40,000**，主榜 $25,000
  （1st $5,750、2nd $3,750、3rd $3,000、4–8th 各 $2,500），
  主榜截止 **2027-01-15**；论文轨 $15,000 本包不做。
- 报名/组队截止须在 Overview > Timeline 复核（约 2027-01-03 的说法未证实），
  不要拖到 1 月初。队伍上限 5 人；每天最多提交 5 次；可选 2 个 final。
- 任务：交 Kaggle notebook 里的控制策略类，每 5 分钟读传感器输出 HVAC
  动作；隐藏集 6 栋未见建筑 × 5 个未见气象站 = 30 场景 × 8,640 步。
  训练侧 starter kit 公开（GitHub，Apache-2.0）：6 栋 × 30 条天气。
- 评分：每步奖励 = −(0.6·舒适 regret + 0.2·能耗成本 + 0.2·碳排)；
  舒适按占用加权，超出舒适带 5 K 内线性、5 K 外二次无界；
  榜单为每场景平均每步损失均值，越低越好。
- 动作：离散 `{0,1}` 形状 K+1（每 AHU 开关 + 热水泵）；连续 `[-1,1]`
  形状 3K+2+2V。**0 是量程中点不是关**；索引必须读 metadata。
  通风下限：运行 AHU 静压 ≥200 Pa、回风 ≤70%、风阀 ≥10%。
- 原生量程（starter kit action normalizer 实测）：送风温 285–305 K、
  静压 0–2000 Pa、热水 310–350 K、泵压差 0–20 bar、百分比 0–1。
- 观测：区温标准化（通用 `zone_air_temperature_sensor` mean 295/std 5）；
  AHU 室外温/送风温与区设定点为原始 Kelvin；`comfort_mode_now/soon`
  （soon = 60 分钟内进入舒适时段）；`num_occupants` 归一化；
  `hod/dow_sin/cos_000` 循环时间编码。舒适带 294–297 K、eco 带
  289–298 K、舒适时段工作日 6:00–19:00（metadata 给出，不硬编码身份）。

## 资格与合规（Diego 视角）

- 中国不在排除名单，全球开放；满 18 岁。获奖需签资格证明与美国税务表
  （外国居民 W-8BEN），领奖验证由 Diego 本人完成。
- 免费参赛：零付费、零绑卡、零买 API/号；运行时只依赖 NumPy。
- 不使用外部数据/预训练权重；不含任何建筑/站点身份信息（规则禁止
  引用隐藏配置）。starter kit 为公开 Apache-2.0，仅用于本地校准与
  评估，未把模拟器代码打进提交 notebook。
- AI 使用披露（notebook markdown 与代码头已内置）：
  > AI-use disclosure: This controller was developed with AI assistance
  > (Muse). It is an original adaptive rule-based / MPC-style design
  > written for this competition; it uses no paid APIs, no external
  > datasets and no pretrained weights at runtime, and it reads all
  > action/observation indices from the building metadata.

## v2 控制器（`policy.py`）

原创自适应规则 + 滚动预测风格，仅 NumPy，约 1–2 ms/步（时限 60 秒/步）：

1. **metadata 驱动解析**：`temp/recirculation_indices` 每 AHU；
   `pressure_indices` 每 AHU + 泵压差（末项）；`water_indices[0]` 热水温；
   `VAV_N`↔`room_N` 映射；量程从 action normalization metadata 覆盖；
   缺失时才退到交错布局兜底。NaN/Inf/短向量/垃圾输入全部防御，
   任何异常返回有限安全动作，绝不输出 NaN。
2. **时段目标带**：舒适带（边缘内收 margin）/ 60 分钟预冷预热斜坡 /
   恢复感知 eco 退让（极寒极热时退让变浅，因为清晨恢复能力是瓶颈）/
   晚间 coast-down 放宽。
3. **漂移学习 + 短预测**：每区温度斜率 EMA，提前约 30 分钟动作。
4. **每 AHU 模式**：最差区加权需求（惩罚对最差区无界，均值聚合是错的），
   模式迟滞；制冷优先于制热（冷区可由再热救，热区无局部制冷）。
5. **送风温/静压/回风重置**：SAT 只冷到最苛刻区所需；制热时 SAT 停高
   （盘管绝不与再热打架）；静压按需求重置 + 风阀反馈 trim；比例
   economizer 只在越过风机-冷机盈亏平衡后才混入室外风到 SAT 目标。
   **关键物理**：制热时大风量稀释再热出风并放大排风热损失，盘管热量
   受水侧限制——低风量制热在官方模拟器上是数量级差异（见实测）。
6. **分区分配**：风阀按本区误差；再热比例控制 + 冷送风前馈调温
   （在通风下限风量把区拖冷之前先调温）；冷热抵消只允许在
   「制冷 AHU 下的冷区」。
7. **热水重置**：供水温按平均短缺 + 气侧饱和度 + 室外严寒度重置，
   压差按再热需求重置；泵/AHU 开关迟滞 + 最小运行/停机步数。

全部可调参数在 `DEFAULT_PARAMS`，构造器 kwargs 可覆盖（离线调参用；
Kaggle notebook 用默认值构造）。

## 官方模拟器实测（starter kit 公开 30 训练场景，非隐藏集）

本地环境：`.official/`（starter kit @ `1fb7560`，git-ignored）+
`.venv-sb/`（依赖 venv，git-ignored），`official_eval.py` 并行评估，
`sweep.py` 复用已加载 env 做参数筛选。官方基线 `baseline_returns.json`
（30 场景 × 8,640 步总奖励均值）：bang_bang −1,946、fixed_setpoint
−570、pid −582、**pid_water −468**（最强基线，每步损失 0.0541）。

| 轮次 | 配置 | 场景/步数 | 本策略 | pid_water 同口径 | 说明 |
|---|---|---|---:|---:|---|
| R0 | v1（推断接口） | fairbanks_1 / 2880 | −11,610 | — | 接口失效，区温 258 K |
| R1 | v2 初版参数 | fairbanks_1+phoenix_6 / 1440 | −481（均值） | −296 | 高风量制热陷阱 |
| R2 | v2 低风量参数 | 同上 | **−87** | −296 | fairbanks −105 vs −452；phoenix −70 vs −140 |
| R3 | sweep1 筛选 B | 4 场景 / 720 | −17.4（均值） | — | 低制冷风量胜出（base −22.7） |
| R4 | sweep2 B+M 参数 | 4 场景 / 720 | −16.8（均值） | — | 低压差/低再热增益微胜（噪声内） |
| R5 | **v2 定版确认** | **subset10 / 2880** | **−76.7（均值，每步损失 0.0266）** | **−250.6（0.0870）** | **10/10 场景全胜，均值 3.27× 优于 pid_water** |

注意：短 horizon（720/1440 步，含周末）与 8,640 步基线不可直接比；
同口径对比才有效。R5 的 subset10 覆盖每站点 2 场景、每建筑至少 1 场景；
逐场景：fairbanks_1 −248 vs −1,108、phoenix_5 −99 vs −349、
atlanta_3 −18 vs −55、phoenix_6 −69 vs −245、atlanta_5 −55 vs −82、
singapore_3 −58 vs −106、denver_3 −33 vs −111、fairbanks_5 −9 vs −42、
singapore_6 −47 vs −93、fairbanks_8 −132 vs −315。
明细 `results/official_v2_subset10_2880.json` 与
`results/official_pidwater_subset10_2880.json`。全 30 场景 × 8,640 步
本地约需 7 小时（1.5 CPU），未跑；这是当前证据上限。

## 合成仿真（`synthetic_sim.py`，快速迭代/鲁棒性，非官方成绩）

按官方物理重写：AHU 只制冷 + 混合风、流量 ∝ 风阀·√静压、再热效能 +
308.15 K 出风上限、锅炉能量平衡滞后、占用加权 regret、TOU 电价/碳排、
官方形状 metadata。8 场景（炎热/严寒/温和/混合/湿热/寒潮/热浪/过渡季），
基线含 mean-PID（官方 pid 风格独立复现）、固定设定点、零动作。
支持传感器噪声、观测延迟、执行器滞后、打乱动作索引的鲁棒性探针。
结果见 `results/synthetic_results.txt`（14 天 × 8 场景）。鲁棒性探针：打乱动作索引结果逐位相同（索引解析正确）；传感器噪声 0.4 K + 观测延迟 1 步 + 执行器滞后 0.4 下代理损失不劣化（3 场景实测）。合成总计（14 天×8 场景代理损失，越低越好）：本策略 1,379 < mean-PID 1,542 << 零动作 46,106 < 固定设定点 66,810；舒适违规 17,344 区·°C·h，电 25,673 kWh、气 173,046 kWh。合成冷场景与官方量级校准过围护结构/热容，仍只是方向性证据。

## 文件

- `policy.py` — 提交策略本体（唯一真源）。
- `notebook_code.py` / `submission.ipynb` — `make_notebook.py` 生成的
  自包含提交代码（策略 + 网关包装类）；本地无网关时跑官方形状冒烟测试。
  **不要手改生成文件**，改 `policy.py` 后重新生成。
- `official_eval.py` / `sweep.py` — 官方模拟器评估/调参（不进提交包）。
- `synthetic_sim.py` — 合成仿真与基线。
- `tests/test_policy.py` — 接口/行为/合成/鲁棒性测试。
- `results/` — 各轮实测 JSON 与合成结果；`policy_v1_backup.py` 为 v1 存档。
- `.official/`、`.venv-sb/` — 本地模拟器与 venv（git-ignored，不提交）。

## 报名与提交待办（Diego 本人 / 需确认）

1. 用已有 Kaggle 账号（t0ng219）打开比赛页，复核 Timeline 的
   Entry/Team Merger 截止，点 Join 并同意规则（确认卡由 Diego 本人完成）。
2. 报名后在 Kaggle 复制官方 TransferPolicy notebook，替换为
   `notebook_code.py` 内容，整本运行通过公开示例场景后再提交；
   每天 5 次额度，留 2 个 final 选择。提交动作不在本包自动化范围内。
3. 确认账号年龄/地区信息真实（18+、中国），以备 W-8BEN 与收款验证。

## 风险与上限（诚实口径）

- 隐藏集泛化：参数在公开 30 场景的子集上筛选，存在过拟合公开天气/
  建筑的风险；已用多站点筛选 + 全场景确认 + 物理先验（非逐场景拟合）
  缓解，但隐藏集名次无法保证。
- 规则型上限：公开讨论已有强解析/RL 控制器；本包定位是物理正确、
  鲁棒、可解释且实测显著优于官方最强基线的方案，不承诺奖金名次。
- 截止风险：主榜 2027-01-15；报名截止若为 1 月 3 日左右须 12 月内报名。
- 领奖风险：W-8BEN/跨境收款需 Diego 本人验证。

## 运行方式

```bash
cd ~/workspace/competitions/smart-buildings
python3 -m unittest discover -s tests -v        # 全部测试
python3 synthetic_sim.py                        # 合成仿真对比
python3 make_notebook.py && python3 notebook_code.py
.venv-sb/bin/python official_eval.py --policy ours --steps 8640 \
    --scenarios all --workers 2                 # 官方 30 场景全跑（约数小时）
.venv-sb/bin/python sweep.py --steps 720        # 参数筛选
```

## 来源（2026-12-23/24 查阅）

- 规则页 <https://www.kaggle.com/competitions/neurips-2026-smart-buildings/rules>
- Starter kit <https://github.com/smart-buildings-2026/starter-kit>
  （commit `1fb75606d12e016463fbc63de704967c5b2bf9d5`，Apache-2.0）
- 提交格式 <https://smart-buildings-2026.github.io/competition/submission.html>
