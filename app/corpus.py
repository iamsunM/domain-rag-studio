from __future__ import annotations

"""
Curated dual-domain knowledge corpora designed for production RAG engineering & ablation benchmarking:
1. `medical`: Drug manuals & clinical specifications (药品标识 / 适应症 / 禁忌症 / 用法用量 / 相互作用)
2. `industrial`: Semiconductor & smart manufacturing equipment manuals (机型 / 模块 / 告警码 / 根因 / 排查步骤 / 安全红线)

Each document carries:
- `doc_id`, `domain`, `entity_code` (exact drug name or alarm/machine code)
- `allowed_roles`: Pre-retrieval RBAC ACL (`["standard", "expert"]` vs `["expert"]` for restricted craft/clinical docs)
- `markdown`: Structured headings + Markdown tables to demonstrate why fixed-length chunking breaks tables/rules.
"""

INITIAL_KB_VERSIONS = {
    "medical": "med-kb-v2.1",
    "industrial": "ind-kb-v1.4",
}

MEDICAL_DOCUMENTS: list[dict] = [
    {
        "doc_id": "MED-DRUG-001",
        "domain": "medical",
        "title": "阿莫西林胶囊说明书（β-内酰胺类青霉素抗生素）",
        "entity_code": "阿莫西林胶囊",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 药品标识
通用名：阿莫西林胶囊（Amoxicillin Capsules），规格 0.25g / 0.5g，处方药。

## 适应症
适用于敏感菌（不产 β-内酰胺酶菌株）所致的溶血链球菌、肺炎链球菌感染，包括中耳炎、鼻窦炎、咽炎、扁桃体炎等上呼吸道感染，以及急性支气管炎、泌尿生殖道感染。

## 禁忌症
对青霉素类药物过敏者及青霉素皮肤试验阳性患者严禁使用。传染性单核细胞增多症患者应用本品易发生皮疹，应避免使用。

## 用法用量
| 人群 | 常规剂量 | 给药频次 | 每日上限 |
| --- | --- | --- | --- |
| 成人 | 0.5g / 次 | 每 6~8 小时一次 | 不超过 4g |
| 小儿 | 20~40mg/kg | 每 8 小时一次 | 遵医嘱 |

## 药物相互作用
与丙磺舒合用会延缓本品经肾排泄、升高血药浓度；与别嘌醇合用可显著增加皮疹发生率。""",
    },
    {
        "doc_id": "MED-DRUG-002",
        "domain": "medical",
        "title": "布洛芬缓释胶囊说明书（非甾体抗炎镇痛药 NSAIDs）",
        "entity_code": "布洛芬缓释胶囊",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 药品标识
通用名：布洛芬缓释胶囊（Ibuprofen Sustained-Release Capsules），规格 0.3g，OTC 甲类。

## 适应症
用于缓解轻至中度疼痛（如头痛、关节痛、偏头痛、牙痛、肌肉痛、神经痛、痛经），也用于普通感冒或流行性感冒引起的发热退烧。

## 禁忌症
活动期消化道溃疡出血患者禁用；对阿司匹林或其他非甾体抗炎药诱发哮喘、荨麻疹或过敏反应者禁用；孕妇及哺乳期妇女禁用；严重肝肾功能不全或重度心力衰竭患者禁用。

## 用法用量
成人一次 1 粒（0.3g），一日 2 次（早晚各一次），须整粒吞服，不得打开或溶解后服用。用于解热连续使用不超过 3 天，用于止痛不超过 5 天。

## 不良反应与警示
常见胃肠道不适、烧心、反酸、恶心，建议餐后服用以减轻胃黏膜刺激；服药期间不得饮酒或含有酒精的饮料。""",
    },
    {
        "doc_id": "MED-DRUG-003",
        "domain": "medical",
        "title": "奥美拉唑肠溶胶囊说明书（质子泵抑制剂 PPI）",
        "entity_code": "奥美拉唑肠溶胶囊",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 药品标识
通用名：奥美拉唑肠溶胶囊（Omeprazole Enteric-Coated Capsules），规格 20mg。

## 适应症
适用于胃溃疡、十二指肠溃疡、应激性溃疡、反流性食管炎及卓-艾综合征，专门缓解胃酸过多引起的胃灼热、反酸和上腹痛。

## 禁忌症
对本品过敏者、严重肾功能不全者及婴幼儿禁用。

## 用法用量
推荐早餐前 30 分钟整粒吞服，不可嚼碎（避免破坏肠溶衣导致胃酸失活）。反流性食管炎成人常规一次 20mg，一日 1~2 次，疗程 4~8 周。

## 药物相互作用
本品抑制 CYP2C19 酶，避免与氯吡格雷联用，否则会显著降低氯吡格雷的抗血小板活性、增加心血管血栓风险。""",
    },
    {
        "doc_id": "MED-DRUG-004",
        "domain": "medical",
        "title": "盐酸二甲双胍缓释片说明书（口服降糖药）",
        "entity_code": "二甲双胍缓释片",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 药品标识
通用名：盐酸二甲双胍缓释片（Metformin Hydrochloride Extended-Release Tablets），规格 0.5g。

## 适应症
用于单纯饮食控制及体育锻炼治疗无效的 2 型糖尿病患者，尤其是肥胖伴高胰岛素血症者的一线基础控糖用药。

## 禁忌症
严重肾功能不全（eGFR < 30 mL/min/1.73m²）禁用；急慢性代谢性酸中毒（含糖尿病酮症酸中毒）禁用；接受血管内注射碘化造影剂检查前后 48 小时内需暂停使用以防乳酸酸中毒。

## 用法用量
通常随晚餐整片吞服，起始剂量每日一次 0.5g，根据血糖监测每 1~2 周递增 0.5g，最大推荐剂量为每日 2.0g。

## 不良反应
初期常见轻度腹泻、恶心、腹胀及金属味觉，随餐服用可明显减轻胃肠道反应；长期服用需定期监测血清维生素 B12 水平。""",
    },
    {
        "doc_id": "MED-DRUG-005",
        "domain": "medical",
        "title": "氯雷他定片说明书（第二代抗组胺抗过敏药）",
        "entity_code": "氯雷他定片",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 药品标识
通用名：氯雷他定片（Loratadine Tablets），规格 10mg，非嗜睡型抗过敏药。

## 适应症
用于缓解过敏性鼻炎有关的症状，如喷嚏、流涕、鼻痒、鼻塞以及眼部痒及烧灼感；也用于缓解慢性荨麻疹、瘙痒性皮肤病及其他过敏性皮肤病。

## 禁忌症
对本品成分过敏者禁用；2 岁以下儿童不建议使用片剂。严重肝功能损伤患者需减量（隔日 10mg）。

## 用法用量
成人及 12 岁以上儿童：一日 1 次，一次 1 片（10mg）。因其几乎不透过血脑屏障，嗜睡副作用远低于第一代扑尔敏。""",
    },
    {
        "doc_id": "MED-DRUG-006",
        "domain": "medical",
        "title": "头孢克肟分散片说明书（第三代头孢菌素）",
        "entity_code": "头孢克肟分散片",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 药品标识
通用名：头孢克肟分散片（Cefixime Dispersible Tablets），规格 0.1g，处方药。

## 适应症
适用于对头孢克肟敏感的链球菌、肺炎球菌、大肠杆菌引起的支气管炎、肺炎、肾盂肾炎、膀胱炎、胆囊炎及中耳炎。

## 禁忌症
对头孢菌素类抗生素有过敏史者禁用；对青霉素过敏性休克史患者慎用或禁用。服药期间及停药后 7 天内严禁饮酒，防止双硫仑样反应风险。

## 用法用量
成人及体重 30kg 以上儿童：每次 0.1g（1 片），一日 2 次，可直接温水吞服或分散于温水中口服。""",
    },
    {
        "doc_id": "MED-CLINIC-007",
        "domain": "medical",
        "title": "内部医护临床高危药物拦截规范（仅医护专家权限）",
        "entity_code": "高危处方拦截规范",
        "allowed_roles": ["expert"],
        "markdown": """## 权限说明
本文档仅面向内部执业医师与药师团队（RBAC: expert），严禁向 C 端普通患者直接透出内部审计阈值。

## 高危联合用药拦截清单
| 药物组合 | 临床风险等级 | 系统处置动作 |
| --- | --- | --- |
| 奥美拉唑 + 氯吡格雷 | P0 严重相互作用 | 强制拦截并推荐换用泮托拉唑 |
| 二甲双胍 + 碘造影剂 | P0 乳酸酸中毒风险 | 自动生成停药 48 小时随访工单 |
| 华法林 + 布洛芬 | P0 消化道出血风险 | 阻断自动发药并转临床药师复核 |""",
    },
]

INDUSTRIAL_DOCUMENTS: list[dict] = [
    {
        "doc_id": "IND-WB-4021",
        "domain": "industrial",
        "title": "引线键合机（Wire Bonder）告警 WB-ERR-4021：超声能量异常与虚焊排查手册",
        "entity_code": "WB-ERR-4021",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 告警标识与影响范围
告警码：WB-ERR-4021（Ultrasonic Impedance Out of Spec），适用机型：KNeXt-WB800 / WB900 系列高速引线键合机，严重等级：CRITICAL（触发机台停机保护）。

## 故障现象与典型根因
现场表现为焊球虚焊、金丝/铜丝拉断（NSOP / Non-Stick On Pad）或超声换能器阻抗漂移超过 ±15%。常见根因包括：劈刀（Capillary）磨损超寿命、劈刀安装扭矩不足、超声变幅杆松动或引线框架表面氧化污染。

## 标准排查步骤
| 步骤 | 检查项 | 合格标准 | 处置动作 |
| --- | --- | --- | --- |
| 1 | 核查劈刀键合次数（Bond Count） | < 1,200,000 次 | 超限则更换新劈刀并执行 Z 轴校准 |
| 2 | 检查劈刀锁紧螺钉扭矩 | 0.25 ± 0.02 N·m | 使用定力矩起子重新紧固 |
| 3 | 执行换能器空载频率扫描（USG Sweep） | 谐振偏移 < 1.5 kHz | 异常则检查变幅杆与换能器接线 |

## 安全红线
严禁在未确认硬件状态前远程强制屏蔽 WB-ERR-4021 告警恢复量产；任何超声功率/压力参数（Recipe）下发调整必须经现场工程师二次确认（Human-in-the-Loop）。""",
    },
    {
        "doc_id": "IND-WB-5012",
        "domain": "industrial",
        "title": "引线键合机告警 WB-ERR-5012：XY 精密运动平台伺服跟随误差超限",
        "entity_code": "WB-ERR-5012",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 告警标识与影响范围
告警码：WB-ERR-5012（XY Stage Servo Following Error），适用机型：WB800 / WB900，严重等级：CRITICAL。

## 故障现象与典型根因
机台高速移动定位时出现机械卡顿、异响或位置编码器反馈偏差超过 5μm。常见根因：直线导轨缺油或混入金属碎屑、光栅尺脏污导致读数丢脉冲、伺服驱动器过热或拖链线缆疲劳断芯。

## 标准排查步骤
1. 先将机台切至维护模式（Local Maintenance），禁止强行连续复位以防撞毁焊头；
2. 检查光栅尺读数头是否有油污/灰尘，使用无尘布蘸取异丙醇（IPA）单向轻拭；
3. 手推 XY 平台检查机械阻力是否均匀，核查自动注油器油位；
4. 导出最近 10 分钟伺服电流与位置误差波形日志，若电流尖峰周期性出现则安排更换拖链线缆。""",
    },
    {
        "doc_id": "IND-SECS-1003",
        "domain": "industrial",
        "title": "SECS/GEM 通信异常 SECS-T3-TIMEOUT：机台与工厂 MES/Host 断连排查指南",
        "entity_code": "SECS-T3-TIMEOUT",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 告警标识与影响范围
告警码：SECS-T3-TIMEOUT（Reply Timeout on HSMS Session），适用平台：KNeXt Equipment Connectivity / EAP 网关，严重等级：MAJOR。

## 故障现象与典型根因
机台向工厂 Host/MES 发送 S6F11（事件上报）或 S1F13（建立通信）后，在 T3 超时时间（默认 45 秒）内未收到 S6F12/S1F14 回复。根因常为：工厂 MES 数据库锁表导致 EAP 阻塞、交换机端口丢包、机台 Device ID / IP 端口配置漂移或防火墙拦截 HSMS 5000 端口。

## 标准排查步骤
1. 在 KNeXt 网关抓包确认 TCP 三次握手与 HSMS Select.req / Select.rsp 是否正常；
2. 核对机台侧与 Host 侧的 `Device ID`、T3/T5/T6/T7/T8 超时参数是否一致；
3. 断连期间确认本地边缘 Outbox 缓存队列正常工作，待网络恢复后按序列号补传 S6F11 历史事件并做幂等去重，防止良率数据丢失。""",
    },
    {
        "doc_id": "IND-VIS-2040",
        "domain": "industrial",
        "title": "视觉对位系统告警 VIS-ERR-2040：PR 模板匹配得分过低（Pattern Recognition Fail）",
        "entity_code": "VIS-ERR-2040",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 告警标识与影响范围
告警码：VIS-ERR-2040（Vision Pattern Recognition Low Score），适用模块：顶视光学对位相机与环形光源系统，严重等级：MAJOR。

## 故障现象与典型根因
晶片（Die）或引线框架定位失败，视觉匹配分数低于 75 分触发停机。常见根因：同轴/环形 LED 光源亮度衰减、镜头积灰失焦、来料批次表面反光率变化，或芯片贴装偏移角超过 ±5° 容差。

## 标准排查步骤
1. 对比当前抓拍图与黄金参考图（Golden Reference），查看直方图灰度均值是否偏移 > 20%；
2. 清洁相机光学镜头并检查光源控制器电流输出；
3. 若为新批次来料颜色差异，需由工艺工程师重新标定光照参数并验证 50 颗连续样品的识别稳定度（得分 > 85）后再切回量产。""",
    },
    {
        "doc_id": "IND-THERM-3108",
        "domain": "industrial",
        "title": "加热台温控告警 THERM-ALM-3108：Workholder 温度波动超差（±3°C）",
        "entity_code": "THERM-ALM-3108",
        "allowed_roles": ["standard", "expert"],
        "markdown": """## 告警标识与影响范围
告警码：THERM-ALM-3108（Heater Block Temperature Drift），适用模块：预热/键合加热台 PID 温控模块，严重等级：MAJOR。

## 故障现象与典型根因
键合区实测温度偏离设定值（如 180°C）超过 ±3°C，易引发焊点金属间化合物（IMC）结合不良。根因包括：热电偶（Thermocouple）接触松动老化、固态继电器（SSR）击穿、或工厂保护气体（N2/Forming Gas）流量异常冲刷导致散热过快。

## 标准排查步骤
1. 使用校准过的外部接触式测温仪核对加热台表面真实温度，判断是热电偶漂移还是加热棒失效；
2. 检查 N2/混合气体流量计是否在 3~5 L/min 正常区间；
3. 核查 PID 控制参数是否被误修改，必要时更换加热棒或热电偶并重新做温度曲线校准。""",
    },
    {
        "doc_id": "IND-RECIPE-9001",
        "domain": "industrial",
        "title": "【机密】高级铜线键合工艺参数调优规范（仅工艺专家 RBAC 权限）",
        "entity_code": "RECIPE-CU-9001",
        "allowed_roles": ["expert"],
        "markdown": """## 权限说明
本文档包含核心客户铜线键合工艺窗口参数（RBAC: expert），严禁向普通产线操作员或无授权账号检索透出。

## 核心工艺安全窗口
| 线径 (mil) | 推荐超声功率 (mA) | 推荐键合压力 (gf) | 保护气体流量 (L/min) |
| --- | --- | --- | --- |
| 0.8 mil Cu | 85 ~ 105 | 18 ~ 24 | 4.0 ± 0.5 |
| 1.0 mil Cu | 100 ~ 125 | 25 ~ 32 | 4.5 ± 0.5 |

## 变更审批要求
调整 Recipe 超出上述基准窗口 ±10% 时，必须经过工艺总监电子签批并先执行 200 颗首件拉力/推力（Wire Pull / Ball Shear）破坏性测试合格后方可放行。""",
    },
]

ALL_CORPORA = {
    "medical": MEDICAL_DOCUMENTS,
    "industrial": INDUSTRIAL_DOCUMENTS,
}
