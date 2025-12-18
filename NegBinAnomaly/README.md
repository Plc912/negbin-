# 负二项分布时间序列异常检测 MCP 工具

作者：庞力铖

邮箱：3522236586@qq.com

GitHub：

基于负二项分布的时间序列异常检测工具，专门针对**过离散的计数时序数据**（方差 > 均值）进行异常检测，如订单量、访问次数、错误计数等。本工具封装为MCP（Model Context Protocol）服务器，可与支持MCP的AI助手集成使用。

## 项目简介

负二项分布是一种离散概率分布，非常适合用于描述过离散的计数数据分布特征。相比泊松分布，负二项分布能更好地拟合方差大于均值的实际计数数据。

**适用场景：**

- 电商平台订单量异常检测（高峰期/促销期）
- 网站访问次数异常监控
- API调用次数异常识别
- 系统错误计数异常检测
- 用户行为计数异常（点击、浏览、购买等）
- 其他过离散计数时序数据的异常检测

**为什么使用负二项分布？**

- ✅ **处理过离散**：当数据方差 > 均值时，负二项分布比泊松分布更准确
- ✅ **两参数灵活性**：通过n（成功次数）和p（成功概率）两个参数，可以拟合更广泛的分布形态
- ✅ **实际业务场景**：订单量、访问量等实际数据往往呈现过离散特征

## 核心特性

- ✅ **基于负二项分布**：专门针对过离散计数数据优化
- ✅ **智能数据格式转换**：支持任意格式数据集，AI自动转换为标准格式
- ✅ **日志数据支持**：自动识别并转换日志格式为计数时序（如HDFS日志）
- ✅ **异步任务管理**：支持后台训练和检测，实时查询进度
- ✅ **灵活的数据输入**：支持CSV、TXT、日志等多种格式
- ✅ **模型持久化**：可保存和加载训练好的模型
- ✅ **详细的检测结果**：返回异常标签、异常分数、概率值、离散度比率等
- ✅ **MCP协议封装**：可与Claude等AI助手无缝集成

## 安装依赖

```bash
pip install -r requirements.txt
```

### 1. 启动MCP服务器

```bash
python negbin_mcp_server.py
```

服务器将在端口 `2251` 上启动（使用SSE传输）。

### 2. 使用MCP工具

服务器提供以下MCP工具：

#### 2.1 训练模型 (`negbin_train`)

训练负二项分布异常检测模型：

**参数：**

- `csv`: CSV文件路径（与 `txt`二选一）- 支持任意格式
- `txt`: TXT文件路径（与 `csv`二选一）
- `value_column`: CSV中的数值列名，默认 `"value"`
- `window_size`: 滑动窗口大小，默认 `50`
- `threshold_percentile`: 异常阈值百分位数（0-1），默认 `0.01`（1%）
- `nrows`: 可选，仅加载前n行
- `save`: 可选，保存模型的路径
- `auto_convert`: 是否自动转换数据格式，默认 `True`

**返回：**

```json
{
  "status": "queued",
  "task_id": "uuid",
  "type": "train"
}
```

**示例：**

```python
# 从CSV训练
negbin_train(csv="orders.csv", value_column="order_count", save="model.pkl")

# 从TXT训练
negbin_train(txt="data.txt", window_size=100, save="model.pkl")
```

#### 2.2 异常检测 (`negbin_detect`)

使用已训练的模型进行异常检测：

**参数：**

- `model_path`: 模型文件路径（必需）
- `csv`: CSV文件路径（与 `txt`二选一）- 支持任意格式
- `txt`: TXT文件路径（与 `csv`二选一）
- `value_column`: CSV中的数值列名，默认 `"value"`
- `nrows`: 可选，仅加载前n行
- `limit`: 返回数据点数量限制，默认 `1000`
- `save_result`: 可选，保存检测结果的CSV路径
- `auto_convert`: 是否自动转换数据格式，默认 `True`

**返回：**

```json
{
  "status": "queued",
  "task_id": "uuid",
  "type": "detect"
}
```

**检测结果包含：**

- `total_points`: 总数据点数
- `anomaly_count`: 异常点数量
- `anomaly_rate`: 异常率
- `anomaly_indices`: 异常点索引列表
- `predictions`: 异常标签数组（0=正常，1=异常）
- `scores`: 异常分数数组（负对数似然）
- `cdf_values`: 累积概率值数组
- `model_params`: 模型参数
  - `n`: 负二项分布的成功次数参数
  - `p`: 负二项分布的成功概率参数
  - `mean`: 分布均值
  - `variance`: 分布方差
  - `dispersion_ratio`: 离散度比率（方差/均值）
  - `threshold_low`: 下界阈值
  - `threshold_high`: 上界阈值

**示例：**

```python
# 检测异常并保存结果
negbin_detect(model_path="model.pkl", csv="test_data.csv", save_result="result.csv")
```

#### 2.3 任务管理

**列出所有任务 (`list_tasks`)**

```python
list_tasks()
```

**获取任务详情 (`get_task`)**

```python
get_task(task_id="uuid")
```

**取消任务 (`cancel_task`)**

```python
cancel_task(task_id="uuid")
```

**清除已完成任务 (`clear_tasks`)**

```python
clear_tasks()
```

## 数据格式

### 智能数据格式转换

**现在支持任意格式的数据集！** AI会自动识别并转换为标准格式。

#### 支持的数据格式

**1. 标准格式**

包含 `time`和 `value`列的CSV文件：

```csv
time,value
2024-01-01 00:00:00,45
2024-01-01 01:00:00,52
2024-01-01 02:00:00,150
...
```

**2. 自定义列名格式**

任意列名，AI会自动识别：

```csv
order_date,order_count,shop_id
2024-01-01,120,S001
2024-01-02,135,S001
2024-01-03,89,S001
...
```

**3. 中文列名格式**

支持中文列名：

```csv
日期,销售额,店铺
2024-01-01,120,店铺A
2024-01-01,135,店铺A
```

**4. 无时间列格式**

如果没有时间列，AI会自动生成序列号：

```csv
count,region
45,A
52,A
150,A
```

#### 转换规则

**时间列识别**：

- 列名包含：`time`, `timestamp`, `date`, `datetime`, `时间`, `日期`
- 或数据可以解析为日期格式
- 如果找不到，自动生成序列号（0, 1, 2, ...）

**数值列识别**：

- 优先查找列名包含：`value`, `count`, `num`, `amount`, `quantity`, `数值`, `计数`, `数量`
- 然后查找数值类型的列
- 最后选择第一个非时间列

#### 使用方法

```python
# 自动转换（默认开启）
negbin_train(csv="任意格式.csv", auto_convert=True, save="model.pkl")

# 手动指定数值列
negbin_train(csv="data.csv", value_column="order_count", auto_convert=True)

# 关闭自动转换（仅接受标准格式）
negbin_train(csv="data.csv", auto_convert=False)
```

**详细使用指南**：请参阅相关文档

### 5️⃣ 日志格式

支持原始日志数据，自动转换为计数时序：

```csv
LineId,Date,Time,Pid,Level,Component,Content,EventId
1,081109,203615,148,INFO,dfs.DataNode,PacketResponder...,E10
2,081109,203807,222,INFO,dfs.DataNode,PacketResponder...,E10
```

**处理方式**：

- 自动识别日志格式（基于EventId、Level、Component等列）
- 按时间窗口聚合日志数量
- 转换为time + value格式

**使用示例**：

```python
# 加载HDFS日志，按5分钟窗口聚合
negbin_train(
    csv="HDFS_2k.log_structured.csv",
    time_window="5min",
    save="model.pkl"
)
```

**详细说明**：请参阅 [`日志数据支持说明.md`](日志数据支持说明.md)

### CSV格式

CSV文件包含整数计数列（默认列名为 `value`），可选包含时间戳列：

```csv
timestamp,value
2024-01-01 00:00:00,45
2024-01-01 01:00:00,52
2024-01-01 02:00:00,150
...
```

**注意：** 数值必须是非负整数（计数数据）。

### TXT格式

TXT文件每行为空格分隔的整数计数值：

```
45 52 150 42 48
51 49 47 203 45
...
```

## 工作原理

### 负二项分布介绍

负二项分布有两个关键参数：

- **n（成功次数）**：控制分布的形状
- **p（成功概率）**：控制分布的尺度

概率质量函数：

```
P(X = k) = C(k+n-1, k) * p^n * (1-p)^k
```

分布特性：

- **均值**：μ = n(1-p)/p
- **方差**：σ² = n(1-p)/p²
- **离散度**：方差/均值 = 1/p > 1（过离散）

### 参数估计方法

本工具使用**矩估计法**（Method of Moments）估计参数：

给定样本均值 μ 和方差 σ²：

- p = μ / σ²
- n = μ² / (σ² - μ)

**适用条件**：σ² > μ（过离散）

如果数据方差≈均值，说明不存在过离散现象，应考虑使用泊松分布。

### 异常检测方法

1. **训练阶段**：

   - 加载训练数据（非负整数计数值）
   - 计算样本均值和方差
   - 验证过离散性（σ² > μ）
   - 使用矩估计法拟合负二项分布参数n和p
   - 根据 `threshold_percentile`计算异常阈值
2. **检测阶段**：

   - 计算每个数据点的累积概率 CDF(x)
   - 如果 CDF(x) < threshold_percentile 或 CDF(x) > (1 - threshold_percentile)，标记为异常
   - 计算异常分数（负对数似然）

### 异常分数计算

异常分数 = -log(PMF(x) + ε)

其中 PMF(x) 是概率质量函数值，ε 是避免log(0)的小常数。分数越高，表示越异常。

## 参数调优

### window_size（窗口大小）

- **较小值（如20-50）**：适用于快速变化的计数数据，模型更敏感
- **较大值（如100-200）**：适用于平稳的计数数据，模型更稳定
- **建议**：根据数据特性调整，通常50是一个好的起点

### threshold_percentile（阈值百分位数）

- **较小值（如0.001-0.01）**：更严格，只标记极端异常
- **较大值（如0.05-0.1）**：更宽松，标记更多可疑点
- **建议**：
  - 故障检测：使用0.01（1%）
  - 预警系统：使用0.05（5%）
  - 业务监控：使用0.02-0.03（2-3%）

## 使用示例

### 完整工作流程

```python
# 1. 训练模型
train_result = negbin_train(
    csv="order_counts.csv",
    value_column="order_count",
    window_size=50,
    threshold_percentile=0.01,
    save="order_model.pkl"
)

# 2. 检查训练进度
task_status = get_task(task_id=train_result["task_id"])
print(f"训练进度: {task_status['progress'] * 100}%")

# 3. 训练完成后，进行异常检测
detect_result = negbin_detect(
    model_path="order_model.pkl",
    csv="test_orders.csv",
    value_column="order_count",
    save_result="anomaly_results.csv"
)

# 4. 获取检测结果
detection = get_task(task_id=detect_result["task_id"])
if detection["status"] == "succeeded":
    details = detection["result"]["detection_details"]
    print(f"检测到 {details['anomaly_count']} 个异常点")
    print(f"异常率: {details['anomaly_rate'] * 100:.2f}%")
    print(f"离散度比率: {details['model_params']['dispersion_ratio']:.2f}")
    print(f"异常索引: {details['anomaly_indices']}")
```

## 环境变量配置

- `NEGBIN_MAX_CONCURRENT`: 最大并发任务数，默认 `4`

```bash
# Linux/Mac
export NEGBIN_MAX_CONCURRENT=8

# Windows
set NEGBIN_MAX_CONCURRENT=8
```

## 注意事项

1. **数据要求**：

   - 必须是非负整数（计数数据）
   - 必须满足过离散条件（方差 > 均值）
   - 建议训练数据量 ≥ window_size
2. **过离散性验证**：

   - 如果训练时提示"数据方差应大于均值"，说明数据不满足过离散条件
   - 此时应考虑使用泊松分布或其他方法
3. **性能优化**：

   - 对于大数据集，使用 `nrows`参数限制加载量
   - 检测时使用 `limit`参数限制返回数据量
   - 通过环境变量调整并发任务数
4. **模型保存**：

   - 模型使用pickle序列化
   - 确保保存路径有写权限
   - 模型文件包含所有必要参数

## 负二项分布 vs 泊松分布

| 特性           | 负二项分布                   | 泊松分布     |
| -------------- | ---------------------------- | ------------ |
| 方差与均值关系 | 方差 > 均值（过离散）        | 方差 = 均值  |
| 参数数量       | 2个（n, p）                  | 1个（λ）    |
| 灵活性         | 高                           | 低           |
| 适用场景       | 实际业务数据（订单、访问等） | 理想随机事件 |
| 拟合难度       | 中等                         | 简单         |

**建议**：

- 先计算数据的均值和方差
- 如果 方差/均值 > 1.5，使用负二项分布
- 如果 方差/均值 ≈ 1，使用泊松分布

## 实际应用案例

### 案例1：电商订单量异常检测

**场景**：某电商平台每小时订单量，需要检测促销期、系统故障等导致的异常订单量。

**特点**：

- 订单量呈现明显的过离散特征（方差远大于均值）
- 存在自然的高峰和低谷（白天vs夜间）
- 促销活动会导致订单量暴增

**使用方法**：

```python
negbin_train(csv="hourly_orders.csv", value_column="order_count", 
             threshold_percentile=0.02, save="order_model.pkl")
```

### 案例2：API调用次数监控

**场景**：监控API每分钟调用次数，检测DDoS攻击、服务异常等。

**特点**：

- 调用次数为计数数据
- 正常情况下有一定的随机性
- 攻击时会出现异常高值

**使用方法**：

```python
negbin_train(csv="api_calls.csv", value_column="call_count",
             threshold_percentile=0.01, save="api_model.pkl")
```

### 案例3：错误日志计数异常

**场景**：系统每小时错误日志数量，检测系统故障。

**特点**：

- 错误数量通常较小
- 故障时会突然增多
- 过离散特征明显

**使用方法**：

```python
negbin_train(csv="error_counts.csv", value_column="error_count",
             threshold_percentile=0.05, save="error_model.pkl")
```

## 技术栈

- **Python 3.11+**
- **numpy**: 数值计算
- **pandas**: 数据处理
- **scipy**: 负二项分布拟合和统计计算
- **fastmcp**: MCP服务器框架
