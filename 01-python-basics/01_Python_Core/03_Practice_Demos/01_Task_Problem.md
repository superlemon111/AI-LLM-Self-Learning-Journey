# 练习: AI数据管道

> 综合: 数据类型, 控制流, 推导式, 函数/装饰器, 类, 异常处理

## 背景
拿到一批未清洗的样本数据, 走完「验证 -> 清洗 -> 归一化 -> 训练 -> 预测」全流程。

## 需求

### 1. 耗时装饰器 `time_it`
- 打印格式: `{函数名} 耗时: {耗时:.4f}s`
- wrapper必须正确返回原函数的返回值

### 2. 数据清洗函数 `clean_dataset(raw_data)` (@ `time_it`)
- 用列表推导式一行完成过滤:
  - 样本必须包含 `"features"` 和 `"label"` 键
  - `features` 非空
  - `label` 值在 `{0, 1}` 中

### 3. 自定义异常 `PipelineError(Exception)`
- 数据集为空时抛出

### 4. 模型类 `MiniClassifier`
- `__init__(self, lr=0.01)`: 初始化学习率, 权重设为 None
- `train(self, dataset)`: 用生成器表达式算首特征均值作为阈值
- `predict(self, features)`: 未训练则 raise ValueError; 首特征 > 阈值返回1, 否则0
- `__call__`: 调用 predict
- `__repr__`: 返回 `MiniClassifier(lr=..., threshold=...)`

### 5. 管道函数 `run_pipeline(raw_data)` (@ `time_it`)
- 调用 `clean_dataset` -> 空则 raise `PipelineError` -> 训练 -> 预测
- 用 try-except 捕获 PipelineError

### 6. 测试数据

```python
raw_data = [
    {"features": [0.9, 0.1], "label": 1},
    {"features": [0.2, 0.8], "label": 0},
    {"features": [0.7, 0.3], "label": 1},
    {"features": [],          "label": 0},   # 空特征
    {"features": [0.5, 0.5], "label": 2},   # 非法标签
    {"name": "bad_sample"},                   # 缺少字段
]
```

### 预期输出
```
[clean_dataset] 耗时: 0.0000s
  清洗: 3条有效 / 6条原始
  模型: MiniClassifier(lr=0.01, threshold=0.6)
  预测 [0.9, 0.1] -> 1
  预测 [0.1, 0.9] -> 0
[run_pipeline] 耗时: 0.0001s
```