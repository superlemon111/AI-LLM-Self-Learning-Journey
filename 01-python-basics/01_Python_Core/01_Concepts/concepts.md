# Python 核心语法速查
---

## 1.1 数据类型

| 类型 | 语法示例 | AI 用途 |
|------|----------|---------|
| int / float | `lr = 0.001` | 学习率, 损失值, 权重 |
| bool | `is_converged = False` | 训练终止判断, 样本过滤 |
| str | `model_name = "resnet"` | 模型名称, 日志信息 |
| list | `features = [0.1, 0.8]` | 特征向量, 数据集(有序可变) |
| dict | `config = {"lr": 1e-3}` | 模型配置, 单条样本 |
| set | `unique_labels = {0, 1}` | 类别去重, 特征去重 |
| tuple | `shape = (224, 224, 3)` | 数据维度(不可变) |

---

## 1.2 运算符

```python
# 算术: +  -  *  /  //(整除) %(取余) **(幂)
loss = total_loss / batch_size

# 比较: ==  !=  >  <  >=  <=
if loss < threshold: ...

# 逻辑: and  or  not
if epoch > 5 and loss < 0.01: ...

# 成员: in  not in
if label not in valid_labels: ...
```

---

## 1.3 控制流

```python
# 条件判断
if label == -1:
    skip
elif label == 0:
    neg_count += 1
else:
    pos_count += 1

# for -- 遍历数据集
for sample in dataset:
    train(sample)

# while -- 训练至收敛
while loss > threshold:
    loss = train_one_epoch()

# break/continue
for s in dataset:
    if s["label"] is None:
        continue          # 跳过无标签样本
    if is_converged():
        break             # 收敛就停
```

---

## 1.4 推导式 / 生成器

```python
# 列表推导式 -- 一行完成过滤(结果全部载入内存)
valid = [s for s in dataset if s["label"] in (0, 1)]

# 带运算的推导式
scaled = [(x - min_v) / (max_v - min_v) for x in features]

# 生成器表达式 -- 惰性求值, 百万级样本不爆内存
mean = sum(s["label"] for s in huge_dataset) / len(huge_dataset)

# 区别: [] -> list(立即计算), () -> generator(惰性计算)
```

---

## 1.5 函数

```python
# 基础函数
def normalize(features, method="minmax"):
    ...

# 默认参数 / 可变参数
def train(model, *datasets, lr=0.001, **kwargs):
    ...

# 返回多个值
def evaluate(model, data):
    return loss, accuracy
```

### 装饰器

```python
import time
def timer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} 耗时: {time.time()-start:.4f}s")
        return result
    return wrapper

@timer  # 语法糖, 等价于 train = timer(train)
def train(data): ...
```

---

## 1.6 类与对象

```python
class SimpleClassifier:
    def __init__(self, lr=0.001):   # 初始化
        self.lr = lr
        self.weights = None

    def train(self, data):          # 实例方法
        self.weights = [0.0] * dim

    def predict(self, x):
        return 1 if score > 0 else 0

    def __call__(self, x):          # model(x) 直接调用
        return self.predict(x)

    def __len__(self):              # len(model) -> 参数量
        return len(self.weights) if self.weights else 0
```

### 继承

```python
class DeepClassifier(SimpleClassifier):
    def __init__(self, lr=0.001, depth=3):
        super().__init__(lr)        # 调用父类初始化
        self.depth = depth
```

---

## 1.7 异常处理

```python
# 完整语法
try:
    pred = model.predict(x)
except ValueError as e:      # 捕获特定异常
    print(f"值错误: {e}")
except (TypeError, KeyError): # 捕获多种异常
    print("类型或键错误")
else:                         # try成功才执行
    save(pred)
finally:                      # 无论如何都执行
    cleanup()

# 主动抛出
if data is None:
    raise ValueError("数据集不能为空")

# 自定义异常
class DataFormatError(Exception):
    pass

if len(sample["features"]) != expected_dim:
    raise DataFormatError(f"特征维度应为{expected_dim}, 实际为{len(sample['features'])}")
```

### 高频异常速查

| 异常 | 触发场景 | 典型原因 |
|------|----------|----------|
| IndexError | `dataset[100]` 越界 | 数据集长度不够 |
| KeyError | `config["batch"]` 键不存在 | 键名拼写错误 |
| TypeError | `sum([1, "2"])` 类型混用 | 数据清洗不彻底 |
| ValueError | `int("abc")` 无法转换 | 输入数据格式错误 |
| ZeroDivisionError | `x / 0` | 归一化分母为零 |

---

## 1.8 模块与包

```python
# 导入标准库 / 第三方库
import numpy as np
from torch import nn

# 导入自定义模块
from utils import normalize, filter_samples

# 包结构示例
# my_ai_toolkit/
#   __init__.py          <- 标识这是一个包
#   preprocessing.py     <- 数据预处理
#   models.py            <- 模型定义
#   evaluate.py          <- 评估指标
```

---

## 1.9 调试技巧

```python
# print调试
print(f"epoch={epoch}, loss={loss:.4f}, shape={data.shape}")

# assert断言(不满足直接报错)
assert len(features) == 10, f"期望10维, 实际{len(features)}维"
assert all(isinstance(f, (int, float)) for f in features), "特征含非数值"

# 异常信息解读: 从下往上读 Traceback, 最后一行是错误类型
```