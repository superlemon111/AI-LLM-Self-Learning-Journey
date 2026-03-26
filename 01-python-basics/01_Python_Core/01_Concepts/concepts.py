# -*- coding: utf-8 -*-
"""
模块1 - Python核心语法：AI开发高频场景实操
覆盖：数据类型、控制流、推导式/生成器、函数/装饰器、类、异常处理、模块
"""
import time

# --- 1. 数据类型 ---
LR = 0.001          # float: 学习率
EPOCHS = 10         # int:   训练轮次
MODEL_NAME = "clf"  # str:   模型标识
IS_TRAINED = False  # bool:  训练状态标记

sample = {"features": [0.2, 0.8], "label": 1}           # dict: 单条样本
dataset = [                                                # list[dict]: 数据集
    {"features": [0.1, 0.2], "label": 0},
    {"features": [0.8, 0.9], "label": 1},
    {"features": [0.4, 0.5], "label": 0},
    {"features": [],         "label": 0},                  # 空特征(无效)
    {"features": [0.3, 0.7], "label": -1},                 # 非法标签(无效)
]
model_config = {"lr": 0.001, "batch_size": 32, "optimizer": "adam"}  # dict: 超参配置
VALID_LABELS = {0, 1}   # set:   合法标签(去重/快速查找)
INPUT_SHAPE = (2,)      # tuple: 输入维度(不可变)

# --- 2. 控制流 ---
def filter_valid_samples(dataset):
    """过滤空特征/非法标签的样本，返回有效数据集"""
    valid_data = []
    for s in dataset:
        if not s["features"] or s["label"] not in VALID_LABELS:
            continue  # 跳过无效样本
        valid_data.append(s)
    return valid_data

def train_loop(dataset, epochs, lr):
    """模拟训练循环: loss逐步下降, 低于阈值提前停止(Early Stopping)"""
    initial_loss = 1.0
    for epoch in range(1, epochs + 1):
        loss = initial_loss / epoch  # 模拟loss下降: 1.0, 0.5, 0.33 ...
        print(f"  Epoch {epoch:2d} | Loss: {loss:.4f} | LR: {lr}")
        if loss < 0.15:
            print("  -> Loss < 0.15, 提前停止")
            break

# --- 3. 推导式 / 生成器 ---
def demo_comprehensions(dataset):
    """推导式 vs 生成器对比"""
    # 列表推导式: 一行筛选, 结果全部载入内存
    valid = [s for s in dataset if s["label"] in VALID_LABELS and s["features"]]
    print(f"  推导式筛选: {len(valid)}条有效 / {len(dataset)}条总计")
    print(f"  有效样本: {valid}")
    # 生成器表达式: 惰性求值, 大数据集不爆内存
    label_sum = sum(s["label"] for s in valid)
    print(f"  生成器求标签和: {label_sum}")

    # 带运算的推导式: 提取首特征
    first_features = [s["features"][0] for s in valid]
    print(f"  提取首特征: {first_features}")

    return valid

# --- 4. 函数 / 装饰器 ---
def timer(func):
    """装饰器: 统计函数执行耗时"""
    def wrapper(*args, **kwargs):  # *args打包位置参数, **kwargs打包关键字参数
        start = time.time()
        result = func(*args, **kwargs)  # 解包还原, 调用原函数
        print(f"  [{func.__name__}] 耗时: {time.time()-start:.4f}s")
        return result
    return wrapper

def normalize(features):
    """Min-Max归一化(含除零保护)"""
    min_f, max_f = min(features), max(features)
    if min_f == max_f:
        return [0.0] * len(features)
    return [(x - min_f) / (max_f - min_f) for x in features]

def evaluate(predictions, labels):
    """返回多个值: 准确率 + 错误数"""
    correct = sum(p == l for p, l in zip(predictions, labels))
    accuracy = correct / len(labels) if labels else 0.0
    errors = len(labels) - correct
    return accuracy, errors  # 调用方: acc, err = evaluate(...)

@timer
def timed_train(dataset, epochs, lr):
    """带耗时统计的训练（装饰器实战）"""
    train_loop(dataset, epochs, lr)

# --- 5. 类与对象 ---
class SimpleClassifier:
    """极简二分类器"""

    def __init__(self, lr=0.001, epochs=10):
        self.lr = lr
        self.epochs = epochs
        self.weights = None  # 训练前无权重

    def train(self, dataset):
        dim = len(dataset[0]["features"])
        self.weights = [0.1] * dim
        train_loop(dataset, self.epochs, self.lr)

    def predict(self, features):
        if self.weights is None:
            raise ValueError("模型未训练, 请先调用 train()")
        score = sum(w * f for w, f in zip(self.weights, features))
        print(f"  预测输入: {features} | 权重: {self.weights} | 得分: {score:.4f}")
        return 1 if score > 0.5 else 0
        

    def __call__(self, features):       # model(x) 等价于 model.predict(x)
        return self.predict(features)

    def __len__(self):                   # len(model) -> 参数量
        return len(self.weights) if self.weights else 0

    def __repr__(self):                    # 返回格式化字符串
        return f"SimpleClassifier(lr={self.lr}, epochs={self.epochs}, params={len(self)})"


class RegularizedClassifier(SimpleClassifier):
    """继承: 带正则化的分类器"""

    def __init__(self, lr=0.001, epochs=10, reg_strength=0.01):
        super().__init__(lr, epochs)  # 复用父类初始化
        self.reg_strength = reg_strength

    def __repr__(self):
        return (f"RegularizedClassifier(lr={self.lr}, epochs={self.epochs}, "
                f"reg={self.reg_strength})")

# --- 6. 异常处理 ---
class DataFormatError(Exception):              # 自定义异常(必须继承Exception)
    pass

def validate_sample(sample, expected_dim):
    """校验样本格式, 不合格则 raise"""
    if "features" not in sample or "label" not in sample:
        raise DataFormatError("样本缺少 features 或 label 字段")
    if len(sample["features"]) != expected_dim:
        raise DataFormatError(
            f"特征维度应为{expected_dim}, 实际为{len(sample['features'])}")

def safe_predict(model, features):
    """安全预测: try-except-else-finally 全流程"""
    try:
        pred = model.predict(features)
    except ValueError as e:
        print(f"  [FAIL] 预测失败: {e}")
        pred = None
    except TypeError as e:
        print(f"  [FAIL] 特征类型错误: {e}")
        pred = None
    else:
        print(f"  [OK] 预测结果: {pred} | 输入: {features}")
    finally:
        print(f"  [END] 预测流程结束")
    return pred

# --- 7. 模块与包(概念演示, 详见 concepts.md) ---
# import numpy as np           # 导入第三方库
# from utils import normalize  # 导入自定义模块
# 本文件可被导入: from concepts import SimpleClassifier

# --- 测试入口 ---
if __name__ == "__main__":
    print("\n[1] 数据过滤")
    valid_ds = filter_valid_samples(dataset)
    print(f"  有效样本: {len(valid_ds)} / {len(dataset)}")

    print("\n[2] 推导式 / 生成器")
    demo_comprehensions(dataset)

    print("\n[3] 归一化")
    raw = [0.2, 0.8, 0.5]
    print(f"  {raw} -> {normalize(raw)}")
    print(f"  {[2.0]*3} -> {normalize([2.0]*3)}")

    print("\n[4] 装饰器计时")
    timed_train(valid_ds, EPOCHS, LR)

    print("\n[5] 类: 训练 / 预测 / __call__")
    clf = SimpleClassifier(lr=0.01, epochs=5)
    clf.train(valid_ds)
    print(f"  {valid_ds}")
    print(f"  {clf}")
    print(f"  len(clf) = {len(clf)}")
    print(f"  clf([0.9, 0.8]) = {clf([0.9, 0.8])}")

    print("\n[6] 继承")
    reg_clf = RegularizedClassifier(lr=0.01, epochs=5, reg_strength=0.05)
    print(f"  {reg_clf}")

    print("\n[7] 异常处理")
    safe_predict(clf, [0.2, 0.3])      # 正常
    safe_predict(clf, None)             # TypeError
    new_clf = SimpleClassifier()
    safe_predict(new_clf, [0.1, 0.2])  # ValueError: 未训练

    print("\n[7.1] 自定义异常")
    try:
        validate_sample({"features": [0.1], "label": 0}, expected_dim=2)
    except DataFormatError as e:
        print(f"  捕获: {e}")

    print("\n[7.2] assert 断言")
    assert len(valid_ds) > 0, "有效数据集不能为空"
    print(f"  通过, 有效数据 {len(valid_ds)} 条")