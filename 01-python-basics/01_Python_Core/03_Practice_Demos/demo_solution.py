# -*- coding: utf-8 -*-
"""
练习解答: AI数据管道
覆盖: 装饰器, 推导式, 类(__call__/__repr__), 自定义异常, try-except
"""
import time

# --- 1. 耗时装饰器 ---
def time_it(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)  # 必须保存并return
        print(f"[{func.__name__}] 耗时: {time.time()-start:.4f}s")
        return result
    return wrapper

# --- 2. 数据清洗(列表推导式) ---
@time_it
def clean_dataset(raw_data):
    return [s for s in raw_data
            if "features" in s and "label" in s
            and s["features"]
            and s["label"] in {0, 1}]

# --- 3. 自定义异常 ---
class PipelineError(Exception):
    pass

# --- 4. 模型类 ---
class MiniClassifier:
    def __init__(self, lr=0.01):
        self.lr = lr
        self.threshold = None

    def train(self, dataset):
        self.threshold = sum(s["features"][0] for s in dataset) / len(dataset)

    def predict(self, features):
        if self.threshold is None:
            raise ValueError("模型未训练, 请先调用 train()")
        return 1 if features[0] > self.threshold else 0

    def __call__(self, features):
        return self.predict(features)

    def __repr__(self):
        return f"MiniClassifier(lr={self.lr}, threshold={self.threshold})"

# --- 5. 管道函数 ---
@time_it
def run_pipeline(raw_data):
    clean = clean_dataset(raw_data)
    print(f"  清洗: {len(clean)}条有效 / {len(raw_data)}条原始")

    if not clean:
        raise PipelineError("清洗后数据集为空, 无法训练")

    model = MiniClassifier(lr=0.01)
    model.train(clean)
    print(f"  模型: {model}")

    for test_x in [[0.9, 0.1], [0.1, 0.9]]:
        print(f"  预测 {test_x} -> {model(test_x)}")

# --- 6. 测试 ---
if __name__ == "__main__":
    raw_data = [
        {"features": [0.9, 0.1], "label": 1},
        {"features": [0.2, 0.8], "label": 0},
        {"features": [0.7, 0.3], "label": 1},
        {"features": [],          "label": 0},   # 空特征
        {"features": [0.5, 0.5], "label": 2},   # 非法标签
        {"name": "bad_sample"},                   # 缺少字段
    ]

    try:
        run_pipeline(raw_data)
    except PipelineError as e:
        print(f"[FAIL] 管道异常: {e}")

    print("\n-- 测试空数据 --")
    try:
        run_pipeline([{"features": [], "label": 0}])
    except PipelineError as e:
        print(f"[FAIL] 管道异常: {e}")