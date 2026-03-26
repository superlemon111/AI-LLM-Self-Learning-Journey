# -*- coding: utf-8 -*-
"""
模块1 - Debug训练：AI开发高频报错
格式：错误代码（注释不执行） → 报错信息 → 正确写法 → 一句话总结
共8个案例，覆盖核心语法全部易错点
"""

# --- 1. IndexError ---
print("[Debug 1] IndexError: 索引越界")

# 错误:
# dataset = [{...}, {...}]  # 长度2
# for i in range(3):       # range(3) -> 0,1,2, 但dataset只有索引0,1
#     print(dataset[i])    # i=2 -> IndexError: list index out of range

# 正确:
dataset = [{"features": [0.1, 0.2], "label": 0},
           {"features": [0.8, 0.9], "label": 1}]
for i in range(len(dataset)):  # len()动态获取长度
    print(f"  样本{i}: {dataset[i]}")
# >> 要点: 遍历列表用 len() 或直接 for item in list


# --- 2. KeyError ---
print("\n[Debug 2] KeyError: 字典键拼写错误")

# 错误:
# config = {"lr": 0.001, "batch_size": 32}
# batch = config["batch"]  # KeyError: 'batch' (键名是batch_size)

# 正确:
config = {"lr": 0.001, "batch_size": 32}
batch = config.get("batch_size", 16)  # get()带默认值, 键不存在也不报错
print(f"  batch_size = {batch}")
# >> 要点: 读字典优先用 .get(key, default)


# --- 3. TypeError ---
print("\n[Debug 3] TypeError: 数值与字符串混合计算")

# 错误:
# features = [0.1, "0.2", 0.3]
# total = sum(features)  # TypeError: unsupported operand type(s)

# 正确:
features = [0.1, "0.2", 0.3]
clean_features = [float(f) for f in features]  # 统一转float
total = sum(clean_features)
print(f"  转换后求和: {total}")
# >> 要点: 计算前确保类型一致, 用 float()/int() 显式转换


# --- 4. ZeroDivisionError ---
print("\n[Debug 4] ZeroDivisionError: 归一化分母为零")

# 错误:
# features = [2.0, 2.0, 2.0]  # min == max == 2.0
# normalized = [(x - min_f) / (max_f - min_f) for x in features]  # 除以0!

# 正确:
features = [2.0, 2.0, 2.0]
min_f, max_f = min(features), max(features)
if min_f == max_f:
    normalized = [0.0] * len(features)  # 全相同 -> 归一化为0
else:
    normalized = [(x - min_f) / (max_f - min_f) for x in features]
print(f"  归一化结果: {normalized}")
# >> 要点: 做除法前永远检查分母是否为0


# --- 5. ValueError ---
print("\n[Debug 5] ValueError: 未训练直接预测")



class MiniModel:
    def __init__(self):
        self.weights = None  # 一开始没有权重

    def train(self, dataset):
        # 训练时才初始化权重
        dim = len(dataset[0]["features"])
        self.weights = [0.1] * dim

    def predict(self, x):
        # 关键：必须先检查是否训练过
        if self.weights is None:
            raise ValueError("模型未训练, 请先调用 train()")
        
        return sum(w * f for w, f in zip(self.weights, x))        

# 错误(自包含, 不依赖外部导入):
# model = MiniModel()
# model.predict([0.1, 0.2])  # ValueError: 模型未训练

# 正确:
model = MiniModel()
model.train([{"features": [0.1, 0.2]}])  # 先训练
pred = model.predict([0.1, 0.2])
print(f"  训练后预测: {pred}")
# >> 要点: 有状态的对象, 调用前确认状态已初始化


# --- 6. AttributeError ---
print("\n[Debug 6] AttributeError: 调用不存在的方法")

# 错误:
# data = [3, 1, 2]
# data.add(4)  # AttributeError: list没有add, list用append, set才用add

# 正确:
data = [3, 1, 2]
data.sort()
data.append(4)
print(f"  排序+追加: {data}")
# >> 要点: list用append/extend, set用add/update


# --- 7. 装饰器坑: 忘记return ---
print("\n[Debug 7] 装饰器: wrapper忘记return导致返回None")

import time

# 错误:
def bad_timer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        func(*args, **kwargs)  # 没有 return!
        print(f"  耗时: {time.time()-start:.4f}s")
        # 隐式返回None -> 被装饰的函数返回值丢失
    return wrapper

@bad_timer
def add_bad(a, b):
    return a + b

result_bad = add_bad(1, 2)
print(f"  bad_timer结果: {result_bad}")   # None, 返回值丢了

# 正确:
def good_timer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)   # 保存返回值
        print(f"  耗时: {time.time()-start:.4f}s")
        return result                     # 返回给调用方
    return wrapper

@good_timer
def add_good(a, b):
    return a + b

result_good = add_good(1, 2)
print(f"  good_timer结果: {result_good}")  # 3
# >> 要点: wrapper里必须 return func(...), 否则返回值永远是None


# --- 8. 自定义异常: 必须继承Exception ---
print("\n[Debug 8] 自定义异常: 忘记继承Exception")

# 错误:
# class DataError:          # 没有继承Exception
#     pass
# raise DataError("格式错") # TypeError: exceptions must derive from BaseException

# 正确:
class DataFormatError(Exception):  # 必须继承Exception
    pass

try:
    raise DataFormatError("特征维度不匹配")
except DataFormatError as e:
    print(f"  捕获自定义异常: {e}")
# >> 要点: 自定义异常必须继承 Exception

print("\n-- 全部Debug案例执行完毕 --")