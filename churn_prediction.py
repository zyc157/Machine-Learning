# 1. 导入需要的库
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# 2. 加载数据集（数据集和代码在同一文件夹，直接写文件名就行）
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 3. 数据清洗（和论文思路一致）
# 删除无用的用户ID列 + 处理空值 + 把文字转成数字（模型只能认数字）
data = data.drop(["customerID"], axis=1)  # 删除不相关列
data = data.fillna(0)  # 空值填0

# 把Yes/No类型的列转成1/0
yes_no_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
for col in yes_no_cols:
    data[col] = data[col].map({"Yes": 1, "No": 0})

# 把其他文字特征（如套餐类型）转成数字（独热编码）
data = pd.get_dummies(data, drop_first=True)

# 4. 划分特征（X）和标签（y）：特征=用户行为数据，标签=是否流失
X = data.drop("Churn", axis=1)  # 所有用户特征（消费、套餐等）
y = data["Churn"]  # 预测目标：1=流失，0=留存

# 5. 拆分训练集(80%)和测试集(20%)，和论文一致
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. 训练轻量随机森林（树深设为5，和论文里的轻量模型一致）
# n_estimators=100 表示用100棵决策树，是默认的合理值
model = RandomForestClassifier(max_depth=5, n_estimators=100, random_state=42)
model.fit(X_train, y_train)  # 训练模型

# 7. 预测并计算准确率
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"轻量随机森林模型准确率：{accuracy*100:.2f}%")  # 打印准确率

# 8. 输出Top10重要特征（对应论文的特征分析）
feature_importance = pd.Series(model.feature_importances_, index=X.columns)
top10_features = feature_importance.nlargest(10)
print("\n影响用户流失的Top10特征：")
print(top10_features)

# 9. 绘制特征重要性图（项目报告需要配图）
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 解决中文乱码
plt.figure(figsize=(10, 6))  # 图片大小
top10_features.plot(kind="barh")  # 横向柱状图
plt.title("影响电信用户流失的Top10特征")
plt.xlabel("特征重要性")
plt.ylabel("特征名称")
plt.tight_layout()  # 适配布局
plt.savefig("feature_importance.png")  # 保存图片到项目文件夹
plt.show()  # 显示图片