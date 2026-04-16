import pandas as pd
import numpy as np

df = pd.read_csv("./data/creditcard/fraudTrain.csv")
df = df.iloc[:, 1:]

normal_df = df[df["is_fraud"] == 0].copy()
fraud_df = df[df["is_fraud"] == 1].copy()

np.random.seed(42)
unique_cc_nums = normal_df["cc_num"].unique()
np.random.shuffle(unique_cc_nums)

cc_num_counts = normal_df.groupby("cc_num").size().reset_index(name="count")

cc_num_counts = cc_num_counts.sample(frac=1, random_state=42).reset_index(drop=True)

total_normal = len(normal_df)
threshold = total_normal // 2

cumulative = 0
train_cc_list = []
for idx, row in cc_num_counts.iterrows():
    if cumulative + row["count"] <= threshold:
        train_cc_list.append(row["cc_num"])
        cumulative += row["count"]
    else:
        break

train_cc_nums = np.array(train_cc_list)
test_cc_nums = np.array([cc for cc in unique_cc_nums if cc not in train_cc_list])

train_normal_df = normal_df[normal_df["cc_num"].isin(train_cc_nums)]
test_normal_df = normal_df[normal_df["cc_num"].isin(test_cc_nums)]

train_df = train_normal_df
test_df = pd.concat([test_normal_df, fraud_df], ignore_index=True)

train_df.to_csv("./data/creditcard/creditcard_train.csv", index=0)
test_df.to_csv("./data/creditcard/creditcard_test.csv", index=0)

overlap_cc = set(train_cc_nums) & set(test_cc_nums)
print(f"训练集和测试集的cc_num重叠数量：{len(overlap_cc)}")

print(f"总正常样本数：{len(normal_df)}")
print(f"训练集正常样本数：{len(train_normal_df)}")
print(f"测试集正常样本数：{len(test_normal_df)}")
print(f"测试集异常样本数：{len(fraud_df)}")
print(f"测试集总样本数：{len(test_df)}")
