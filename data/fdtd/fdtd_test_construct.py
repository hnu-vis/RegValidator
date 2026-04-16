import pandas as pd
import numpy as np


df = pd.read_csv("./data/fdtd/synthetic_fraud_dataset.csv", low_memory=False)


normal_df = df[df["Fraud_Label"] == 0].copy()
fraud_df = df[df["Fraud_Label"] == 1].copy()


np.random.seed(42)
unique_userids = normal_df["User_ID"].unique()
np.random.shuffle(unique_userids)


userid_counts = normal_df.groupby("User_ID").size().reset_index(name="count")

userid_counts = userid_counts.sample(frac=1, random_state=42).reset_index(drop=True)

total_normal = len(normal_df)
threshold = total_normal // 2

cumulative = 0
train_cc_list = []
for idx, row in userid_counts.iterrows():
    if cumulative + row["count"] <= threshold:
        train_cc_list.append(row["User_ID"])
        cumulative += row["count"]
    else:
        break

train_userids = np.array(train_cc_list)
test_userids = np.array([cc for cc in unique_userids if cc not in train_cc_list])


train_normal_df = normal_df[normal_df["User_ID"].isin(train_userids)]
test_normal_df = normal_df[normal_df["User_ID"].isin(test_userids)]


train_df = train_normal_df
test_df = pd.concat([test_normal_df, fraud_df], ignore_index=True)

train_df.to_csv("./data/fdtd/fdtd_train.csv", index=0)
test_df.to_csv("./data/fdtd/fdtd_test.csv", index=0)

overlap_cc = set(train_userids) & set(test_userids)
print(f"训练集和测试集的userid重叠数量：{len(overlap_cc)}")


print(f"总正常样本数：{len(normal_df)}")
print(f"训练集正常样本数：{len(train_normal_df)}")
print(f"测试集正常样本数：{len(test_normal_df)}")
print(f"测试集异常样本数：{len(fraud_df)}")
print(f"测试集总样本数：{len(test_df)}")

