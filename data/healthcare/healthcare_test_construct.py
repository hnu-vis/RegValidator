import pandas as pd
import numpy as np


df = pd.read_csv("./data/healthcare/healthcare.csv", low_memory=False)


normal_df = df[df["PotentialFraud"] == "No"].copy()
fraud_df = df[df["PotentialFraud"] == "Yes"].copy()


np.random.seed(42)
unique_providers = normal_df["Provider"].unique()
np.random.shuffle(unique_providers)


provider_counts = normal_df.groupby("Provider").size().reset_index(name="count")

provider_counts = provider_counts.sample(frac=1, random_state=42).reset_index(drop=True)

total_normal = len(normal_df)
threshold = total_normal // 2

cumulative = 0
train_cc_list = []
for idx, row in provider_counts.iterrows():
    if cumulative + row["count"] <= threshold:
        train_cc_list.append(row["Provider"])
        cumulative += row["count"]
    else:
        break

train_providers = np.array(train_cc_list)
test_providers = np.array([cc for cc in unique_providers if cc not in train_cc_list])


train_normal_df = normal_df[normal_df["Provider"].isin(train_providers)]
test_normal_df = normal_df[normal_df["Provider"].isin(test_providers)]


train_df = train_normal_df
test_df = pd.concat([test_normal_df, fraud_df], ignore_index=True)

train_df.to_csv("./data/healthcare/healthcare_train.csv", index=0)
test_df.to_csv("./data/healthcare/healthcare_test.csv", index=0)


overlap_cc = set(train_providers) & set(test_providers)
print(f"训练集和测试集的provider重叠数量：{len(overlap_cc)}")


print(f"总正常样本数：{len(normal_df)}")
print(f"训练集正常样本数：{len(train_normal_df)}")
print(f"测试集正常样本数：{len(test_normal_df)}")
print(f"测试集异常样本数：{len(fraud_df)}")
print(f"测试集总样本数：{len(test_df)}")
