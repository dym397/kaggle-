import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 如果在 Jupyter 用，这行保留；如果在 .py 里跑，可以删掉这一行
%matplotlib inline

import numpy as np
import torch
import seaborn as sns
from torch import nn
from d2l import torch as d2l
import matplotlib.pyplot as plt
import pandas as pd
import category_encoders as ce  # ⭐ 用于目标编码 Target Encoding

# =========================
# 1. 读入原始数据
# =========================
train_data = pd.read_csv('train.csv')
test_data = pd.read_csv('test.csv')
print(train_data.shape, test_data.shape)

# 找出 train 有而 test 没有的列（一般就是标签 Sold Price）
diff_cols = []
for col in train_data.columns:
    if col not in test_data.columns:
        diff_cols.append(col)
print("train 中独有的列：", diff_cols)

# =========================
# 2. 构造 all_features（特征汇总表，不含标签）
#    这里你用的是列切片，保持原来逻辑不动
# =========================
# train: 从第4列到倒数第二列（去掉前面一些无关列 + Sold Price）
# test : 从第3列到倒数第二列（去掉前面一些无关列）
all_features = pd.concat(
    (train_data.iloc[:, 4:-1], test_data.iloc[:, 3:-1]),
    axis=0
).reset_index(drop=True)  # ⭐ reset_index，保证后面用切片 [:num_train] 是按行号切

print("all_features 形状：", all_features.shape)

# =========================
# 3. 缺失值处理
# =========================
missing_values_count = all_features.isnull().sum()
print("各列缺失数量（>0）：")
print(missing_values_count.loc[missing_values_count > 0])

total_cells = np.prod(all_features.shape)
total_missing = missing_values_count.sum()
percent_missing = (total_missing / total_cells) * 100
print("缺失值占比：", percent_missing, '%')

# 使用向下填充（bfill），剩余缺失用 0 填充
all_features = all_features.bfill(axis=0).fillna(0)
missing_values_count = all_features.isnull().sum()
print("填充后每列缺失个数：")
print(missing_values_count)

# =========================
# 4. 处理日期列（字符串 -> 时间戳 -> 数值）
# =========================
print(all_features['Listed On'].head())
print(all_features['Last Sold On'].head())

# 将 'Listed On' 和 'Last Sold On' 从 object 转成 datetime 再转 int64
all_features['Listed On'] = pd.to_datetime(
    all_features['Listed On'],
    format="%Y-%m-%d"
).astype('int64')

all_features['Last Sold On'] = pd.to_datetime(
    all_features['Last Sold On'],
    format="%Y-%m-%d"
).astype('int64')

print(all_features['Listed On'].head())
print(all_features['Last Sold On'].head())
print("all_features 各列类型：")
print(all_features.dtypes.unique())

# =========================
# 5. 数值特征标准化（均值为0，方差为1）
# =========================
num_features = all_features.dtypes[
    (all_features.dtypes == 'float64') | (all_features.dtypes == 'int64')
].index

# 对所有数值列做标准化
all_features[num_features] = all_features[num_features].apply(
    lambda x: (x - x.mean()) / x.std()
)

# =========================
# 6. 相关性分析（可视化用，不影响后面训练）
# =========================
corrPearson = all_features[num_features].corr(method="pearson")

figure = plt.figure(figsize=(30, 25))
sns.heatmap(corrPearson, annot=True, cmap='RdYlGn', vmin=-1, vmax=+1)
plt.title("PEARSON")
plt.xlabel("COLUMNS")
plt.ylabel("COLUMNS")
plt.show()

# =========================
# 7. 选择主要数值特征 + 文本特征 Type
#    这里仍然用你之前挑出的 6 个数值特征
# =========================
main_num_features = [
    'Bathrooms', 'Full bathrooms', 'Tax assessed value',
    'Annual tax amount', 'Listed Price', 'Last Sold Price'
]
features = list(main_num_features)
features.append('Type')  # 只保留 Type 这一个类别特征
all_features = all_features[features]
print("筛选后的特征列：", all_features.columns.tolist())
print("all_features 形状（只保留 6 数值 + 1 文本）：", all_features.shape)

# =========================
# 8. 将 all_features 划分回 train / test，对 Type 做目标编码
# =========================
num_train = train_data.shape[0]  # 训练集样本数

# 划回 DataFrame（注意这里只是“按行号切回去”）
train_features_df = all_features.iloc[:num_train].copy()
test_features_df = all_features.iloc[num_train:].copy()

# 标签（用于目标编码和训练）
train_labels = train_data['Sold Price']

# ------- ⭐ 目标编码（Target Encoding）开始 -------
# 用训练集的标签对 'Type' 做目标编码：类别 -> 该类别的平均房价
encoder = ce.TargetEncoder(cols=['Type'])

# 在训练集上 fit + transform
train_features_df['Type'] = encoder.fit_transform(
    train_features_df['Type'],
    train_labels
)

# 在测试集上只做 transform（不能再 fit，避免数据泄漏）
test_features_df['Type'] = encoder.transform(test_features_df['Type'])
# ------- ⭐ 目标编码结束 -------

print("目标编码后 Type 示例（训练集前 5 行）：")
print(train_features_df['Type'].head())

# 此时 train_features_df / test_features_df 全部都是数值列
print("train_features_df dtypes：")
print(train_features_df.dtypes)

# =========================
# 9. 转为 tensor，准备喂给网络
# =========================
train_features = torch.tensor(
    train_features_df.values.astype(float),
    dtype=torch.float32
)
test_features = torch.tensor(
    test_features_df.values.astype(float),
    dtype=torch.float32
)
train_labels_tensor = torch.tensor(
    train_labels.values.reshape(-1, 1),
    dtype=torch.float32
)

in_features = train_features.shape[1]
print("输入特征维度：", in_features)

# =========================
# 10. DataLoader（按 batch 喂数据）
# =========================
batch_size = 256
dataset = torch.utils.data.TensorDataset(train_features, train_labels_tensor)
train_loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)
print(f"每一批 {len(next(iter(train_loader))[0])} 个，一共 {len(train_loader)} 批")

# =========================
# 11. 定义网络结构（多层全连接 + Dropout）
# =========================
class MyNet(nn.Module):
    def __init__(self, in_put, hidden1, hidden2, hidden3, out_put, dropout_rate=0):
        super().__init__()
        self.linear1 = nn.Linear(in_put, hidden1)
        self.linear2 = nn.Linear(hidden1, hidden2)
        self.linear3 = nn.Linear(hidden2, hidden3)
        self.linear4 = nn.Linear(hidden3, out_put)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, data):
        x = self.linear1(data)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear4(x)
        return x

in_put = in_features
hidden1, hidden2, hidden3, out_put = 256, 128, 16, 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MyNet(in_put, hidden1, hidden2, hidden3, out_put).to(device)

# =========================
# 12. 损失函数 & 优化器
# =========================
loss_fn = nn.MSELoss()
lr = 1e-2
optimizer = torch.optim.Adam(model.parameters(), lr)
epochs = 200

# =========================
# 13. 训练函数（记录每个 epoch 的平均 loss）
# =========================
def train(train_loader):
    train_ls = []
    for epoch in range(epochs):
        loss_sum = 0
        for train_batch, labels_batch in train_loader:
            train_batch = train_batch.to(device)
            labels_batch = labels_batch.to(device)

            preds = model(train_batch)
            l = loss_fn(preds, labels_batch)  # MSELoss 默认已经对 batch 做平均

            optimizer.zero_grad()
            l.backward()
            optimizer.step()

            loss_sum += l.item()  # 累加每个 batch 的平均 loss

        # 对所有 batch 再取一次平均，得到 epoch 级别的 loss
        epoch_loss = loss_sum / len(train_loader)
        train_ls.append(epoch_loss)

        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{epochs}, train_loss = {epoch_loss:.4f}")

    # 画出 epoch-loss 曲线（横轴从 1 开始）
    plt.clf()
    plt.plot(range(1, epochs + 1), train_ls)
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.show()

train(train_loader)

# =========================
# 14. 测试 / 预测，并生成提交文件
# =========================
def test(test_features_tensor):
    test_features_tensor = test_features_tensor.to(device)

    # 前向推理 + detach + 回 CPU + 转 numpy
    preds = model(test_features_tensor).detach().to("cpu").numpy()

    # squeeze 去掉多余维度：[N,1] -> [N,]
    print("preds shape:", preds.shape, "squeezed:", preds.squeeze().shape)

    # 用 Series 让预测值按行号依次对应 test_data 的每一行
    test_data['Sold Price'] = pd.Series(preds.squeeze())

    # 只保留 Id 和 Sold Price 两列，按列拼接
    submission = pd.concat(
        [test_data['Id'], test_data['Sold Price']],
        axis=1
    )
    return submission

submission = test(test_features)
submission.to_csv('submission.csv', index=False)
print("预测结果已保存到 submission.csv")
