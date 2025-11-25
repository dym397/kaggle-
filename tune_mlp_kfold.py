
# tune_mlp_kfold.py
"""
功能：
    使用 K 折交叉验证，对 MyNet 的超参数进行网格搜索，
    主要搜索：
        - learning rate
        - hidden1 / hidden2 / hidden3
        - dropout_rate
        - weight_decay
    输出在当前搜索空间内，验证集平均 RMSE 最低的一组参数。
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch import nn
from sklearn.model_selection import KFold
import numpy as np

from data_preprocess import load_and_preprocess
from Mymodel import MyNet


def train_one_fold(
    all_features, all_labels,
    train_idx, val_idx,
    in_features,
    device,
    hidden1, hidden2, hidden3,
    dropout_rate,
    lr,
    weight_decay,
    batch_size=256,
    num_epochs=80
):
    """
    训练单个 fold 的模型，并在该 fold 的验证集上计算 RMSE。

    参数说明：
        all_features: 整个训练集特征张量 [N, D]
        all_labels:   整个训练集标签张量 [N, 1]
        train_idx:    本 fold 的训练集索引（numpy 数组）
        val_idx:      本 fold 的验证集索引（numpy 数组）
        in_features:  特征维度 D
        device:       cuda/cpu
        hidden1/2/3, dropout_rate, lr, weight_decay:
                      本次要尝试的一组超参数
        batch_size:   本 fold 的 batch 大小
        num_epochs:   每个 fold 训练的 epoch 数（调参阶段可以少一些）

    返回：
        val_rmse:     本 fold 验证集上的 RMSE（越小越好）
    """
    # ---------- 1. 根据索引切分出本 fold 的训练 / 验证数据 ----------
    # 把 numpy 索引转成 torch.LongTensor 索引
    train_idx_t = torch.from_numpy(train_idx).long()
    val_idx_t = torch.from_numpy(val_idx).long()

    X_train = all_features[train_idx_t]  # [n_train_fold, D]
    y_train = all_labels[train_idx_t]    # [n_train_fold, 1]
    X_val = all_features[val_idx_t]      # [n_val_fold, D]
    y_val = all_labels[val_idx_t]        # [n_val_fold, 1]

    # ---------- 2. 构建当前 fold 使用的模型 ----------
    model = MyNet(
        in_put=in_features,
        hidden1=hidden1,
        hidden2=hidden2,
        hidden3=hidden3,
        out_put=1,
        dropout_rate=dropout_rate
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    # 构建 DataLoader（只对本 fold 的训练子集）
    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    # ---------- 3. 训练循环 ----------
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:

            xb = xb.to(device)   # ✅ 这里才搬到 GPU
            yb = yb.to(device)


            preds = model(xb)
            loss = criterion(preds, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)

        # 这里不打印太多，避免调参时刷屏
        # 如果你想观察收敛，可以适当打开下面注释：
        # if (epoch + 1) % 20 == 0:
        #     print(f"    epoch {epoch+1}/{num_epochs}, train_loss={epoch_loss:.4f}")
    X_val = X_val.to(device)   # ⭐ 这里把验证集搬到 GPU
    y_val = y_val.to(device)
    # ---------- 4. 在验证集上计算 RMSE ----------
    model.eval()
    with torch.no_grad():
        val_preds = model(X_val)
        val_mse = criterion(val_preds, y_val).item()
        val_rmse = float(np.sqrt(val_mse))

    return val_rmse


def main():
    # =========================
    # 1. 加载并预处理数据
    # =========================
    train_features, train_labels, test_features, test_data, in_features = load_and_preprocess(
        train_path='train.csv',
        test_path='test.csv'
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 全部训练数据先放在 CPU，按 fold 再搬到 device（避免一次性占太多显存）
    all_X = train_features   # [N, D]
    all_y = train_labels     # [N, 1]
    num_samples = all_X.shape[0]

    # =========================
    # 2. 定义搜索空间（可以先小一点，跑通流程）
    # =========================
    learning_rates = [1e-2, 3e-3, 1e-3]
    hidden1_list   = [256]
    hidden2_list   = [128]
    hidden3_list   = [16]
    dropout_list   = [0.0, 0.1, 0.2]
    weight_decays  = [0.0]
    batch_size = 256
    num_epochs = 80   # 调参阶段不必太大，先看趋势和相对优劣

    # K 折配置
    k = 5
    kfold = KFold(n_splits=k, shuffle=True, random_state=42)

    best_score = float('inf')
    best_params = None

    trial_id = 0  # 记录第几个参数组合

    # =========================
    # 3. 穷举搜索所有超参数组合
    # =========================
    for lr in learning_rates:
        for h1 in hidden1_list:
            for h2 in hidden2_list:
                for h3 in hidden3_list:
                    for dp in dropout_list:
                        for wd in weight_decays:
                            trial_id += 1
                            print(f"\n========== 超参数组合 #{trial_id} ==========")
                            print(f"lr={lr}, hidden1={h1}, hidden2={h2}, hidden3={h3}, "
                                  f"dropout={dp}, weight_decay={wd}")

                            fold_rmses = []

                            # ---------- 对当前这一组超参数做 K 折 ----------
                            for fold_idx, (train_idx, val_idx) in enumerate(
                                kfold.split(np.arange(num_samples))
                            ):
                                print(f"  Fold {fold_idx+1}/{k} ...")

                                val_rmse = train_one_fold(
                                    all_features=all_X,
                                    all_labels=all_y,
                                    train_idx=train_idx,
                                    val_idx=val_idx,
                                    in_features=in_features,
                                    device=device,
                                    hidden1=h1,
                                    hidden2=h2,
                                    hidden3=h3,
                                    dropout_rate=dp,
                                    lr=lr,
                                    weight_decay=wd,
                                    batch_size=batch_size,
                                    num_epochs=num_epochs
                                )
                                print(f"    Fold {fold_idx+1} RMSE = {val_rmse:.4f}")
                                fold_rmses.append(val_rmse)

                            avg_rmse = float(np.mean(fold_rmses))
                            std_rmse = float(np.std(fold_rmses))
                            print(f"  >>> 当前组合 K 折平均 RMSE = {avg_rmse:.4f}, std = {std_rmse:.4f}")

                            # ---------- 更新最优结果 ----------
                            if avg_rmse < best_score:
                                best_score = avg_rmse
                                best_params = {
                                    "lr": lr,
                                    "hidden1": h1,
                                    "hidden2": h2,
                                    "hidden3": h3,
                                    "dropout": dp,
                                    "weight_decay": wd,
                                    "batch_size": batch_size,
                                    "num_epochs": num_epochs
                                }
                                print("  >>> 发现新的最优超参数！")

    print("\n========================================")
    print("搜索结束！")
    print("最优 K 折平均 RMSE:", best_score)
    print("最优超参数：")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print("========================================")


if __name__ == "__main__":
    main()
