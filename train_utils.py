# train_utils.py
import torch
from torch import nn
import matplotlib.pyplot as plt
import pandas as pd

def build_dataloader(train_features, train_labels, batch_size=256, shuffle=True):
    """
    原代码：步骤 10,构建 DataLoader
    """
    dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True
    )
    print(f"每一批 {len(next(iter(train_loader))[0])} 个，一共 {len(train_loader)} 批")
    return train_loader


def train_model(model, train_loader, device, lr=1e-2, epochs=200, plot_curve=True):
    """
    原代码：步骤 12 + 13
    - 定义损失函数、优化器
    - 训练循环
    """
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr)

    train_ls = []
    for epoch in range(epochs):
        loss_sum = 0
        model.train()
        for train_batch, labels_batch in train_loader:
            train_batch = train_batch.to(device)
            labels_batch = labels_batch.to(device)

            preds = model(train_batch)
            l = loss_fn(preds, labels_batch)

            optimizer.zero_grad()
            l.backward()
            optimizer.step()

            loss_sum += l.item()

        epoch_loss = loss_sum / len(train_loader)
        train_ls.append(epoch_loss)

        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{epochs}, train_loss = {epoch_loss:.4f}")

    if plot_curve:
        plt.clf()
        plt.plot(range(1, epochs + 1), train_ls)
        plt.xlabel("Epoch")
        plt.ylabel("Train Loss")
        plt.show()

    return train_ls


def predict_and_make_submission(model, test_features_tensor, test_data, device,
                                save_path='submission.csv'):
    """
    原代码：步骤 14：预测 + 生成 submission.csv
    """
    test_features_tensor = test_features_tensor.to(device)

    model.eval()
    with torch.no_grad():
        preds = model(test_features_tensor).detach().to("cpu").numpy()

    print("preds shape:", preds.shape, "squeezed:", preds.squeeze().shape)

    test_data = test_data.copy()
    test_data['Sold Price'] = pd.Series(preds.squeeze())

    submission = pd.concat(
        [test_data['Id'], test_data['Sold Price']],
        axis=1
    )
    submission.to_csv(save_path, index=False)
    print(f"预测结果已保存到 {save_path}")

    return submission
