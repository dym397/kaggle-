#main.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from data_preprocess import load_and_preprocess
from Mymodel import MyNet
from train_utils import build_dataloader, train_model, predict_and_make_submission

def main():
    # =========================
    # 1. 数据预处理
    # =========================
    train_features, train_labels, test_features, test_data, in_features = load_and_preprocess(
        train_path='train.csv',
        test_path='test.csv'
    )

    # =========================
    # 2. 准备 DataLoader
    # =========================
    batch_size = 256
    train_loader = build_dataloader(train_features, train_labels, batch_size=batch_size)

    # =========================
    # 3. 定义网络 & 训练
    # =========================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 原来的 hidden 配置
    hidden1, hidden2, hidden3, out_put = 256, 128, 16, 1
    dropout_rate = 0.0   # 你可以在这里先写死，之后让超参数搜索来调

    model = MyNet(
        in_put=in_features,
        hidden1=hidden1,
        hidden2=hidden2,
        hidden3=hidden3,
        out_put=out_put,
        dropout_rate=dropout_rate
    ).to(device)

    lr = 1e-2
    epochs = 200
    train_model(model, train_loader, device, lr=lr, epochs=epochs, plot_curve=True)

    # =========================
    # 4. 预测 & 生成 submission
    # =========================
    predict_and_make_submission(
        model,
        test_features_tensor=test_features,
        test_data=test_data,
        device=device,
        save_path='submission.csv'
    )

    input("按回车键关闭程序...")

if __name__ == "__main__":
    main()
