# 负责读csv + 特征工程 + 返回tensor
# data_preprocess.py
import numpy as np
import pandas as pd
import torch

def load_and_preprocess(train_path='train.csv', test_path='test.csv'):
    """
    读取 train/test 数据，做所有前处理，返回：
    - train_features: 训练特征张量 [num_train, D]
    - train_labels:   训练标签张量 [num_train, 1]
    - test_features:  测试特征张量 [num_test, D]
    - test_data:      原始 test_data 的 DataFrame（用于生成提交文件）
    - in_features:    特征维度 D
    """

    # ========= 原代码：1. 读入原始数据 =========
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)
    print(train_data.shape, test_data.shape)

    # 找出 train 有而 test 没有的列（一般就是标签 Sold Price）
    diff_cols = []
    for col in train_data.columns:
        if col not in test_data.columns:
            diff_cols.append(col)
    print("train 中独有的列：", diff_cols)

    # ========= 原代码：2. 构造 all_features =========
    all_features = pd.concat(
        (train_data.iloc[:, 4:-1], test_data.iloc[:, 3:-1]),
        axis=0
    ).reset_index(drop=True)
    print("all_features 形状：", all_features.shape)

    # ========= 原代码：3. 缺失值处理 =========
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

    # ========= 原代码：4. 处理日期列 =========
    print(all_features['Listed On'].head())
    print(all_features['Last Sold On'].head())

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

    # ========= 原代码：5. 数值特征标准化 =========
    num_features = all_features.dtypes[
        (all_features.dtypes == 'float64') | (all_features.dtypes == 'int64')
    ].index

    all_features[num_features] = all_features[num_features].apply(
        lambda x: (x - x.mean()) / x.std()
    )

    # ========= 原代码：7. 选择主要数值特征 + Type =========
    main_num_features = [
        'Bathrooms', 'Full bathrooms', 'Tax assessed value',
        'Annual tax amount', 'Listed Price', 'Last Sold Price',
        'Elementary School Score', 'Middle School Score', 'High School Score'
    ]
    features = list(main_num_features)
    features.append('Type')
    all_features = all_features[features]

    # ========= 原代码：Type 做 one-hot =========
    all_features = pd.get_dummies(all_features, dummy_na=True)
    print("筛选后的特征列：", all_features.columns.tolist())
    print("all_features 形状(只保留指定特征）：", all_features.shape)

    # ========= 原代码：8. 训练集样本数 =========
    num_train = train_data.shape[0]

    # ========= 原代码：9. 转 tensor =========
    train_features = torch.tensor(
        all_features[:num_train].values.astype(float),
        dtype=torch.float32
    )
    test_features = torch.tensor(
        all_features[num_train:].values.astype(float),
        dtype=torch.float32
    )
    train_labels = torch.tensor(
        train_data['Sold Price'].values.reshape(-1, 1),
        dtype=torch.float32
    )

    in_features = train_features.shape[1]
    print("输入特征维度：", in_features)

    # 返回 test_data 是为了后面生成 submission 用
    return train_features, train_labels, test_features, test_data, in_features
