"""
data_cleaning.py
负责数据的加载、清洗和预处理工作。
"""

import pandas as pd
import numpy as np


def load_and_clean_data(filepath='data/mxmh_survey_results.csv'):
    """
    加载并清洗音乐与心理健康调查数据集。

    处理步骤：
      1. 删除无关列（Timestamp, Permissions）
      2. 删除含有缺失值的行
      3. 将收听频率的字符串类别映射为有序数值
      4. 保留原始标签版本用于可视化
      5. 对类别变量进行独热编码，用于机器学习

    参数:
        filepath (str): CSV 文件的相对路径

    返回:
        df_eda (DataFrame): 保留可读类别标签的清洗版本，适合 EDA 可视化
        df_encoded (DataFrame): 独热编码后的版本，适合机器学习建模
    """
    # ------ 1. 读取原始数据 ------
    df = pd.read_csv(filepath)
    print(f"[数据加载] 原始数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")

    # 查看缺失值情况
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(f"[缺失值] 以下列存在缺失值:\n{missing}")
    else:
        print("[缺失值] 原始数据无缺失值")

    # ------ 2. 删除与分析无关的列 ------
    # Timestamp: 填写时间，与心理健康预测无关
    # Permissions: 受访者同意声明，非数据字段
    df = df.drop(columns=['Timestamp', 'Permissions'])
    mental_cols = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
    for col in mental_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            print(f"[类型转换] {col} 已转为数值类型")

    # ------ 3. 删除含缺失值的行 ------
    df = df.dropna()
    print(f"[清洗后] 有效样本数: {df.shape[0]} 行 × {df.shape[1]} 列")

    # ------ 4. 将收听频率映射为有序数值 ------
    # Never=0, Rarely=1, Sometimes=2, Very frequently=3
    freq_map = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Very frequently': 3}
    freq_cols = [col for col in df.columns if 'Frequency' in col]
    for col in freq_cols:
        df[col] = df[col].map(freq_map)

    # ------ 5. 保留一份含可读标签的副本用于可视化 ------
    df_eda = df.copy()

    # ------ 6. 独热编码（One-Hot Encoding） ------
    # drop_first=True 可避免多重共线性（虚拟变量陷阱）
    cat_cols = [
        'Primary streaming service', 'While working', 'Instrumentalist',
        'Composer', 'Fav genre', 'Exploratory', 'Foreign languages', 'Music effects'
    ]
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    return df_eda, df_encoded


def get_data_summary(df):
    """
    打印数据集的基本统计描述，包括样本量、变量信息、心理健康指标分布等。

    参数:
        df (DataFrame): 清洗后的 EDA 数据集
    """
    print("\n" + "=" * 55)
    print("          数 据 集 基 本 信 息")
    print("=" * 55)
    print(f"  样本数量: {df.shape[0]}")
    print(f"  特征数量: {df.shape[1]}")
    print(f"  受访者年龄范围: {int(df['Age'].min())} ~ {int(df['Age'].max())} 岁")
    print(f"  每日听歌时长范围: {df['Hours per day'].min():.1f} ~ {df['Hours per day'].max():.1f} 小时")

    print("\n【心理健康指标描述性统计】（量表 0–10 分）")
    mental_cols = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
    print(df[mental_cols].describe().round(2).to_string())

    print("\n【最喜欢的音乐风格分布】")
    genre_counts = df['Fav genre'].value_counts()
    for genre, cnt in genre_counts.items():
        print(f"  {genre:<25} {cnt} 人")

    print("=" * 55)
