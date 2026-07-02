"""
data_analysis.py
负责描述性统计、相关性分析及随机森林回归建模。
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

os.makedirs('results', exist_ok=True)


# ─────────────────────────────────────────────
# 描述性统计
# ─────────────────────────────────────────────
def descriptive_statistics(df):
    """
    计算四项心理健康指标（Anxiety, Depression, Insomnia, OCD）的描述性统计，
    包括均值、标准差、四分位数等，并保存到 results/ 目录。

    参数:
        df (DataFrame): 清洗后的 EDA 数据集

    返回:
        stats (DataFrame): 描述性统计表
    """
    mental_cols = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
    stats = df[mental_cols].describe().round(2)

    print("\n【心理健康指标描述性统计】")
    print(stats.to_string())

    save_path = 'results/descriptive_statistics.csv'
    stats.to_csv(save_path)
    print(f"  [已保存] {save_path}")
    return stats


# ─────────────────────────────────────────────
# 相关性分析
# ─────────────────────────────────────────────
def correlation_analysis(df):
    """
    计算关键数值变量（年龄、BPM、听歌时长及四项心理指标）之间的 Pearson 相关系数，
    并保存相关性矩阵。

    参数:
        df (DataFrame): 清洗后的 EDA 数据集

    返回:
        corr (DataFrame): 相关性矩阵
    """
    key_cols = ['Age', 'Hours per day', 'BPM', 'Anxiety', 'Depression', 'Insomnia', 'OCD']
    key_cols = [c for c in key_cols if c in df.columns]
    corr = df[key_cols].corr().round(3)

    print("\n【关键变量 Pearson 相关系数矩阵】")
    print(corr.to_string())

    save_path = 'results/correlation_matrix.csv'
    corr.to_csv(save_path)
    print(f"  [已保存] {save_path}")
    return corr


# ─────────────────────────────────────────────
# 随机森林回归建模
# ─────────────────────────────────────────────
def train_random_forest(df_encoded):
    """
    使用随机森林回归模型分别预测焦虑（Anxiety）和抑郁（Depression）得分。

    流程：
      1. 特征工程：从编码后数据集中提取 X（自变量）和 y（目标变量）
      2. 数据集划分：80% 训练集 / 20% 测试集（random_state=42，保证可复现）
      3. 模型训练：RandomForestRegressor（100 棵树）
      4. 模型评估：MSE、R² 及 5 折交叉验证 R²
      5. 保存评估结果表至 results/model_evaluation.csv

    参数:
        df_encoded (DataFrame): 独热编码后的数据集

    返回:
        rf_anx       : 焦虑预测模型
        rf_dep       : 抑郁预测模型
        feature_names: 特征列名
        anx_preds    : (y_test_anx, y_pred_anx)
        dep_preds    : (y_test_dep, y_pred_dep)
    """
    # ------ 1. 准备特征与目标变量 ------
    # 剔除四项心理健康指标（目标变量），其余均作为特征
    X = df_encoded.drop(columns=['Anxiety', 'Depression', 'Insomnia', 'OCD'])
    y_anx = df_encoded['Anxiety']
    y_dep = df_encoded['Depression']

    # ------ 2. 划分训练集 / 测试集 ------
    X_train_anx, X_test_anx, y_train_anx, y_test_anx = train_test_split(
        X, y_anx, test_size=0.2, random_state=42)
    X_train_dep, X_test_dep, y_train_dep, y_test_dep = train_test_split(
        X, y_dep, test_size=0.2, random_state=42)

    # ------ 3. 训练焦虑预测模型 ------
    print("\n  训练焦虑预测模型（Anxiety）...")
    rf_anx = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_anx.fit(X_train_anx, y_train_anx)
    y_pred_anx = rf_anx.predict(X_test_anx)
    mse_anx = mean_squared_error(y_test_anx, y_pred_anx)
    r2_anx  = r2_score(y_test_anx, y_pred_anx)

    # 5 折交叉验证
    cv_anx = cross_val_score(rf_anx, X, y_anx, cv=5, scoring='r2')

    # ------ 4. 训练抑郁预测模型 ------
    print("  训练抑郁预测模型（Depression）...")
    rf_dep = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_dep.fit(X_train_dep, y_train_dep)
    y_pred_dep = rf_dep.predict(X_test_dep)
    mse_dep = mean_squared_error(y_test_dep, y_pred_dep)
    r2_dep  = r2_score(y_test_dep, y_pred_dep)

    # 5 折交叉验证
    cv_dep = cross_val_score(rf_dep, X, y_dep, cv=5, scoring='r2')

    # ------ 5. 输出与保存评估结果 ------
    print("\n【随机森林模型评估结果】")
    print(f"  焦虑 | MSE={mse_anx:.4f}  R²={r2_anx:.4f}  5-折CV R²={cv_anx.mean():.4f}±{cv_anx.std():.4f}")
    print(f"  抑郁 | MSE={mse_dep:.4f}  R²={r2_dep:.4f}  5-折CV R²={cv_dep.mean():.4f}±{cv_dep.std():.4f}")

    results_df = pd.DataFrame({
        '评估指标':         ['MSE（均方误差）', 'R²（决定系数）', '5折CV R² 均值', '5折CV R² 标准差'],
        '焦虑预测（Anxiety）':    [round(mse_anx, 4), round(r2_anx, 4),
                                   round(cv_anx.mean(), 4), round(cv_anx.std(), 4)],
        '抑郁预测（Depression）': [round(mse_dep, 4), round(r2_dep, 4),
                                   round(cv_dep.mean(), 4), round(cv_dep.std(), 4)],
    })
    save_path = 'results/model_evaluation.csv'
    results_df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"  [已保存] {save_path}")

    return (rf_anx, rf_dep, X.columns,
            (y_test_anx, y_pred_anx),
            (y_test_dep, y_pred_dep))
