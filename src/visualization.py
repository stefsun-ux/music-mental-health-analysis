"""
visualization.py
负责所有探索性数据分析（EDA）的可视化图表。
所有图表均保存至 results/ 目录。
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
# ===== 强制使用中文字体 =====
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']   # 或 'SimHei'
plt.rcParams['axes.unicode_minus'] = False              # 解决负号显示
print(plt.rcParams['font.sans-serif'])   # 添加这一行，运行时会打印字体列表
# 确保结果目录存在
os.makedirs('results', exist_ok=True)

# 统一图表风格
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ─────────────────────────────────────────────
# 图1：心理健康指标分布直方图
# ─────────────────────────────────────────────
def plot_mental_health_distributions(df):
    """
    绘制焦虑、抑郁、失眠、强迫症四项指标的频率分布直方图（含 KDE 曲线）。
    用于观察各指标的整体分布形态（是否偏态、是否集中）。
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle('Distribution of Mental Health Indicators\n(心理健康指标分布)', fontsize=14, fontweight='bold')

    cols_titles = [
        ('Anxiety', 'Anxiety (焦虑)', 'steelblue'),
        ('Depression', 'Depression (抑郁)', 'tomato'),
        ('Insomnia', 'Insomnia (失眠)', 'mediumseagreen'),
        ('OCD', 'OCD (强迫症)', 'mediumpurple'),
    ]

    for ax, (col, title, color) in zip(axes.flatten(), cols_titles):
        # 获取该列数据，去除 NaN
        data = df[col].dropna()

        # 统计 0-10 每个分数出现的次数，并用标准差作为误差
        # 误差棒 = 每个分数值对应的原始数据的标准差（反映数据在该分数点的离散程度）
        # 但这里我们换个方式：因为数据是单列，误差棒用"该分数组内数值的波动"没有意义（每个分数点只有一个值）
        # 所以更合理的是：用整体均值的标准误，或者干脆展示该分数点计数的不确定性（泊松误差）
        # 这里采用泊松误差（sqrt(count)），适合计数数据
        counts = []
        errors = []
        scores = range(0, 11)
        for s in scores:
            count = (data == s).sum()
            counts.append(count)
            errors.append(np.sqrt(count))  # 泊松误差

        # 绘制柱状图
        bars = ax.bar(scores, counts, color=color, edgecolor='white', alpha=0.8)

        # 添加误差棒
        ax.errorbar(scores, counts, yerr=errors, fmt='none', ecolor='black', capsize=3, elinewidth=1.2)

        # 添加均值线
        mean_val = data.mean()
        ax.axvline(mean_val, color='black', linestyle='--', linewidth=1.2, label=f'Mean={mean_val:.1f}')

        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Score (0–10)')
        ax.set_ylabel('Count')
        ax.set_xticks(range(0, 11))
        ax.legend(fontsize=9)

    plt.tight_layout()
    save_path = 'results/01_mental_health_distributions.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', format='png')
    print(f"  [已保存] {save_path}")


# ─────────────────────────────────────────────
# 图2：不同音乐风格与心理健康得分的关系
# ─────────────────────────────────────────────
def plot_genre_vs_mental_health(df):
    """
    按受访者最喜欢的音乐风格（Fav genre）分组，
    绘制各风格对应的焦虑和抑郁平均得分柱状图。
    用于比较不同风格偏好群体的心理健康差异。
    """
    # 按焦虑均值排序，方便观察趋势
    genre_grouped = (df.groupby('Fav genre')[['Anxiety', 'Depression']]
                       .mean()
                       .reset_index()
                       .sort_values('Anxiety', ascending=False))

    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    fig.suptitle('Average Mental Health Scores by Favorite Genre\n(各音乐风格对应的心理健康均分)',
                 fontsize=13, fontweight='bold')

    sns.barplot(x='Fav genre', y='Anxiety', data=genre_grouped,
                ax=axes[0], palette='Blues_r', edgecolor='gray')
    axes[0].set_title('Average Anxiety Score by Genre (焦虑均分)', fontsize=11)
    axes[0].set_xlabel('')
    axes[0].set_ylabel('Avg Anxiety Score')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].axhline(df['Anxiety'].mean(), color='red', linestyle='--',
                    linewidth=1, label=f"Overall Mean={df['Anxiety'].mean():.2f}")
    axes[0].legend()

    sns.barplot(x='Fav genre', y='Depression', data=genre_grouped,
                ax=axes[1], palette='Oranges_r', edgecolor='gray')
    axes[1].set_title('Average Depression Score by Genre (抑郁均分)', fontsize=11)
    axes[1].set_xlabel('Favorite Genre')
    axes[1].set_ylabel('Avg Depression Score')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].axhline(df['Depression'].mean(), color='red', linestyle='--',
                    linewidth=1, label=f"Overall Mean={df['Depression'].mean():.2f}")
    axes[1].legend()

    plt.tight_layout()
    save_path = 'results/02_genre_vs_mental_health.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight',format='png')
    #plt.show()
    print(f"  [已保存] {save_path}")


# ─────────────────────────────────────────────
# 图3：每日听歌时长与心理健康得分的散点图
# ─────────────────────────────────────────────
def plot_hours_vs_mental_health(df):
    clean_df = df[['Hours per day', 'Anxiety', 'Depression']].dropna()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        'Hours per Day vs Mental Health Scores\n(每日听歌时长与心理健康得分的关系)',
        fontsize=13, fontweight='bold'
    )

    configs = [('Anxiety', 'steelblue'), ('Depression', 'tomato')]

    rng = np.random.default_rng(42)   # 固定随机种子，结果可复现

    for ax, (col, color) in zip(axes, configs):
        x = clean_df['Hours per day'].values.astype(float)
        y = clean_df[col].values.astype(float)

        # ✅ 核心修复：给 x/y 加小幅抖动，打散重叠点
        x_jit = x + rng.uniform(-0.3, 0.3, size=len(x))
        y_jit = y + rng.uniform(-0.25, 0.25, size=len(y))

        ax.scatter(x_jit, y_jit,
                   alpha=0.35, color=color,
                   edgecolor='none', s=25, zorder=2)

        # 趋势线仍用原始值计算，不用 jitter 值
        if len(x) > 1:
            z    = np.polyfit(x, y, 1)
            p    = np.poly1d(z)
            r2   = np.corrcoef(x, y)[0, 1] ** 2
            x_line = np.linspace(x.min(), x.max(), 200)
            ax.plot(x_line, p(x_line), 'r--', linewidth=1.8,
                    label=f'slope={z[0]:.3f},  R²={r2:.3f}')

        ax.set_title(f'Hours per Day vs {col}')
        ax.set_xlabel('Hours per Day')
        ax.set_ylabel(f'{col} Score')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(fontsize=9)

    plt.tight_layout()
    save_path =  'results/03_hours_vs_mental_health.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [已保存] {save_path}")
# ─────────────────────────────────────────────
# 图4：关键数值变量相关性热力图（扩展分析）
# ─────────────────────────────────────────────
def plot_correlation_heatmap(df):
    """
    【扩展】绘制年龄、BPM、每日听歌时长及四项心理健康指标
    之间的 Pearson 相关系数热力图（下三角），
    用于发现变量间的潜在线性关联。
    """
    key_cols = ['Age', 'Hours per day', 'BPM', 'Anxiety', 'Depression', 'Insomnia', 'OCD']
    key_cols = [c for c in key_cols if c in df.columns]
    corr_matrix = df[key_cols].corr()

    # 仅显示下三角，避免信息重复
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                 ax=ax, vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.5, annot_kws={'size': 10})
    ax.set_title('Correlation Heatmap of Key Variables\n(关键变量相关系数热力图)', fontsize=12, fontweight='bold')

    plt.tight_layout()
    save_path = 'results/04_correlation_heatmap.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight',format='png')
    #plt.show()
    print(f"  [已保存] {save_path}")


# ─────────────────────────────────────────────
# 图5：音乐效果分组的心理健康得分箱线图（扩展分析）
# ─────────────────────────────────────────────
def plot_music_effects_analysis(df):
    """
    【扩展】按受访者自报的"音乐对心理健康的影响"（Improve / No effect / Worsen）分组，
    绘制四项心理健康指标的箱线图，
    用于比较不同感受群体的心理健康得分分布差异。
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Mental Health Scores by Self-Reported Music Effects\n(按音乐效果自评分组的心理健康得分分布)',
                 fontsize=13, fontweight='bold')

    palette = {'Improve': '#4CAF50', 'No effect': '#9E9E9E', 'Worsen': '#F44336'}
    order = [o for o in ['Improve', 'No effect', 'Worsen'] if o in df['Music effects'].unique()]

    for ax, col in zip(axes.flatten(), ['Anxiety', 'Depression', 'Insomnia', 'OCD']):
        sns.boxplot(x='Music effects', y=col, data=df, ax=ax,
                    order=order, palette=palette, width=0.5)
        # 叠加均值点
        means = df.groupby('Music effects')[col].mean()
        for i, grp in enumerate(order):
            if grp in means:
                ax.plot(i, means[grp], 'D', color='black', markersize=6, zorder=5)
        ax.set_title(f'{col} by Music Effects')
        ax.set_xlabel('Music Effects (自评效果)')
        ax.set_ylabel(f'{col} Score')

    plt.tight_layout()
    save_path = 'results/05_music_effects_analysis.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight',format='png')
    #plt.show()
    print(f"  [已保存] {save_path}")


# ─────────────────────────────────────────────
# 图6：预测值与真实值散点图
# ─────────────────────────────────────────────
def plot_prediction_vs_actual(y_test_anx, y_pred_anx, y_test_dep, y_pred_dep):
    """
    绘制随机森林模型在测试集上的预测值（Predicted）与真实值（Actual）的对比散点图。
    理想情况下点集应沿对角线（y=x）分布。
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Actual vs Predicted Values (Random Forest)\n(随机森林：真实值 vs 预测值)',
                 fontsize=13, fontweight='bold')

    for ax, y_true, y_pred, col, color in [
        (axes[0], y_test_anx, y_pred_anx, 'Anxiety',    'steelblue'),
        (axes[1], y_test_dep, y_pred_dep, 'Depression', 'tomato'),
    ]:
        ax.scatter(y_true, y_pred, alpha=0.45, color=color, edgecolor='white', s=40)
        ax.plot([0, 10], [0, 10], 'k--', linewidth=1.2, label='Perfect Prediction (y=x)')
        ax.set_xlabel(f'Actual {col} Score')
        ax.set_ylabel(f'Predicted {col} Score')
        ax.set_title(f'Actual vs Predicted — {col}')
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.5, 10.5)
        ax.legend(fontsize=9)

    plt.tight_layout()
    save_path = 'results/06_prediction_vs_actual.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight',format='png')
    #plt.show()
    print(f"  [已保存] {save_path}")


# ─────────────────────────────────────────────
# 图7：特征重要性排名（Top 10）
# ─────────────────────────────────────────────
def plot_feature_importance(rf_anx, rf_dep, feature_names):
    """
    分别绘制预测焦虑和抑郁的随机森林模型中，
    特征重要性排名前 10 的水平柱状图。
    特征重要性基于节点不纯度（Gini/MSE）的平均减少量。
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Top 10 Feature Importances (Random Forest)\n(随机森林特征重要性前10名)',
                 fontsize=13, fontweight='bold')

    for ax, rf_model, col, palette in [
        (axes[0], rf_anx, 'Anxiety',    'Blues_r'),
        (axes[1], rf_dep, 'Depression', 'Oranges_r'),
    ]:
        importances = (pd.Series(rf_model.feature_importances_, index=feature_names)
                         .sort_values(ascending=False)
                         .head(10))
        sns.barplot(x=importances.values, y=importances.index, ax=ax,
                    palette=palette, edgecolor='gray')
        ax.set_title(f'Top 10 for {col} Prediction')
        ax.set_xlabel('Feature Importance Score')
        ax.set_ylabel('')

    plt.tight_layout()
    save_path = 'results/07_feature_importance.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight',format='png')
    #plt.show()
    print(f"  [已保存] {save_path}")
