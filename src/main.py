"""
main.py — 项目主程序入口
========================================
音乐收听习惯与心理健康状态的关联分析
Music & Mental Health Analysis

数据来源:
  Music & Mental Health Survey Results (Kaggle)
  https://www.kaggle.com/datasets/catherinerasgaitis/mxmh-survey-results

运行方式（在项目根目录下执行）:
  python src/main.python

依赖安装:
  pip install -r requirements.txt
========================================
"""

import sys
import os

# 将项目根目录加入模块搜索路径，确保子模块可以被正确导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_cleaning  import load_and_clean_data, get_data_summary
from data_analysis  import descriptive_statistics, correlation_analysis, train_random_forest
from visualization  import (plot_mental_health_distributions,
                             plot_genre_vs_mental_health,
                             plot_hours_vs_mental_health,
                             plot_correlation_heatmap,
                             plot_music_effects_analysis,
                             plot_prediction_vs_actual,
                             plot_feature_importance)


def main():
    print("\n" + "═" * 60)
    print("  音乐收听习惯与心理健康状态关联分析")
    print("  Music & Mental Health Analysis")
    print("═" * 60)

    # ── Step 1: 数据加载与清洗 ──────────────────────────────────
    print("\n[Step 1] 数据加载与清洗...")
    df_eda, df_encoded = load_and_clean_data('data/mxmh_survey_results.csv')
    get_data_summary(df_eda)

    # ── Step 2: 描述性统计与相关性分析 ─────────────────────────
    print("\n[Step 2] 描述性统计与相关性分析...")
    descriptive_statistics(df_eda)
    correlation_analysis(df_eda)

    # ── Step 3: 探索性数据分析（EDA）可视化 ────────────────────
    print("\n[Step 3] 探索性数据分析（EDA）可视化...")
    print("  绘制图1：心理健康指标分布直方图")
    plot_mental_health_distributions(df_eda)

    print("  绘制图2：音乐风格与心理健康均分柱状图")
    plot_genre_vs_mental_health(df_eda)

    print("  绘制图3：每日听歌时长与心理健康散点图")
    plot_hours_vs_mental_health(df_eda)

    print("  绘制图4：关键变量相关性热力图（扩展）")
    plot_correlation_heatmap(df_eda)

    print("  绘制图5：音乐效果自评分组箱线图（扩展）")
    plot_music_effects_analysis(df_eda)

    # ── Step 4: 随机森林建模与评估 ─────────────────────────────
    print("\n[Step 4] 随机森林回归建模与评估...")
    rf_anx, rf_dep, feature_names, anx_preds, dep_preds = train_random_forest(df_encoded)

    print("  绘制图6：预测值 vs 真实值散点图")
    plot_prediction_vs_actual(*anx_preds, *dep_preds)

    print("  绘制图7：特征重要性排名（Top 10）")
    plot_feature_importance(rf_anx, rf_dep, feature_names)

    # ── 完成 ────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  ✓ 分析完成！所有图表与结果文件已保存至 results/ 目录")
    print("═" * 60 + "\n")


if __name__ == '__main__':
    main()
