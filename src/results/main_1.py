"""
main.py — 主程序入口
运行方式：在 PyCharm 里直接右键本文件 → 运行
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ── 关键修复：把工作目录切换到项目根目录（src 的上一级）──────────
# 无论 PyCharm 从哪里启动，data/ 和 results/ 路径始终正确
_SRC_DIR  = os.path.dirname(os.path.abspath(__file__))   # src/
_ROOT_DIR = os.path.dirname(_SRC_DIR)                    # project/
os.chdir(_ROOT_DIR)                 # 切换工作目录到 project/
sys.path.insert(0, _SRC_DIR)       # 让 Python 能找到 src/ 里的模块

from data_cleaning import load_and_clean_data, print_data_summary
from data_analysis import descriptive_statistics, correlation_analysis, train_random_forest
from visualization import (plot_mental_health_distributions,
                            plot_genre_vs_mental_health,
                            plot_hours_vs_mental_health,
                            plot_correlation_heatmap,
                            plot_music_effects_analysis,
                            plot_prediction_vs_actual,
                            plot_feature_importance)


def main():
    print("\n" + "═" * 60)
    print("   音乐收听习惯与心理健康状态关联分析")
    print("   Music & Mental Health Analysis")
    print("═" * 60)

    # 检查数据文件
    if not os.path.exists('data/mxmh_survey_results.csv'):
        print("\n[错误] 找不到数据文件：data/mxmh_survey_results.csv")
        print("请把 mxmh_survey_results.csv 放进 data/ 文件夹后重新运行。")
        sys.exit(1)

    # Step 1：数据加载与清洗
    print("\n[Step 1] 数据加载与清洗...")
    df_eda, df_encoded = load_and_clean_data('data/mxmh_survey_results.csv')
    print_data_summary(df_eda)

    # Step 2：描述性统计与相关性分析
    print("\n[Step 2] 描述性统计与相关性分析...")
    descriptive_statistics(df_eda)
    correlation_analysis(df_eda)

    # Step 3：EDA 可视化
    print("\n[Step 3] 探索性数据分析（EDA）可视化...")
    print("  绘制图1：心理健康指标分布直方图")
    plot_mental_health_distributions(df_eda)
    print("  绘制图2：音乐风格 vs 焦虑/抑郁均分")
    plot_genre_vs_mental_health(df_eda)
    print("  绘制图3：每日时长 vs 焦虑/抑郁散点图")
    plot_hours_vs_mental_health(df_eda)
    print("  绘制图4：关键变量相关性热力图（扩展）")
    plot_correlation_heatmap(df_eda)
    print("  绘制图5：音乐效果自评分组箱线图（扩展）")
    plot_music_effects_analysis(df_eda)

    # Step 4：随机森林建模
    print("\n[Step 4] 随机森林回归建模与评估...")
    rf_anx, rf_dep, feature_names, anx_preds, dep_preds = train_random_forest(df_encoded)
    print("  绘制图6：预测值 vs 真实值")
    plot_prediction_vs_actual(*anx_preds, *dep_preds)
    print("  绘制图7：特征重要性前10名")
    plot_feature_importance(rf_anx, rf_dep, feature_names)

    print("\n" + "═" * 60)
    print("  ✓ 全部完成！图表和 CSV 结果已保存至 results/ 目录")
    print("═" * 60 + "\n")


if __name__ == '__main__':
    main()
