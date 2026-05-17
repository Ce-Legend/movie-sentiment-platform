# -*- coding: utf-8 -*-
"""
可视化模块
包含各种数据分析和模型评估的可视化功能
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_sentiment_distribution(df, sentiment_column='sentiment', save_path=None):
    """
    绘制情感分布饼图
    
    Args:
        df: 数据DataFrame
        sentiment_column: 情感列名
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 6))
    
    # 统计各类别数量
    sentiment_counts = df[sentiment_column].value_counts()
    
    # 颜色映射
    colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
    color_list = [colors.get(label, '#3498db') for label in sentiment_counts.index]
    
    # 绘制饼图
    plt.subplot(1, 2, 1)
    plt.pie(sentiment_counts.values, labels=sentiment_counts.index, 
            autopct='%1.1f%%', colors=color_list, startangle=90,
            explode=[0.02] * len(sentiment_counts))
    plt.title('情感分布 (饼图)', fontsize=14)
    
    # 绘制柱状图
    plt.subplot(1, 2, 2)
    bars = plt.bar(sentiment_counts.index, sentiment_counts.values, color=color_list)
    plt.xlabel('情感类别', fontsize=12)
    plt.ylabel('评论数量', fontsize=12)
    plt.title('情感分布 (柱状图)', fontsize=14)
    
    # 添加数值标签
    for bar, value in zip(bars, sentiment_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(value), ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"情感分布图已保存到: {save_path}")
    
    plt.close()


def plot_word_frequency(word_freq, title='高频词统计', top_n=20, save_path=None):
    """
    绘制词频统计图
    
    Args:
        word_freq: 词频列表 [(word, count), ...]
        title: 图表标题
        top_n: 显示前N个词
        save_path: 保存路径
    """
    plt.figure(figsize=(12, 6))
    
    words = [item[0] for item in word_freq[:top_n]]
    counts = [item[1] for item in word_freq[:top_n]]
    
    # 使用渐变色
    colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(words)))
    
    bars = plt.barh(range(len(words)), counts, color=colors)
    plt.yticks(range(len(words)), words)
    plt.xlabel('词频', fontsize=12)
    plt.ylabel('词汇', fontsize=12)
    plt.title(title, fontsize=14)
    
    # 添加数值标签
    for bar, count in zip(bars, counts):
        plt.text(bar.get_width() + 10, bar.get_y() + bar.get_height()/2,
                str(count), va='center', fontsize=10)
    
    plt.gca().invert_yaxis()  # 反转Y轴，让最高频的词在最上面
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"词频图已保存到: {save_path}")
    
    plt.close()


def plot_confusion_matrix(cm, labels, title='混淆矩阵', save_path=None):
    """
    绘制混淆矩阵热力图
    
    Args:
        cm: 混淆矩阵
        labels: 标签列表
        title: 图表标题
        save_path: 保存路径
    """
    plt.figure(figsize=(8, 6))
    
    # 标签中文映射
    label_map = {'negative': '负面', 'positive': '正面', 'neutral': '中性'}
    display_labels = [label_map.get(l, l) for l in labels]
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=display_labels, yticklabels=display_labels,
                cbar_kws={'label': '样本数'})
    
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.title(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵图已保存到: {save_path}")
    
    plt.close()


def plot_model_comparison(comparison_data, save_path=None):
    """
    绘制模型比较图
    
    Args:
        comparison_data: 模型比较数据，格式为 {model_name: {metric: value, ...}, ...}
        save_path: 保存路径
    """
    plt.figure(figsize=(12, 6))
    
    models = list(comparison_data.keys())
    metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
    metric_labels = ['准确率', '精确率', '召回率', 'F1分数']
    
    x = np.arange(len(models))
    width = 0.2
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        values = [comparison_data[model].get(metric, 0) for model in models]
        bars = plt.bar(x + i * width, values, width, label=label, color=colors[i])
        
        # 添加数值标签
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=9, rotation=0)
    
    plt.xlabel('模型', fontsize=12)
    plt.ylabel('分数', fontsize=12)
    plt.title('模型性能比较', fontsize=14)
    plt.xticks(x + width * 1.5, models)
    plt.legend(loc='lower right')
    plt.ylim(0, 1.15)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"模型比较图已保存到: {save_path}")
    
    plt.close()


def plot_wordcloud(texts, title='词云图', save_path=None):
    """
    绘制词云图
    
    Args:
        texts: 文本列表或Series（已分词，用空格分隔）
        title: 图表标题
        save_path: 保存路径
    """
    try:
        from wordcloud import WordCloud
    except ImportError:
        print("警告: wordcloud库未安装，跳过词云图生成")
        return
    
    # 合并所有文本
    all_text = ' '.join(texts)
    
    # 创建词云
    wordcloud = WordCloud(
        font_path='C:/Windows/Fonts/simhei.ttf',  # Windows中文字体
        width=800,
        height=400,
        background_color='white',
        max_words=200,
        colormap='viridis',
        max_font_size=100,
        random_state=42
    )
    
    try:
        wordcloud.generate(all_text)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=14, pad=10)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"词云图已保存到: {save_path}")
        
        plt.close()
    except Exception as e:
        print(f"生成词云图时出错: {e}")


def plot_sentiment_wordcloud(df, text_column='processed_text', sentiment_column='sentiment', save_path_prefix=None):
    """
    为每个情感类别绘制词云图
    
    Args:
        df: 数据DataFrame
        text_column: 文本列名
        sentiment_column: 情感列名
        save_path_prefix: 保存路径前缀
    """
    sentiments = df[sentiment_column].unique()
    
    for sentiment in sentiments:
        subset = df[df[sentiment_column] == sentiment]
        texts = subset[text_column].dropna()
        
        title = f'{sentiment}评论词云图'
        
        if save_path_prefix:
            save_path = f"{save_path_prefix}_{sentiment}.png"
        else:
            save_path = None
        
        plot_wordcloud(texts, title=title, save_path=save_path)


def plot_rating_distribution(df, rating_column='rating', save_path=None):
    """
    绘制评分分布图
    
    Args:
        df: 数据DataFrame
        rating_column: 评分列名
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 5))
    
    rating_counts = df[rating_column].value_counts().sort_index()
    
    colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#27ae60']
    if len(rating_counts) <= 5:
        bar_colors = colors[:len(rating_counts)]
    else:
        bar_colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(rating_counts)))
    
    bars = plt.bar(rating_counts.index.astype(str), rating_counts.values, color=bar_colors)
    
    plt.xlabel('评分', fontsize=12)
    plt.ylabel('评论数量', fontsize=12)
    plt.title('评分分布', fontsize=14)
    
    # 添加数值标签
    for bar, value in zip(bars, rating_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                str(value), ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"评分分布图已保存到: {save_path}")
    
    plt.close()


def generate_all_visualizations(data_path=None, model_results=None):
    """
    生成所有可视化图表
    
    Args:
        data_path: 数据文件路径
        model_results: 模型结果数据
    """
    print("=" * 60)
    print("生成可视化图表")
    print("=" * 60)
    
    # 加载数据
    if data_path is None:
        data_path = os.path.join(DATA_DIR, 'movie_reviews_sample_processed.csv')
    
    print(f"\n加载数据: {data_path}")
    df = pd.read_csv(data_path, encoding='utf-8-sig')
    
    # 1. 情感分布图
    print("\n1. 生成情感分布图...")
    plot_sentiment_distribution(
        df, 
        save_path=os.path.join(OUTPUT_DIR, '情感分布图.png')
    )
    
    # 2. 评分分布图
    if 'rating' in df.columns:
        print("\n2. 生成评分分布图...")
        plot_rating_distribution(
            df,
            save_path=os.path.join(OUTPUT_DIR, '评分分布图.png')
        )
    
    # 3. 词频统计图
    print("\n3. 生成词频统计图...")
    if 'processed_text' in df.columns:
        from collections import Counter
        all_words = []
        for text in df['processed_text'].dropna():
            words = text.split()
            all_words.extend(words)
        word_freq = Counter(all_words).most_common(30)
        
        plot_word_frequency(
            word_freq,
            title='全部评论高频词Top30',
            top_n=30,
            save_path=os.path.join(OUTPUT_DIR, '词频统计图.png')
        )
    
    # 4. 各情感类别词频图
    print("\n4. 生成各情感类别词频图...")
    for sentiment in df['sentiment'].unique():
        subset = df[df['sentiment'] == sentiment]
        if 'processed_text' in subset.columns:
            all_words = []
            for text in subset['processed_text'].dropna():
                words = text.split()
                all_words.extend(words)
            word_freq = Counter(all_words).most_common(20)
            
            plot_word_frequency(
                word_freq,
                title=f'{sentiment}评论高频词Top20',
                top_n=20,
                save_path=os.path.join(OUTPUT_DIR, f'{sentiment}_词频图.png')
            )
    
    # 5. 词云图
    print("\n5. 生成词云图...")
    try:
        if 'processed_text' in df.columns:
            # 全部评论词云
            plot_wordcloud(
                df['processed_text'].dropna(),
                title='全部评论词云图',
                save_path=os.path.join(OUTPUT_DIR, '词云图_全部.png')
            )
            
            # 各情感类别词云
            plot_sentiment_wordcloud(
                df,
                save_path_prefix=os.path.join(OUTPUT_DIR, '词云图')
            )
    except Exception as e:
        print(f"   词云图生成失败: {e}")
    
    # 6. 模型比较图（如果有模型结果）
    if model_results:
        print("\n6. 生成模型比较图...")
        comparison_data = {}
        for model_name, result in model_results.items():
            comparison_data[model_name] = result['metrics']
        
        plot_model_comparison(
            comparison_data,
            save_path=os.path.join(OUTPUT_DIR, '模型比较图.png')
        )
        
        # 混淆矩阵
        for model_name, result in model_results.items():
            if 'confusion_matrix' in result['metrics']:
                cm = np.array(result['metrics']['confusion_matrix'])
                plot_confusion_matrix(
                    cm,
                    labels=['negative', 'positive', 'neutral'],
                    title=f'{model_name} 混淆矩阵',
                    save_path=os.path.join(OUTPUT_DIR, f'混淆矩阵_{model_name}.png')
                )
    
    print("\n" + "=" * 60)
    print(f"所有图表已保存到: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    generate_all_visualizations()


