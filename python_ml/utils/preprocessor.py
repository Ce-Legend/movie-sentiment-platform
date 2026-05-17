# -*- coding: utf-8 -*-
"""
文本预处理模块
包含中文分词、去停用词、文本清洗等功能
"""

import re
import os
import jieba
import jieba.posseg as pseg
import pandas as pd
import numpy as np
from collections import Counter

# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

class TextPreprocessor:
    """文本预处理器类"""
    
    def __init__(self, stopwords_path=None):
        """
        初始化预处理器
        
        Args:
            stopwords_path: 停用词文件路径，如果为None则使用默认路径
        """
        # 加载停用词
        if stopwords_path is None:
            stopwords_path = os.path.join(DATA_DIR, 'stopwords.txt')
        
        self.stopwords = self._load_stopwords(stopwords_path)
        
        # 初始化jieba
        jieba.setLogLevel(jieba.logging.INFO)
        
        print(f"预处理器初始化完成，加载了 {len(self.stopwords)} 个停用词")
    
    def _load_stopwords(self, filepath):
        """加载停用词表"""
        stopwords = set()
        
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip()
                    if word:
                        stopwords.add(word)
        else:
            print(f"警告: 停用词文件不存在 - {filepath}")
        
        # 添加一些基本停用词
        basic_stopwords = {
            '的', '了', '是', '在', '我', '有', '和', '就', '不', '人',
            '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去',
            '你', '会', '着', '没有', '看', '好', '自己', '这', '什么', '没',
            ' ', '\t', '\n', '\r', '，', '。', '！', '？', '、', '；', '：',
            '"', '"', ''', ''', '（', '）', '【', '】', '《', '》', '·',
            ',', '.', '!', '?', ';', ':', '"', "'", '(', ')', '[', ']',
            '~', '～', '...', '…', '-', '—', '_', '/', '\\', '@', '#',
            '$', '%', '^', '&', '*', '+', '=', '|', '<', '>'
        }
        stopwords.update(basic_stopwords)
        
        return stopwords
    
    def clean_text(self, text):
        """
        清洗文本
        - 去除URL
        - 去除@用户
        - 去除多余空白字符
        - 去除HTML标签
        - 保留中文、英文和数字
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        if pd.isna(text) or text is None:
            return ""
        
        text = str(text)
        
        # 去除URL
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # 去除@用户
        text = re.sub(r'@\w+', '', text)
        
        # 去除HTML标签
        text = re.sub(r'<[^>]+>', '', text)
        
        # 去除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 去除表情符号（保留中文表情词汇）
        text = re.sub(r'\[[\w]+\]', '', text)
        
        # 只保留中文、英文、数字和基本标点
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：""''（）【】《》]', ' ', text)
        
        # 去除首尾空白
        text = text.strip()
        
        return text
    
    def tokenize(self, text, use_pos=False, remove_stopwords=True):
        """
        中文分词
        
        Args:
            text: 输入文本
            use_pos: 是否进行词性标注
            remove_stopwords: 是否去除停用词
            
        Returns:
            分词结果列表
        """
        if not text:
            return []
        
        if use_pos:
            # 带词性标注的分词
            words = pseg.cut(text)
            tokens = []
            for word, flag in words:
                if remove_stopwords and word in self.stopwords:
                    continue
                if len(word.strip()) > 0:
                    tokens.append((word, flag))
            return tokens
        else:
            # 普通分词
            words = jieba.cut(text)
            tokens = []
            for word in words:
                if remove_stopwords and word in self.stopwords:
                    continue
                if len(word.strip()) > 0:
                    tokens.append(word)
            return tokens
    
    def process(self, text, return_string=True):
        """
        完整的文本处理流程
        
        Args:
            text: 输入文本
            return_string: 是否返回字符串（用空格连接），否则返回词列表
            
        Returns:
            处理后的文本或词列表
        """
        # 清洗文本
        cleaned_text = self.clean_text(text)
        
        # 分词
        tokens = self.tokenize(cleaned_text, remove_stopwords=True)
        
        if return_string:
            return ' '.join(tokens)
        else:
            return tokens
    
    def process_dataframe(self, df, text_column='review', output_column='processed_text'):
        """
        处理DataFrame中的文本列
        
        Args:
            df: 输入DataFrame
            text_column: 文本列名
            output_column: 输出列名
            
        Returns:
            处理后的DataFrame
        """
        from tqdm import tqdm
        tqdm.pandas(desc="处理文本")
        
        df[output_column] = df[text_column].progress_apply(self.process)
        
        return df
    
    def get_word_frequency(self, texts, top_n=100):
        """
        统计词频
        
        Args:
            texts: 文本列表或Series
            top_n: 返回前N个高频词
            
        Returns:
            词频统计结果
        """
        all_words = []
        
        for text in texts:
            if isinstance(text, str):
                words = text.split()
                all_words.extend(words)
        
        word_counts = Counter(all_words)
        
        return word_counts.most_common(top_n)
    
    def get_sentiment_words(self, df, sentiment_column='sentiment', text_column='processed_text', top_n=50):
        """
        获取不同情感类别的特征词
        
        Args:
            df: 数据DataFrame
            sentiment_column: 情感标签列
            text_column: 处理后的文本列
            top_n: 每个类别返回的词数
            
        Returns:
            各情感类别的特征词
        """
        sentiment_words = {}
        
        for sentiment in df[sentiment_column].unique():
            subset = df[df[sentiment_column] == sentiment]
            words = self.get_word_frequency(subset[text_column], top_n)
            sentiment_words[sentiment] = words
        
        return sentiment_words


def preprocess_dataset(input_path, output_path=None):
    """
    预处理数据集的便捷函数
    
    Args:
        input_path: 输入数据集路径
        output_path: 输出路径，如果为None则自动生成
    """
    print("=" * 60)
    print("开始数据预处理")
    print("=" * 60)
    
    # 加载数据
    print(f"\n1. 加载数据: {input_path}")
    df = pd.read_csv(input_path, encoding='utf-8-sig')
    print(f"   数据量: {len(df)} 条")
    
    # 初始化预处理器
    print("\n2. 初始化预处理器...")
    preprocessor = TextPreprocessor()
    
    # 处理数据
    print("\n3. 处理文本数据...")
    df = preprocessor.process_dataframe(df, text_column='review', output_column='processed_text')
    
    # 统计词频
    print("\n4. 统计词频...")
    word_freq = preprocessor.get_word_frequency(df['processed_text'], top_n=20)
    print("   Top 20 高频词:")
    for word, count in word_freq:
        print(f"      {word}: {count}")
    
    # 获取各情感类别的特征词
    print("\n5. 分析各情感类别特征词...")
    sentiment_words = preprocessor.get_sentiment_words(df, top_n=10)
    for sentiment, words in sentiment_words.items():
        print(f"\n   {sentiment}类别特征词:")
        for word, count in words[:10]:
            print(f"      {word}: {count}")
    
    # 保存处理后的数据
    if output_path is None:
        base_name = os.path.splitext(input_path)[0]
        output_path = f"{base_name}_processed.csv"
    
    print(f"\n6. 保存处理后的数据: {output_path}")
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    # 显示处理后的数据示例
    print("\n处理后的数据示例:")
    print(df[['review', 'processed_text', 'sentiment']].head(5).to_string())
    
    print("\n" + "=" * 60)
    print("数据预处理完成！")
    print("=" * 60)
    
    return df


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='文本预处理工具')
    parser.add_argument('--input', type=str, required=True, help='输入数据集路径')
    parser.add_argument('--output', type=str, help='输出数据集路径')
    
    args = parser.parse_args()
    
    preprocess_dataset(args.input, args.output)


