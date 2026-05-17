# -*- coding: utf-8 -*-
"""
特征工程模块
包含TF-IDF特征提取、数据集划分等功能
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
import joblib

# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

class FeatureExtractor:
    """特征提取器类"""
    
    def __init__(self, max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.95):
        """
        初始化特征提取器
        
        Args:
            max_features: 最大特征数
            ngram_range: N-gram范围，(1, 2)表示使用unigram和bigram
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        
        # TF-IDF向量化器
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,  # 最小文档频率
            max_df=max_df,  # 最大文档频率
            sublinear_tf=True  # 使用对数TF
        )
        
        # 词频向量化器（用于对比）
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df
        )
        
        self.is_fitted = False
        
    def fit_transform_tfidf(self, texts):
        """
        训练TF-IDF向量化器并转换文本
        
        Args:
            texts: 文本列表或Series
            
        Returns:
            TF-IDF特征矩阵
        """
        print(f"正在进行TF-IDF特征提取...")
        print(f"  - 最大特征数: {self.max_features}")
        print(f"  - N-gram范围: {self.ngram_range}")
        
        features = self.tfidf_vectorizer.fit_transform(texts)
        self.is_fitted = True
        
        print(f"  - 特征矩阵形状: {features.shape}")
        print(f"  - 实际特征数: {len(self.tfidf_vectorizer.get_feature_names_out())}")
        
        return features
    
    def transform_tfidf(self, texts):
        """
        使用已训练的TF-IDF向量化器转换文本
        
        Args:
            texts: 文本列表或Series
            
        Returns:
            TF-IDF特征矩阵
        """
        if not self.is_fitted:
            raise ValueError("TF-IDF向量化器尚未训练，请先调用fit_transform_tfidf")
        
        return self.tfidf_vectorizer.transform(texts)
    
    def get_feature_names(self):
        """获取特征名称（词汇表）"""
        if not self.is_fitted:
            return []
        return self.tfidf_vectorizer.get_feature_names_out()
    
    def get_top_features(self, n=20):
        """
        获取最重要的N个特征词
        
        Args:
            n: 返回的特征数
            
        Returns:
            特征词列表
        """
        feature_names = self.get_feature_names()
        if len(feature_names) == 0:
            return []
        
        # 计算每个特征的平均TF-IDF值
        idf = self.tfidf_vectorizer.idf_
        indices = np.argsort(idf)[:n]
        
        return [(feature_names[i], idf[i]) for i in indices]
    
    def save(self, filepath):
        """保存特征提取器"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # 只保存必要的组件，避免类路径问题
        save_data = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'max_df': self.max_df,
            'is_fitted': self.is_fitted
        }
        joblib.dump(save_data, filepath)
        print(f"特征提取器已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """加载特征提取器"""
        save_data = joblib.load(filepath)
        
        extractor = cls(
            max_features=save_data.get('max_features', 5000),
            ngram_range=save_data.get('ngram_range', (1, 2)),
            min_df=save_data.get('min_df', 2),
            max_df=save_data.get('max_df', 0.95)
        )
        extractor.tfidf_vectorizer = save_data['tfidf_vectorizer']
        extractor.is_fitted = save_data.get('is_fitted', True)
        
        print(f"特征提取器已从 {filepath} 加载")
        return extractor


def prepare_dataset(data_path, text_column='processed_text', label_column='label',
                    test_size=0.2, val_size=0.1, random_state=42):
    """
    准备数据集，包括特征提取和数据划分
    
    Args:
        data_path: 数据文件路径
        text_column: 文本列名
        label_column: 标签列名
        test_size: 测试集比例
        val_size: 验证集比例（从训练集中划分）
        random_state: 随机种子
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, feature_extractor
    """
    print("=" * 60)
    print("准备训练数据集")
    print("=" * 60)
    
    # 加载数据
    print(f"\n1. 加载数据: {data_path}")
    df = pd.read_csv(data_path, encoding='utf-8-sig')
    print(f"   总数据量: {len(df)} 条")
    
    # 检查数据
    print(f"\n2. 数据检查:")
    print(f"   标签分布:")
    print(df[label_column].value_counts())
    
    # 获取文本和标签
    texts = df[text_column].fillna('')
    labels = df[label_column]
    
    # 划分训练集和测试集
    print(f"\n3. 划分数据集:")
    print(f"   测试集比例: {test_size}")
    print(f"   验证集比例: {val_size}")
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    # 从训练集中划分验证集
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio, random_state=random_state, stratify=y_train_val
    )
    
    print(f"   训练集: {len(X_train)} 条")
    print(f"   验证集: {len(X_val)} 条")
    print(f"   测试集: {len(X_test)} 条")
    
    # 特征提取
    print(f"\n4. TF-IDF特征提取:")
    feature_extractor = FeatureExtractor(max_features=5000, ngram_range=(1, 2))
    
    # 在训练集上训练TF-IDF
    X_train_features = feature_extractor.fit_transform_tfidf(X_train)
    
    # 转换验证集和测试集
    X_val_features = feature_extractor.transform_tfidf(X_val)
    X_test_features = feature_extractor.transform_tfidf(X_test)
    
    print(f"\n5. 特征提取完成:")
    print(f"   训练集特征矩阵: {X_train_features.shape}")
    print(f"   验证集特征矩阵: {X_val_features.shape}")
    print(f"   测试集特征矩阵: {X_test_features.shape}")
    
    # 保存特征提取器
    extractor_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
    feature_extractor.save(extractor_path)
    
    # 保存数据集划分信息
    split_info = {
        'train_indices': X_train.index.tolist(),
        'val_indices': X_val.index.tolist(),
        'test_indices': X_test.index.tolist()
    }
    split_path = os.path.join(DATA_DIR, 'data_split.pkl')
    with open(split_path, 'wb') as f:
        pickle.dump(split_info, f)
    print(f"\n   数据划分信息已保存到: {split_path}")
    
    # 显示一些重要特征
    print(f"\n6. 重要特征词 (按IDF值排序):")
    top_features = feature_extractor.get_top_features(20)
    for word, idf in top_features:
        print(f"   {word}: {idf:.4f}")
    
    print("\n" + "=" * 60)
    print("数据准备完成！")
    print("=" * 60)
    
    return (X_train_features, X_val_features, X_test_features, 
            y_train.values, y_val.values, y_test.values, 
            feature_extractor)


def save_features(X_train, X_val, X_test, y_train, y_val, y_test, save_dir=None):
    """
    保存特征数据
    
    Args:
        X_train, X_val, X_test: 特征矩阵
        y_train, y_val, y_test: 标签
        save_dir: 保存目录
    """
    if save_dir is None:
        save_dir = DATA_DIR
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存为pickle格式（sparse矩阵）
    data = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test
    }
    
    save_path = os.path.join(save_dir, 'features.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"特征数据已保存到: {save_path}")


def load_features(load_dir=None):
    """
    加载特征数据
    
    Args:
        load_dir: 加载目录
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    if load_dir is None:
        load_dir = DATA_DIR
    
    load_path = os.path.join(load_dir, 'features.pkl')
    
    with open(load_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"特征数据已从 {load_path} 加载")
    
    return (data['X_train'], data['X_val'], data['X_test'],
            data['y_train'], data['y_val'], data['y_test'])


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='特征工程工具')
    parser.add_argument('--input', type=str, required=True, help='输入预处理后的数据集路径')
    parser.add_argument('--save-features', action='store_true', help='是否保存特征数据')
    
    args = parser.parse_args()
    
    # 准备数据集
    result = prepare_dataset(args.input)
    
    if args.save_features:
        X_train, X_val, X_test, y_train, y_val, y_test, _ = result
        save_features(X_train, X_val, X_test, y_train, y_val, y_test)
