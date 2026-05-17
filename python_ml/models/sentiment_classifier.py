# -*- coding: utf-8 -*-
"""
情感分类模型模块
包含SVM、朴素贝叶斯、逻辑回归等模型的训练和评估
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import GridSearchCV, cross_val_score
import joblib
import time

# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

# 情感标签映射
SENTIMENT_LABELS = {0: '负面', 1: '正面', 2: '中性'}
SENTIMENT_NAMES = ['negative', 'positive', 'neutral']


class SentimentClassifier:
    """情感分类器类"""
    
    def __init__(self, model_type='svm'):
        """
        初始化分类器
        
        Args:
            model_type: 模型类型，可选 'svm', 'naive_bayes', 'logistic_regression', 'ensemble'
        """
        self.model_type = model_type
        self.model = None
        self.is_trained = False
        self.training_history = {}
        
        # 创建模型
        self._create_model()
        
    def _create_model(self):
        """创建模型实例"""
        if self.model_type == 'svm':
            # 线性SVM，适合高维稀疏数据
            self.model = LinearSVC(
                C=1.0,
                max_iter=10000,
                random_state=42,
                class_weight='balanced'
            )
        elif self.model_type == 'naive_bayes':
            # 多项式朴素贝叶斯，适合文本分类
            self.model = MultinomialNB(alpha=0.1)
        elif self.model_type == 'logistic_regression':
            # 逻辑回归
            self.model = LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42,
                class_weight='balanced',
                solver='lbfgs',
                multi_class='multinomial'
            )
        elif self.model_type == 'ensemble':
            # 集成模型
            svm = LinearSVC(C=1.0, max_iter=10000, random_state=42)
            nb = MultinomialNB(alpha=0.1)
            lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42, solver='lbfgs')
            
            self.model = VotingClassifier(
                estimators=[('svm', svm), ('nb', nb), ('lr', lr)],
                voting='hard'
            )
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            
        Returns:
            训练历史信息
        """
        print(f"\n开始训练 {self.model_type} 模型...")
        start_time = time.time()
        
        # 训练模型
        self.model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        self.is_trained = True
        
        # 计算训练集指标
        train_pred = self.model.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)
        train_f1 = f1_score(y_train, train_pred, average='weighted')
        
        self.training_history = {
            'model_type': self.model_type,
            'training_time': training_time,
            'train_accuracy': train_acc,
            'train_f1': train_f1,
            'train_samples': len(y_train)
        }
        
        print(f"训练完成！耗时: {training_time:.2f}秒")
        print(f"训练集准确率: {train_acc:.4f}")
        print(f"训练集F1分数: {train_f1:.4f}")
        
        # 如果提供了验证集
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_acc = accuracy_score(y_val, val_pred)
            val_f1 = f1_score(y_val, val_pred, average='weighted')
            
            self.training_history['val_accuracy'] = val_acc
            self.training_history['val_f1'] = val_f1
            self.training_history['val_samples'] = len(y_val)
            
            print(f"验证集准确率: {val_acc:.4f}")
            print(f"验证集F1分数: {val_f1:.4f}")
        
        return self.training_history
    
    def predict(self, X):
        """
        预测
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测标签
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        预测概率（如果模型支持）
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测概率
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            # SVM等模型可能不支持predict_proba
            return None
    
    def evaluate(self, X_test, y_test, detailed=True):
        """
        评估模型
        
        Args:
            X_test: 测试特征
            y_test: 测试标签
            detailed: 是否显示详细报告
            
        Returns:
            评估指标字典
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        y_pred = self.predict(X_test)
        
        # 计算各项指标
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_weighted': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
        }
        
        if detailed:
            print(f"\n{'='*60}")
            print(f"{self.model_type} 模型评估结果")
            print(f"{'='*60}")
            print(f"\n准确率 (Accuracy): {metrics['accuracy']:.4f}")
            print(f"\n加权指标:")
            print(f"  精确率 (Precision): {metrics['precision_weighted']:.4f}")
            print(f"  召回率 (Recall): {metrics['recall_weighted']:.4f}")
            print(f"  F1分数 (F1-Score): {metrics['f1_weighted']:.4f}")
            print(f"\n宏平均指标:")
            print(f"  精确率 (Precision): {metrics['precision_macro']:.4f}")
            print(f"  召回率 (Recall): {metrics['recall_macro']:.4f}")
            print(f"  F1分数 (F1-Score): {metrics['f1_macro']:.4f}")
            
            print(f"\n分类报告:")
            # 获取实际出现的类别
            unique_labels = sorted(set(y_test) | set(y_pred))
            target_names = [SENTIMENT_NAMES[i] for i in unique_labels]
            print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
            
            print(f"\n混淆矩阵:")
            cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
            print(pd.DataFrame(cm, index=target_names, columns=target_names))
        
        # 保存混淆矩阵
        metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
        metrics['y_pred'] = y_pred
        
        return metrics
    
    def cross_validate(self, X, y, cv=5):
        """
        交叉验证
        
        Args:
            X: 特征矩阵
            y: 标签
            cv: 折数
            
        Returns:
            交叉验证分数
        """
        print(f"\n进行 {cv} 折交叉验证...")
        
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='f1_weighted')
        
        print(f"交叉验证F1分数: {scores}")
        print(f"平均F1分数: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return scores
    
    def save(self, filepath=None):
        """保存模型"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, f'{self.model_type}_model.pkl')
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'training_history': self.training_history
        }
        
        joblib.dump(model_data, filepath)
        print(f"模型已保存到: {filepath}")
        
        return filepath
    
    @classmethod
    def load(cls, filepath):
        """加载模型"""
        model_data = joblib.load(filepath)
        
        classifier = cls(model_type=model_data['model_type'])
        classifier.model = model_data['model']
        classifier.is_trained = model_data['is_trained']
        classifier.training_history = model_data['training_history']
        
        print(f"模型已从 {filepath} 加载")
        
        return classifier


def train_all_models(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    训练所有模型并比较
    
    Args:
        X_train, y_train: 训练数据
        X_val, y_val: 验证数据
        X_test, y_test: 测试数据
        
    Returns:
        所有模型的结果
    """
    print("=" * 60)
    print("开始训练所有模型")
    print("=" * 60)
    
    model_types = ['svm', 'naive_bayes', 'logistic_regression']
    results = {}
    best_model = None
    best_f1 = 0
    
    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"训练模型: {model_type}")
        print(f"{'='*60}")
        
        # 创建并训练模型
        classifier = SentimentClassifier(model_type=model_type)
        classifier.train(X_train, y_train, X_val, y_val)
        
        # 在测试集上评估
        metrics = classifier.evaluate(X_test, y_test)
        
        # 保存模型
        classifier.save()
        
        # 记录结果
        results[model_type] = {
            'classifier': classifier,
            'metrics': metrics,
            'training_history': classifier.training_history
        }
        
        # 记录最佳模型
        if metrics['f1_weighted'] > best_f1:
            best_f1 = metrics['f1_weighted']
            best_model = model_type
    
    # 打印比较结果
    print("\n" + "=" * 60)
    print("模型比较结果")
    print("=" * 60)
    
    comparison_data = []
    for model_type, result in results.items():
        comparison_data.append({
            '模型': model_type,
            '准确率': f"{result['metrics']['accuracy']:.4f}",
            'F1分数(加权)': f"{result['metrics']['f1_weighted']:.4f}",
            '精确率': f"{result['metrics']['precision_weighted']:.4f}",
            '召回率': f"{result['metrics']['recall_weighted']:.4f}",
            '训练时间(秒)': f"{result['training_history']['training_time']:.2f}"
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))
    
    print(f"\n最佳模型: {best_model} (F1分数: {best_f1:.4f})")
    
    # 保存比较结果
    comparison_path = os.path.join(MODELS_DIR, 'model_comparison.csv')
    comparison_df.to_csv(comparison_path, index=False, encoding='utf-8-sig')
    print(f"比较结果已保存到: {comparison_path}")
    
    return results, best_model


def load_features_and_train():
    """加载特征并训练模型"""
    # 加载特征数据
    features_path = os.path.join(DATA_DIR, 'features.pkl')
    
    print(f"加载特征数据: {features_path}")
    with open(features_path, 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train']
    X_val = data['X_val']
    X_test = data['X_test']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    
    print(f"训练集: {X_train.shape}")
    print(f"验证集: {X_val.shape}")
    print(f"测试集: {X_test.shape}")
    
    # 训练所有模型
    results, best_model = train_all_models(X_train, y_train, X_val, y_val, X_test, y_test)
    
    return results, best_model


if __name__ == '__main__':
    results, best_model = load_features_and_train()


