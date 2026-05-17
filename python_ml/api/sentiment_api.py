# -*- coding: utf-8 -*-
"""
情感分析API服务
使用Flask提供RESTful API接口
"""

import os
import sys

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json

from utils.preprocessor import TextPreprocessor
from models.sentiment_classifier import SentimentClassifier

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False  # 支持中文显示
app.config['JSONIFY_MIMETYPE'] = 'application/json; charset=utf-8'
CORS(app)  # 允许跨域请求

# 全局变量
preprocessor = None
feature_extractor = None
classifier = None

# 情感标签映射
SENTIMENT_MAP = {
    0: {'label': 'negative', 'name': '负面', 'emoji': '😞'},
    1: {'label': 'positive', 'name': '正面', 'emoji': '😊'},
    2: {'label': 'neutral', 'name': '中性', 'emoji': '😐'}
}


def load_models():
    """加载模型和预处理器"""
    global preprocessor, feature_extractor, classifier
    
    print("正在加载模型...")
    
    # 加载预处理器
    preprocessor = TextPreprocessor()
    
    # 加载TF-IDF向量化器
    tfidf_path = os.path.join(PROJECT_ROOT, 'models', 'tfidf_vectorizer.pkl')
    from utils.feature_engineering import FeatureExtractor
    feature_extractor = FeatureExtractor.load(tfidf_path)
    print(f"TF-IDF向量化器已加载: {tfidf_path}")
    
    # 加载分类模型（默认使用SVM）
    model_path = os.path.join(PROJECT_ROOT, 'models', 'svm_model.pkl')
    classifier = SentimentClassifier.load(model_path)
    print(f"分类模型已加载: {model_path}")
    
    print("所有模型加载完成！")


def predict_sentiment(text):
    """
    预测单条文本的情感
    
    Args:
        text: 输入文本
        
    Returns:
        预测结果字典
    """
    # 文本预处理
    processed_text = preprocessor.process(text)
    
    # 特征提取
    features = feature_extractor.transform_tfidf([processed_text])
    
    # 预测
    prediction = classifier.predict(features)[0]
    
    # 获取预测概率（如果支持）
    proba = classifier.predict_proba(features)
    
    # 构建结果
    result = {
        'text': text,
        'processed_text': processed_text,
        'sentiment': SENTIMENT_MAP[prediction]['label'],
        'sentiment_name': SENTIMENT_MAP[prediction]['name'],
        'emoji': SENTIMENT_MAP[prediction]['emoji'],
        'confidence': None
    }
    
    if proba is not None:
        result['confidence'] = float(max(proba[0]))
        result['probabilities'] = {
            'negative': float(proba[0][0]) if len(proba[0]) > 0 else 0,
            'positive': float(proba[0][1]) if len(proba[0]) > 1 else 0,
            'neutral': float(proba[0][2]) if len(proba[0]) > 2 else 0
        }
    
    return result


def predict_batch(texts):
    """
    批量预测文本情感
    
    Args:
        texts: 文本列表
        
    Returns:
        预测结果列表和统计信息
    """
    results = []
    sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
    
    for text in texts:
        result = predict_sentiment(text)
        results.append(result)
        sentiment_counts[result['sentiment']] += 1
    
    # 计算比例
    total = len(texts)
    distribution = {
        sentiment: {
            'count': count,
            'percentage': round(count / total * 100, 2) if total > 0 else 0
        }
        for sentiment, count in sentiment_counts.items()
    }
    
    return {
        'total': total,
        'distribution': distribution,
        'results': results
    }


# ==================== API路由 ====================

@app.route('/')
def index():
    """API首页"""
    return jsonify({
        'name': '电影评论情感分析API',
        'version': '1.0.0',
        'endpoints': {
            '/api/predict': 'POST - 单条文本情感分析',
            '/api/batch_predict': 'POST - 批量文本情感分析',
            '/api/health': 'GET - 健康检查'
        }
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': classifier is not None,
        'message': '服务运行正常'
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    单条文本情感分析
    
    请求体:
    {
        "text": "这部电影太棒了！"
    }
    
    返回:
    {
        "success": true,
        "data": {
            "text": "这部电影太棒了！",
            "sentiment": "positive",
            "sentiment_name": "正面",
            ...
        }
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'success': False,
                'error': '请提供text参数'
            }), 400
        
        text = data['text'].strip()
        
        if not text:
            return jsonify({
                'success': False,
                'error': '文本不能为空'
            }), 400
        
        result = predict_sentiment(text)
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    """
    批量文本情感分析
    
    请求体:
    {
        "texts": ["评论1", "评论2", ...]
    }
    
    返回:
    {
        "success": true,
        "data": {
            "total": 2,
            "distribution": {...},
            "results": [...]
        }
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({
                'success': False,
                'error': '请提供texts参数（文本数组）'
            }), 400
        
        texts = data['texts']
        
        if not isinstance(texts, list):
            return jsonify({
                'success': False,
                'error': 'texts参数必须是数组'
            }), 400
        
        if len(texts) == 0:
            return jsonify({
                'success': False,
                'error': '文本数组不能为空'
            }), 400
        
        # 过滤空文本
        texts = [t.strip() for t in texts if t and t.strip()]
        
        if len(texts) == 0:
            return jsonify({
                'success': False,
                'error': '没有有效的文本'
            }), 400
        
        result = predict_batch(texts)
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/model_info', methods=['GET'])
def model_info():
    """获取模型信息"""
    try:
        info = {
            'model_type': classifier.model_type if classifier else None,
            'is_trained': classifier.is_trained if classifier else False,
            'training_history': classifier.training_history if classifier else {},
            'sentiment_labels': list(SENTIMENT_MAP.values())
        }
        
        return jsonify({
            'success': True,
            'data': info
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ==================== 主程序 ====================

def main():
    """启动API服务"""
    print("=" * 60)
    print("电影评论情感分析API服务")
    print("=" * 60)
    
    # 加载模型
    load_models()
    
    # 启动服务
    print("\n启动Flask服务...")
    print("API地址: http://localhost:5000")
    print("按 Ctrl+C 停止服务")
    print("=" * 60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)


if __name__ == '__main__':
    main()

