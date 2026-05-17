# Movie Sentiment Platform

一个中文文本分类全栈样例：Python 负责文本清洗、TF-IDF 特征和情感模型，Flask 提供预测 API，Spring Boot Web 负责登录、分析页面、历史记录和后台统计。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-ML%20API-000000?logo=flask)
![Spring Boot](https://img.shields.io/badge/Spring%20Boot-3.2-6DB33F?logo=springboot&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20SVM-F7931E)
![License](https://img.shields.io/badge/license-MIT-green)

```mermaid
flowchart LR
    A[评论文本] --> B[清洗 / 分词 / 停用词]
    B --> C[TF-IDF 特征]
    C --> D[SVM / NB / LR]
    D --> E[Flask 预测 API]
    E --> F[Spring Boot Web]
    F --> G[分析记录 / 统计图表]
```

关键词：中文情感分析、电影评论分类、TF-IDF、SVM、Flask API、Spring Boot、Thymeleaf、文本分类 pipeline。

## 🚀 跑一下

公开仓库不附带真实评论数据和训练好的模型。先用自造样例训练一个本地小模型：

```bash
git clone https://github.com/Ce-Legend/movie-sentiment-platform.git
cd movie-sentiment-platform
python -m pip install -r python_ml/requirements.txt
python scripts/train_sample_model.py
```

启动 Python API：

```bash
python python_ml/api/sentiment_api.py
```

测试预测：

```bash
curl -X POST http://localhost:5000/api/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"节奏很顺，表演也自然\"}"
```

启动 Web 系统需要 MySQL：

```powershell
$env:MYSQL_PASSWORD="your-password"
$env:SENTIMENT_API_URL="http://localhost:5000"
cd springboot_web
mvn spring-boot:run
```

访问 `http://localhost:8080`。

## 📦 里面有什么

```text
.
├── python_ml/
│   ├── api/sentiment_api.py        # Flask 预测 API
│   ├── utils/preprocessor.py       # 清洗、分词、停用词
│   ├── utils/feature_engineering.py # TF-IDF 特征
│   └── models/sentiment_classifier.py
├── springboot_web/                 # Spring Boot + Thymeleaf Web
├── examples/sample_reviews.csv     # 自造样例数据
├── scripts/train_sample_model.py   # 本地样例模型训练
└── tests/                          # 不依赖真实数据的轻量测试
```

## 🧭 可复用的做法

### 模型服务和 Web 分开

Python 更适合文本处理和模型推理，Spring Boot 更适合用户、页面、权限和记录管理。这里用 Flask 把模型包成 HTTP API，Web 层只关心请求、响应和历史记录。

### 样例模型可本地生成

真实评论数据和训练产物不放进仓库。`scripts/train_sample_model.py` 用自造样例生成 `tfidf_vectorizer.pkl` 和 `svm_model.pkl`，方便读者先跑通 API。

### 失败状态要能看见

Web 侧会检查 Python API 健康状态。API 离线时页面可以明确提示，避免用户把模型服务未启动误判成文本分析失败。

## API

Python Flask API：

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | 模型服务健康检查 |
| `/api/predict` | POST | 单条文本分类 |
| `/api/batch_predict` | POST | 批量文本分类 |
| `/api/model_info` | GET | 当前模型信息 |

请求示例：

```json
{
  "text": "这部电影节奏很好，结尾也很舒服"
}
```

## 公开版边界

这个仓库只保留代码、样例和运行流程。真实评论数据、训练模型、模型比较文件、压缩包和本地数据库配置都已移除。使用自己的数据训练时，请确认数据来源和使用许可。

## ✅ 测试

```bash
python -m pytest -q
```

测试会用 `examples/sample_reviews.csv` 生成本地模型文件，生成物由 `.gitignore` 排除。

当前本地验证覆盖 Python 编译、样例训练、Flask `/api/health` 和 `/api/predict`。Spring Boot 编译需要 Maven；若当前机器没有 `mvn`，请在安装 Maven 后运行：

```bash
cd springboot_web
mvn -q -DskipTests package
```

## License

MIT
