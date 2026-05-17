-- 电影评论情感分析系统 - 数据库初始化脚本
-- 请在MySQL中执行此脚本

-- 创建数据库
CREATE DATABASE IF NOT EXISTS sentiment_db DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE sentiment_db;

-- 用户表
CREATE TABLE IF NOT EXISTS users (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) NOT NULL UNIQUE,
    password VARCHAR(255) NOT NULL,
    email VARCHAR(100),
    phone VARCHAR(20),
    role VARCHAR(20) NOT NULL DEFAULT 'USER',
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP,
    update_time DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_username (username),
    INDEX idx_email (email)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 分析记录表
CREATE TABLE IF NOT EXISTS analysis_records (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    original_text TEXT NOT NULL,
    processed_text TEXT,
    sentiment VARCHAR(20) NOT NULL,
    sentiment_name VARCHAR(20),
    confidence DOUBLE,
    user_id BIGINT,
    analyze_time DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_user_id (user_id),
    INDEX idx_sentiment (sentiment),
    INDEX idx_analyze_time (analyze_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 如果JPA自动建表，此脚本可选执行
-- 主要用于确保数据库和字符集正确

SELECT '数据库初始化完成！' AS message;


