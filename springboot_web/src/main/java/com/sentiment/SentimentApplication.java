package com.sentiment;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * 电影评论情感分析系统主启动类
 */
@SpringBootApplication
public class SentimentApplication {
    
    public static void main(String[] args) {
        SpringApplication.run(SentimentApplication.class, args);
        System.out.println("============================================");
        System.out.println("  电影评论情感分析系统启动成功！");
        System.out.println("  访问地址: http://localhost:8080");
        System.out.println("============================================");
    }
}


