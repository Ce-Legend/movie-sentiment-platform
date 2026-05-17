package com.sentiment.entity;

import jakarta.persistence.*;
import lombok.Data;
import lombok.NoArgsConstructor;
import lombok.AllArgsConstructor;
import java.time.LocalDateTime;

/**
 * 情感分析记录实体类
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
@Entity
@Table(name = "analysis_records")
public class AnalysisRecord {
    
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;
    
    /**
     * 原始评论文本
     */
    @Column(nullable = false, columnDefinition = "TEXT")
    private String originalText;
    
    /**
     * 预处理后的文本
     */
    @Column(columnDefinition = "TEXT")
    private String processedText;
    
    /**
     * 情感分析结果: positive, negative, neutral
     */
    @Column(nullable = false, length = 20)
    private String sentiment;
    
    /**
     * 情感名称: 正面, 负面, 中性
     */
    @Column(length = 20)
    private String sentimentName;
    
    /**
     * 置信度
     */
    private Double confidence;
    
    /**
     * 分析用户ID
     */
    @Column(name = "user_id")
    private Long userId;
    
    /**
     * 分析时间
     */
    @Column(name = "analyze_time")
    private LocalDateTime analyzeTime;
    
    @PrePersist
    protected void onCreate() {
        analyzeTime = LocalDateTime.now();
    }
}


