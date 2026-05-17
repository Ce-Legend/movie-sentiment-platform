package com.sentiment.repository;

import com.sentiment.entity.AnalysisRecord;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;
import java.util.List;
import java.util.Map;

/**
 * 分析记录数据访问接口
 */
@Repository
public interface AnalysisRecordRepository extends JpaRepository<AnalysisRecord, Long> {
    
    /**
     * 根据用户ID查询分析记录
     */
    Page<AnalysisRecord> findByUserIdOrderByAnalyzeTimeDesc(Long userId, Pageable pageable);
    
    /**
     * 统计各情感类别数量
     */
    @Query("SELECT a.sentiment, COUNT(a) FROM AnalysisRecord a GROUP BY a.sentiment")
    List<Object[]> countBySentiment();
    
    /**
     * 统计用户分析次数
     */
    long countByUserId(Long userId);
    
    /**
     * 获取最近的分析记录
     */
    List<AnalysisRecord> findTop10ByOrderByAnalyzeTimeDesc();
}


