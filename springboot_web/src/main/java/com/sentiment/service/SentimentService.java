package com.sentiment.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sentiment.entity.AnalysisRecord;
import com.sentiment.repository.AnalysisRecordRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Mono;

import java.util.*;

/**
 * 情感分析服务类
 * 负责调用Python Flask API进行情感分析
 */
@Service
public class SentimentService {
    
    @Value("${sentiment.api.url}")
    private String apiUrl;
    
    @Autowired
    private AnalysisRecordRepository recordRepository;
    
    private final WebClient webClient;
    private final ObjectMapper objectMapper;
    
    public SentimentService(WebClient.Builder webClientBuilder) {
        this.webClient = webClientBuilder.build();
        this.objectMapper = new ObjectMapper();
    }
    
    /**
     * 分析单条评论
     * @param text 评论文本
     * @param userId 用户ID
     * @return 分析结果
     */
    public Map<String, Object> analyzeText(String text, Long userId) {
        Map<String, Object> result = new HashMap<>();
        
        try {
            // 调用Python API
            Map<String, String> requestBody = new HashMap<>();
            requestBody.put("text", text);
            
            String response = webClient.post()
                    .uri(apiUrl + "/api/predict")
                    .contentType(MediaType.APPLICATION_JSON)
                    .bodyValue(requestBody)
                    .retrieve()
                    .bodyToMono(String.class)
                    .block();
            
            // 解析响应
            JsonNode jsonNode = objectMapper.readTree(response);
            
            if (jsonNode.get("success").asBoolean()) {
                JsonNode data = jsonNode.get("data");
                
                result.put("success", true);
                result.put("text", data.get("text").asText());
                result.put("processedText", data.get("processed_text").asText());
                result.put("sentiment", data.get("sentiment").asText());
                result.put("sentimentName", data.get("sentiment_name").asText());
                result.put("emoji", data.get("emoji").asText());
                
                if (data.has("confidence") && !data.get("confidence").isNull()) {
                    result.put("confidence", data.get("confidence").asDouble());
                }
                
                // 保存分析记录
                saveRecord(text, data, userId);
                
            } else {
                result.put("success", false);
                result.put("error", jsonNode.get("error").asText());
            }
            
        } catch (Exception e) {
            result.put("success", false);
            result.put("error", "分析失败: " + e.getMessage());
        }
        
        return result;
    }
    
    /**
     * 批量分析评论
     * @param texts 评论文本列表
     * @param userId 用户ID
     * @return 分析结果
     */
    public Map<String, Object> analyzeBatch(List<String> texts, Long userId) {
        Map<String, Object> result = new HashMap<>();
        
        try {
            // 调用Python API
            Map<String, Object> requestBody = new HashMap<>();
            requestBody.put("texts", texts);
            
            String response = webClient.post()
                    .uri(apiUrl + "/api/batch_predict")
                    .contentType(MediaType.APPLICATION_JSON)
                    .bodyValue(requestBody)
                    .retrieve()
                    .bodyToMono(String.class)
                    .block();
            
            // 解析响应
            JsonNode jsonNode = objectMapper.readTree(response);
            
            if (jsonNode.get("success").asBoolean()) {
                JsonNode data = jsonNode.get("data");
                
                result.put("success", true);
                result.put("total", data.get("total").asInt());
                result.put("distribution", objectMapper.convertValue(
                        data.get("distribution"), Map.class));
                
                // 解析每条结果
                List<Map<String, Object>> resultsList = new ArrayList<>();
                for (JsonNode item : data.get("results")) {
                    Map<String, Object> itemResult = new HashMap<>();
                    itemResult.put("text", item.get("text").asText());
                    itemResult.put("sentiment", item.get("sentiment").asText());
                    itemResult.put("sentimentName", item.get("sentiment_name").asText());
                    itemResult.put("emoji", item.get("emoji").asText());
                    resultsList.add(itemResult);
                    
                    // 保存分析记录
                    saveRecord(item.get("text").asText(), item, userId);
                }
                result.put("results", resultsList);
                
            } else {
                result.put("success", false);
                result.put("error", jsonNode.get("error").asText());
            }
            
        } catch (Exception e) {
            result.put("success", false);
            result.put("error", "批量分析失败: " + e.getMessage());
        }
        
        return result;
    }
    
    /**
     * 保存分析记录
     */
    private void saveRecord(String text, JsonNode data, Long userId) {
        try {
            AnalysisRecord record = new AnalysisRecord();
            record.setOriginalText(text);
            record.setProcessedText(data.get("processed_text").asText());
            record.setSentiment(data.get("sentiment").asText());
            record.setSentimentName(data.get("sentiment_name").asText());
            
            if (data.has("confidence") && !data.get("confidence").isNull()) {
                record.setConfidence(data.get("confidence").asDouble());
            }
            
            record.setUserId(userId);
            
            recordRepository.save(record);
        } catch (Exception e) {
            // 忽略保存错误，不影响主流程
            System.err.println("保存分析记录失败: " + e.getMessage());
        }
    }
    
    /**
     * 获取统计数据
     */
    public Map<String, Object> getStatistics() {
        Map<String, Object> stats = new HashMap<>();
        
        // 总分析次数
        stats.put("totalCount", recordRepository.count());
        
        // 各情感类别统计
        List<Object[]> sentimentCounts = recordRepository.countBySentiment();
        Map<String, Long> sentimentStats = new HashMap<>();
        for (Object[] row : sentimentCounts) {
            sentimentStats.put((String) row[0], (Long) row[1]);
        }
        stats.put("sentimentCounts", sentimentStats);
        
        // 最近分析记录
        stats.put("recentRecords", recordRepository.findTop10ByOrderByAnalyzeTimeDesc());
        
        return stats;
    }
    
    /**
     * 检查Python API是否可用
     */
    public boolean checkApiHealth() {
        try {
            String response = webClient.get()
                    .uri(apiUrl + "/api/health")
                    .retrieve()
                    .bodyToMono(String.class)
                    .block();
            
            JsonNode jsonNode = objectMapper.readTree(response);
            return "healthy".equals(jsonNode.get("status").asText());
            
        } catch (Exception e) {
            return false;
        }
    }
}


