package com.sentiment.controller;

import com.sentiment.entity.User;
import com.sentiment.service.SentimentService;
import com.sentiment.service.UserService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.core.userdetails.UserDetails;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * REST API 控制器
 */
@RestController
@RequestMapping("/api")
public class ApiController {
    
    @Autowired
    private SentimentService sentimentService;
    
    @Autowired
    private UserService userService;
    
    /**
     * 单条文本情感分析
     */
    @PostMapping("/analyze")
    public ResponseEntity<Map<String, Object>> analyze(
            @RequestBody Map<String, String> request,
            @AuthenticationPrincipal UserDetails userDetails) {
        
        String text = request.get("text");
        if (text == null || text.trim().isEmpty()) {
            Map<String, Object> error = new HashMap<>();
            error.put("success", false);
            error.put("error", "请输入评论文本");
            return ResponseEntity.badRequest().body(error);
        }
        
        Long userId = null;
        if (userDetails != null) {
            User user = userService.findByUsername(userDetails.getUsername()).orElse(null);
            if (user != null) {
                userId = user.getId();
            }
        }
        
        Map<String, Object> result = sentimentService.analyzeText(text.trim(), userId);
        return ResponseEntity.ok(result);
    }
    
    /**
     * 批量文本情感分析
     */
    @PostMapping("/analyze/batch")
    public ResponseEntity<Map<String, Object>> analyzeBatch(
            @RequestBody Map<String, List<String>> request,
            @AuthenticationPrincipal UserDetails userDetails) {
        
        List<String> texts = request.get("texts");
        if (texts == null || texts.isEmpty()) {
            Map<String, Object> error = new HashMap<>();
            error.put("success", false);
            error.put("error", "请输入评论文本列表");
            return ResponseEntity.badRequest().body(error);
        }
        
        Long userId = null;
        if (userDetails != null) {
            User user = userService.findByUsername(userDetails.getUsername()).orElse(null);
            if (user != null) {
                userId = user.getId();
            }
        }
        
        Map<String, Object> result = sentimentService.analyzeBatch(texts, userId);
        return ResponseEntity.ok(result);
    }
    
    /**
     * 获取统计数据
     */
    @GetMapping("/statistics")
    public ResponseEntity<Map<String, Object>> getStatistics() {
        Map<String, Object> stats = sentimentService.getStatistics();
        return ResponseEntity.ok(stats);
    }
    
    /**
     * 检查API状态
     */
    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> health() {
        Map<String, Object> result = new HashMap<>();
        result.put("webStatus", "healthy");
        result.put("mlApiStatus", sentimentService.checkApiHealth() ? "healthy" : "unavailable");
        return ResponseEntity.ok(result);
    }
    
    /**
     * 公开API - 无需登录的情感分析
     */
    @PostMapping("/public/analyze")
    public ResponseEntity<Map<String, Object>> publicAnalyze(
            @RequestBody Map<String, String> request) {
        
        String text = request.get("text");
        if (text == null || text.trim().isEmpty()) {
            Map<String, Object> error = new HashMap<>();
            error.put("success", false);
            error.put("error", "请输入评论文本");
            return ResponseEntity.badRequest().body(error);
        }
        
        Map<String, Object> result = sentimentService.analyzeText(text.trim(), null);
        return ResponseEntity.ok(result);
    }
}


