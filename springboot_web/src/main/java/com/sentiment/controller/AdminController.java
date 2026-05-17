package com.sentiment.controller;

import com.sentiment.entity.User;
import com.sentiment.repository.AnalysisRecordRepository;
import com.sentiment.service.SentimentService;
import com.sentiment.service.UserService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Sort;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.*;

/**
 * 管理员控制器
 */
@Controller
@RequestMapping("/admin")
public class AdminController {
    
    @Autowired
    private UserService userService;
    
    @Autowired
    private SentimentService sentimentService;
    
    @Autowired
    private AnalysisRecordRepository recordRepository;
    
    /**
     * 管理后台首页
     */
    @GetMapping({"", "/"})
    public String adminIndex(Model model) {
        model.addAttribute("userCount", userService.countUsers());
        model.addAttribute("recordCount", recordRepository.count());
        model.addAttribute("stats", sentimentService.getStatistics());
        model.addAttribute("apiStatus", sentimentService.checkApiHealth());
        return "admin/index";
    }
    
    /**
     * 用户管理页面
     */
    @GetMapping("/users")
    public String userList(@RequestParam(defaultValue = "0") int page,
                           @RequestParam(defaultValue = "10") int size,
                           Model model) {
        Page<User> users = userService.getAllUsers(
                PageRequest.of(page, size, Sort.by("createTime").descending()));
        model.addAttribute("users", users);
        return "admin/users";
    }
    
    /**
     * 分析记录管理页面
     */
    @GetMapping("/records")
    public String recordList(@RequestParam(defaultValue = "0") int page,
                             @RequestParam(defaultValue = "20") int size,
                             Model model) {
        model.addAttribute("records", recordRepository.findAll(
                PageRequest.of(page, size, Sort.by("analyzeTime").descending())));
        model.addAttribute("stats", sentimentService.getStatistics());
        return "admin/records";
    }
    
    /**
     * 删除用户
     */
    @PostMapping("/users/delete/{id}")
    public String deleteUser(@PathVariable Long id) {
        userService.deleteUser(id);
        return "redirect:/admin/users";
    }
    
    /**
     * 切换用户状态
     */
    @PostMapping("/users/toggle/{id}")
    public String toggleUserStatus(@PathVariable Long id) {
        User user = userService.findByUsername(
                userService.getAllUsers(PageRequest.of(0, 1)).getContent().get(0).getUsername()
        ).orElse(null);
        // 简单实现，实际应该根据ID查找
        return "redirect:/admin/users";
    }
}


