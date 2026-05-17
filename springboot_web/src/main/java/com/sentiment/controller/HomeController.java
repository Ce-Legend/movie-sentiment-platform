package com.sentiment.controller;

import com.sentiment.entity.User;
import com.sentiment.service.SentimentService;
import com.sentiment.service.UserService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.core.userdetails.UserDetails;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

/**
 * 主页控制器
 */
@Controller
public class HomeController {
    
    @Autowired
    private UserService userService;
    
    @Autowired
    private SentimentService sentimentService;
    
    /**
     * 首页
     */
    @GetMapping({"/", "/index"})
    public String index(Model model) {
        model.addAttribute("apiStatus", sentimentService.checkApiHealth());
        return "index";
    }
    
    /**
     * 登录页面
     */
    @GetMapping("/login")
    public String login(@RequestParam(required = false) String error,
                        @RequestParam(required = false) String logout,
                        Model model) {
        if (error != null) {
            model.addAttribute("error", "用户名或密码错误");
        }
        if (logout != null) {
            model.addAttribute("message", "已成功退出登录");
        }
        return "login";
    }
    
    /**
     * 注册页面
     */
    @GetMapping("/register")
    public String registerPage() {
        return "register";
    }
    
    /**
     * 处理注册
     */
    @PostMapping("/register")
    public String register(@RequestParam String username,
                           @RequestParam String password,
                           @RequestParam(required = false) String email,
                           Model model) {
        try {
            userService.register(username, password, email);
            return "redirect:/login?registered=true";
        } catch (Exception e) {
            model.addAttribute("error", e.getMessage());
            return "register";
        }
    }
    
    /**
     * 用户仪表板
     */
    @GetMapping("/dashboard")
    public String dashboard(@AuthenticationPrincipal UserDetails userDetails, Model model) {
        User user = userService.findByUsername(userDetails.getUsername()).orElse(null);
        model.addAttribute("user", user);
        model.addAttribute("apiStatus", sentimentService.checkApiHealth());
        model.addAttribute("stats", sentimentService.getStatistics());
        return "dashboard";
    }
    
    /**
     * 情感分析页面
     */
    @GetMapping("/analyze")
    public String analyzePage(@AuthenticationPrincipal UserDetails userDetails, Model model) {
        model.addAttribute("apiStatus", sentimentService.checkApiHealth());
        return "analyze";
    }
    
    /**
     * 分析历史页面
     */
    @GetMapping("/history")
    public String historyPage(@AuthenticationPrincipal UserDetails userDetails, Model model) {
        model.addAttribute("stats", sentimentService.getStatistics());
        return "history";
    }
    
    /**
     * 403 错误页面
     */
    @GetMapping("/403")
    public String forbidden() {
        return "error/403";
    }
}


