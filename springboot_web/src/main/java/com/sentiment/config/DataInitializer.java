package com.sentiment.config;

import com.sentiment.service.UserService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.CommandLineRunner;
import org.springframework.stereotype.Component;

/**
 * 数据初始化配置
 * 应用启动时自动初始化管理员账户
 */
@Component
public class DataInitializer implements CommandLineRunner {
    
    @Autowired
    private UserService userService;
    
    @Override
    public void run(String... args) {
        // 初始化管理员账户
        userService.initAdminUser();
    }
}


