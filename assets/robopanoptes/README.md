# RoboPanoptes

[官方 robot 目录](https://github.com/real-stanford/RoboPanoptes/tree/765bf79dfdb9cc8f9a1baacb0e928df10f0e9c48/robot) · [MIT 许可](LICENSE)

原样导入 snake_up.xml 和它引用的 base_link.STL、body_module.STL、head_module.STL。文件与上游提交逐字节一致。官方模型使用八个重复模块、一个头部及固定底座。相邻关节相距 47.5 mm。末端位置和 Jacobian 取自 head_center，21 个相机位置在 XML 中定义为站点。

三个演示在世界坐标中将底座安装于 (0.18, 0, 0.105) m，尺寸不变。快递场景的底座支架和调平推板是课程演示附件，未包含在独立模型中。其他场景的夹取和释放是程序事件，官方头部不带夹爪。扫掠预测使用各网格的局部包围盒和运动学误差界，未模拟真实接触。
