# 离线视觉难例与人工复核包

`review_dataset.py`只处理已存原图和冻结复核结果，不调用相机、识别生产pipeline、泵或控制器。

`tools/prepare_visual_review.py`使用显式缓存的固定DINOv2权重做代表图选择，导出原图副本、来源哈希、特征和无旧模型提示的离线HTML标注页面。模型输出不作为真值，初始没有任何独立人工标签。

`tools/review_visual_annotations.py`读取人工导出的JSON，拒绝不匹配的包／图像、重复帧、越界、自交和退化轮廓；保留开发、验证、测试和原排除状态。只有开发划分内明确复核的记录可成为候选标注；原采集验收、物理连接与尺寸资格不随之改变。

完整数量、复现命令和边界见[本轮工作记录](../../docs/controlled_private_action_20261111.md)。

`tools/audit_droplet_failure_modes.py`复用已有候选分支，对冻结原图记录逐门槛拒绝原因及显式强度／平滑对照，不要求补画管壁、不修改训练库。采集前几何提案、查询时间隔离及已发现的主体／间隙混淆见[离线失败审计](../../docs/offline_droplet_failure_audit_20261111.md)。

`capsule_2d.py`提供暗端弧形状候选和有界的过去帧光学变化检查，`tools/evaluate_capsule_2d.py`保存与冻结原候选并列的101片段对照。暗端弧与亮核心画面的适用差异、保留时段失败及不合并测量的约定见[二维主体离线对照](../../docs/capsule_2d_offline_20261111.md)。该模块没有被生产`VisionPipeline`导入。
