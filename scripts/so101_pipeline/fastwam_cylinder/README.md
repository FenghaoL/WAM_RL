# FastWAM cylinder experiments

四项训练、公开权重与优化器说明见
[完整文档](../../../docs/project/FASTWAM_CYLINDER_SFT_AND_CORRECTION_20261105_ZH.md)。

当前队列：`runs/fastwam_cylinder_20261105/queue.json`。
顺序：Franka joint → cylinder demo SFT；RoboCOIN → 同样 demo SFT 对照；
再从 Franka SFT 分别启动 action-only / full-video correction 两个独立分叉。

Native FastWAM：无 history、无 offset/OVCR，49 原始帧 → 13 视频帧＋48 动作，
服务返回完整 `(48, 6)` 动作块，客户端的执行长度与重规划频率单独设置；此前仅返回前 8 个动作的服务配置已于 2026-11-15 修正。所有阶段仅初始化权重，每阶段只保留最新一份权重，无 optimizer state。
