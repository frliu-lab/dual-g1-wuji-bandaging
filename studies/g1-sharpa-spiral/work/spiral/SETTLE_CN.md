# 第三次交接时右腕和手指的协调

> **全程间距补充**　下文 0.0258 mm 是 10.15–10.86 秒局部结果。补查全程后，最小值在第 6.650 秒，约 0.006 mm。参见[全程复核与改进](RESERVE_CN.md)。

[接卷前后四倍慢放](../../outputs/video_retarget/feed/reliefline3_verified/Grip.mp4) · [32 秒完整包扎](../../outputs/video_retarget/feed/reliefline3_verified/G1_Sharpa_spiral.mp4) · [双步长比较](../../outputs/video_retarget/feed/reliefline3_settle.json) · [复算数据](../../outputs/video_retarget/feed/reliefline3_settle.npz) · [完整任务记录](../../outputs/video_retarget/feed/reliefline3_record.json)

单台 G1 配两只 Sharpa Wave，使用相同控制参数，分别以 0.50 ms 和 0.25 ms 步长从桌面取卷开始连续仿真。左手将带头压在裸前臂模型上，双手交接四次，右手拿剪刀裁断，放回剪刀和余卷后按住带尾，最后双手离开。视频使用 0.50 ms 的轨迹。

与[上一版 arcflow0](CATCH_CN.md)对比，第三次交接期间，25 Hz 下右手指关节加加速度均方根分别下降 **8.0% 和 8.1%**，右腕下降 **3.8% 和 4.1%**。两种步长按同一顺序列出。绕带全程最大受力轴向偏移下降 2.1% 和 0.7%。

## 控制动作

- 右手承重后逐渐修正卷轴姿态。将第三次交接的修正上升时间从 102 ms 延长至 113 ms，保持中点时间，回撤从 69 ms 延长至 75 ms。接卷手持续承重后才允许另一只手松开。
- 右食指和中指随卷轴移动，持卷轴向补偿参数调为 0.18 mm，食指另加 0.25 mm 的短时补偿，法向力目标增量为 0.25 N。第四次交接前短暂提高右手三指的握力目标，限制过量放卷。
- 左手卸力附近的关节目标平滑宽度由 16 ms 增至 20 ms。10.15–10.86 秒期间，左拇指基部外展内收角的目标最多调整 0.85°。用加权雅可比迭代还原拇指、食指和中指三个指腹的目标位置。离卷时左中指回收 0.7°，避开前臂。
- 这些修改作用于动力学积分前的目标。仿真轨迹和视频未作事后平滑。控制器沿用 JointWBC、关节力矩、模拟触觉和柔性布料模型。

## 指掌复核

原先按顶点深度筛查漏掉了左拇指掌骨与掌面之间的边面交叉。重新检查上一版的 [0.50 ms](../../outputs/video_retarget/feed/arcflow0_palm.json) 和 [0.25 ms](../../outputs/video_retarget/feed/arcflow0Half_palm.json) 日志，在 10.374–10.624 秒间各发现 99 个相交采样点。新增 [CGAL 三角面检查](settle_palm.py)后，本版在两次完整轨迹中均为 **0 个**。每次检查 16,001 个时刻，每个时刻覆盖 52 组同手指掌网格，含两侧拇指掌骨。

另用[独立距离检查](settle_gap.py)对 10.15–10.86 秒的左拇指掌骨和手掌复核。两种步长各 356 个采样点，最近间距分别为 0.02579 mm 和 0.02571 mm，同在第 10.438 秒。这段间隙很小，不能据此推断实体手的装配裕量。详见 [0.50 ms](../../outputs/video_retarget/feed/reliefline3_gap.json) 和 [0.25 ms](../../outputs/video_retarget/feed/reliefline3Half_gap.json) 的逐项记录。

左右拇指的 CMC_VL 铰链外壳在模型零位已与掌部相交，作为安装界面单列。指间、双手之间及手与布面的检查另列。刚体接触逐积分步检查，指掌网格检查为 500 Hz。结果不能排除两个采样点之间的瞬时相交。

## 动作平顺性

表内为上一版 → 本版。单位均为 rad/s³，除峰值外均为关节加加速度均方根。以实际关节角做三阶差分，取差分中心时刻。每只手计 22 个手指关节。接卷区间按六指均超过 0.8 N 的重叠段前后各扩 250 ms，并在固定的 9.798–10.676 秒区间比较腕、臂、手指。25 Hz 对应视频帧率，500 Hz 检查快速变化，10 Hz 低通仅用于诊断。

| 部位与采样 | 0.50 ms | 0.25 ms |
| --- | ---: | ---: |
| 右腕 3 关节，25 Hz | 42.53 → 40.92 | 42.54 → 40.80 |
| 右腕 3 关节，500 Hz | 191.14 → 181.05 | 184.72 → 174.52 |
| 右腕单轴峰值，25 Hz | 212.32 → 211.27 | 212.33 → 210.36 |
| 右中指近端指间关节峰值，25 Hz | 250.79 → 231.42 | 251.68 → 231.64 |
| 右臂含腕，25 Hz | 34.86 → 33.83 | 34.89 → 33.76 |
| 右臂和手指合计，25 Hz | 33.05 → 30.88 | 33.12 → 30.87 |
| 右臂和手指合计，500 Hz | 216.20 → 212.24 | 211.36 → 195.45 |
| 第三次交接 · 右手 · 25 Hz | 32.46 → 29.88 | 32.54 → 29.90 |
| 第三次交接 · 左手 · 25 Hz | 120.67 → 116.94 | 120.88 → 117.15 |
| 第三次交接 · 右手 · 10 Hz 低通 | 31.89 → 31.77 | 31.97 → 31.84 |
| 第三次交接 · 左手 · 10 Hz 低通 | 141.45 → 136.29 | 141.67 → 136.51 |
| 第三次交接 · 右手 · 500 Hz 原始角度 | 231.32 → 227.95 | 226.40 → 208.34 |
| 第三次交接 · 左手 · 500 Hz 原始角度 | 269.85 → 267.08 | 265.79 → 259.23 |
| 32 秒全程 · 右手 · 25 Hz | 25.17 → 25.08 | 25.20 → 25.10 |
| 32 秒全程 · 左手 · 25 Hz | 33.69 → 33.31 | 33.74 → 33.37 |
| 32 秒全程 · 右手 · 10 Hz 低通 | 27.75 → 27.75 | 27.78 → 27.77 |
| 32 秒全程 · 左手 · 10 Hz 低通 | 39.15 → 38.63 | 39.21 → 38.69 |
| 32 秒全程 · 右手 · 500 Hz 原始角度 | 115.14 → 114.48 | 110.42 → 108.86 |
| 32 秒全程 · 左手 · 500 Hz 原始角度 | 113.50 → 115.03 | 107.57 → 108.25 |

## 握持、松手和张力

| 绕带阶段 | 0.50 ms | 0.25 ms |
| --- | ---: | ---: |
| 最大受力轴向偏移，mm | 3.011 → 2.948 | 2.962 → 2.941 |
| 右食指受力滑移，mm | 4.885 → 4.745 | 4.827 → 4.740 |
| 左食指受力滑移，mm | 0.816 → 0.726 | 0.777 → 0.725 |
| 六指受力滑移之和，mm | 6.774 → 6.488 | 6.668 → 6.475 |
| 第三次卸力后左食指接触移动，mm | 0.677 → 0.647 | 0.671 → 0.640 |
| 两次卸力后合计接触移动，mm | 2.496 → 2.466 | 2.488 → 2.458 |
| 最低张力，N | 0.1171 → 0.1171 | 0.1110 → 0.1134 |
| 张力第一百分位，N | 0.1337 → 0.1332 | 0.1342 → 0.1343 |
| 张力标准差，N | 0.1312 → 0.1304 | 0.1310 → 0.1305 |
| 最高张力，N | 0.8203 → 0.8203 | 0.8189 → 0.8189 |

第三次交接时，右食指受力轴向偏移峰值在 500 Hz 采样下从 2.775 / 2.733 mm 降至 2.706 / 2.703 mm。接卷后至 11.90 秒，峰值从 3.010 / 2.962 mm 降至 2.894 / 2.891 mm。按积分步统计，绕带全程的最大偏移已提前到第 6.6335 秒的第一次交接之后，仍来自右食指。

卸力后的移动和受力滑移分开统计。表中卸力后的两行由 500 Hz 采样计算，只有相邻两点均有接触时才累计指腹中心的位移。用每个积分步的速度核对，第三次交接中左食指在握力指令归零后仍轻触 10.00 / 9.75 ms，接触期间的移动从 0.686 / 0.674 mm 增至 0.720 / 0.706 mm，提前 69.50 / 69.75 ms 脱离卷面后才到卷边。500 Hz 采样会漏掉接触边界附近的移动。

右手交接窗口内的加加速度均方根在原始 500 Hz 下也下降，但两种步长下左手全程的 500 Hz 均方根略有上升。右腕的 25 Hz 峰值降幅小于均方根降幅。

[卸力采样](../../outputs/video_retarget/feed/reliefline3_glide.json) · [逐步张力及滑移](../../outputs/video_retarget/feed/reliefline3_glide.npz) · [慢放曲线和视频校验](../../outputs/video_retarget/feed/reliefline3_verified/grip_checks.json)

## 完整任务

| 步长，ms | 检查步数 | 最少圈数 | 推进，mm | 六指各超过 0.8 N 最短重叠，ms | 按压后最少粘接点 | 松手观察，秒 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 64,241 | 2.179 | 44.22 | 244 | 9/11 | 3.79 |
| 0.25 | 128,481 | 2.179 | 44.23 | 242 | 9/11 | 3.79 |

两次仿真各通过 16 项任务检查，第三次交接时六指共同承重均持续 376 ms。卷心最大位置差为 0.055 mm，剪具对应点最大差为 0.009 mm。

| 检查内容 | 0.50 ms | 0.25 ms |
| --- | --- | --- |
| 完整包扎 | [记录](../../outputs/video_retarget/feed/reliefline3_audit.json) | [记录](../../outputs/video_retarget/feed/reliefline3Half_audit.json) |
| 同手指掌三角面 | [记录](../../outputs/video_retarget/feed/reliefline3_palm.json) | [记录](../../outputs/video_retarget/feed/reliefline3Half_palm.json) |
| 指间与两手之间 | [记录](../../outputs/video_retarget/feed/reliefline3_self.json) | [记录](../../outputs/video_retarget/feed/reliefline3Half_self.json) |
| 手与布面 | [记录](../../outputs/video_retarget/feed/reliefline3_dense.json) | [记录](../../outputs/video_retarget/feed/reliefline3Half_dense.json) |
| 姿态及角速度统计 | [记录](../../outputs/video_retarget/feed/reliefline3_motion.json) | [记录](../../outputs/video_retarget/feed/reliefline3Half_motion.json) |
| 卷面与布料 | [记录](../../outputs/video_retarget/feed/reliefline3_hub.json) | [记录](../../outputs/video_retarget/feed/reliefline3Half_hub.json) |

## 复现与限制

仿真没有实体手或真实材料标定，未进行人体试验。关节平顺性是动作质量的一项指标。原片已有底层，本地对照把原片 01:15–01:23 的 200 帧与仿真第 5.60–13.60 秒逐帧同步。其他时段是仿真扩展。第三次交接的[本地慢放程序](settle_sync.py)将 40 帧原片逐帧保持四个播放帧，右侧取 160 个不同的仿真时刻。两侧共用时钟，不保证接触事件逐帧一致。公开录像只含机器人。

在本目录中，前两条命令只需 NumPy 和公开记录。重跑仿真还需要[项目环境和资产](NIP_CN.md)、参考轨迹及历史对照日志。在未存有同名原始日志的目录运行，以免覆盖已验证数据。

~~~powershell
python settle_evidence.py reliefline3
python glide_evidence.py reliefline3
python -m unittest test_settle test_handoff test_glide test_velvet test_feather test_axis test_winding test_nip test_feed_cylinder
python handoff_trials.py reliefline3 --full --jobs 2
python nip_batch.py reliefline3 reliefline3Half
python settle_palm.py reliefline3 reliefline3Half
python settle_gap.py reliefline3 reliefline3Half
python settle_release.py reliefline3 --render
~~~

