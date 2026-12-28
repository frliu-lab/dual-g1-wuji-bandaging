# Sharpa 双手交接与 G1 放剪、压尾和回撤

[32 秒全身与手部](../../outputs/video_retarget/feed/bte1_verified/G1_Sharpa_body.mp4) · [上版与本版全身对比](../../outputs/video_retarget/feed/bte1_verified/G1_Sharpa_posture.mp4) · [手部慢放](../../outputs/video_retarget/feed/bte1_verified/Grip.mp4) · [裁剪特写](../../outputs/video_retarget/feed/bte1_verified/Sharpa_cut_withdraw.mp4) · [完整俯视](../../outputs/video_retarget/feed/bte1_verified/G1_Sharpa_spiral.mp4)

同一组参数分别按 0.50 和 0.25 ms 积分。每条 32 秒轨迹从固定裸前臂开始，完成取卷、固定带头、四次交接、螺旋绕带、取剪裁断、压尾和松手后的观察。全身三视图采用细步长，完整俯视采用粗步长。机器人全身与手部来源于同一条动力学轨迹。

本地另有真人同步版。[原片](https://www.bilibili.com/video/BV1F94y1L7Mg/)只有手臂近景，已有底层包扎。原片 01:15–01:23 对应仿真 5.60–13.60 秒，共 200 帧。其余步骤由仿真扩展，公开仓库仅含机器人影片。腰腿动作没有真人全身参考。

## 手部变化

粗步长左手全程 RMS 降低 1.69%，第四次交接的峰值降低 3.51%，交接段 RMS 降低 19.63%。细步长的相应降幅为 0.79%、1.75% 和 25.73%。交接段按积分步统计。剪断前最低张力在粗步长下降约 0.42 mN，细步长提高约 0.35 mN，均保持正张力。

与[上一版 wlc3](WILLOW_CN.md)比较。500 Hz 全程 RMS 取 22 个左手关节的 15,998 个三阶差分时刻，覆盖 32 秒。第四次交接为 11.70–12.70 秒，峰值取所有关节的最大绝对角加加速度。各步长按自己的采样频率计算，单位 rad/s³。下表箭头左侧为上版，右侧为 bte1。

| 指标 | 0.50 ms | 0.25 ms |
| --- | ---: | ---: |
| 左手全程 RMS，500 Hz | 83.287 → 81.882 | 79.387 → 78.757 |
| 左手高于 25 Hz 的 RMS | 60.733 → 58.883 | 54.571 → 53.749 |
| 交接峰值，积分步 | 10757.075 → 10379.237 | 17708.547 → 17398.484 |
| 交接 RMS，积分步 | 783.078 → 629.344 | 554.196 → 411.597 |
| 交接峰值，500 Hz | 3140.849 → 2995.316 | 2365.116 → 1788.578 |
| 交接 RMS，500 Hz | 159.756 → 156.582 | 146.831 → 144.036 |
| 左食指初触力，N | 0.091609 → 0.091609 | 0.104310 → 0.104310 |
| 初触后 10 ms 冲量，mN·s | 0.757974 → 0.757974 | 0.554003 → 0.554003 |
| 初触后 20 ms 冲量，mN·s | 2.961743 → 2.961743 | 2.498248 → 2.498248 |
| 绕带左食指累计滑移，mm | 0.090829 → 0.090829 | 0.088671 → 0.088664 |
| 绕带右食指累计滑移，mm | 4.037169 → 4.034074 | 3.961358 → 3.959095 |
| 最大轴向偏移，mm | 2.876497 → 2.876497 | 2.871378 → 2.871378 |
| 左拇指与掌面最小间距，μm | 65.51355 → 65.51355 | 65.50995 → 65.50995 |
| 最低绕带张力，mN | 124.703 → 124.703 | 118.372 → 118.372 |
| 剪断前最低张力，mN | 51.025 → 50.601 | 49.683 → 50.029 |

初触力取第一次正法向力，冲量按原始步长对法向力积分。左食指初触后 20 ms 内沿用上版控制，之后才逐步增加接触力矩反馈的时间常数，平滑接卷指令。持卷和放卷阶段再对触觉补偿力矩做渐进混合。所有变动均发生在电机限幅和动力学积分之前。指垫摩擦、接触刚度、张力模型和原始力记录保持原定义。角加加速度衡量关节运动的突变，力冲量单独报告。

## 全身协同

放剪时，骨盆向持卷侧转移，腰部随右手转动并前倾，双膝配合下探。压尾后，重心随右手撤离逐渐回正。手腕目标按调整后的肩部姿态重算。原来 22.90–23.45 秒的腰腿停顿以连续过渡替代。采用同一机位、同一时钟对照两版细步长仿真，20.50–31.50 秒按半速播放，共 550 帧。图中曲线使用 500 Hz 实际腰部俯仰角。

| 20.50–31.50 秒 | 0.50 ms | 0.25 ms |
| --- | ---: | ---: |
| 骨盆侧倾与腰部角加速度峰值，rad/s² | 0.57812 → 0.39827 | 0.57812 → 0.39827 |
| 骨盆侧倾与腰部角加加速度 RMS，rad/s³ | 0.69656 → 0.51762 | 0.68581 → 0.50290 |
| 双膝角加加速度 RMS，rad/s³ | 1.93033 → 1.29069 | 1.92898 → 1.28896 |
| 原停顿区间腰部俯仰角变化，° | 0.00000 → 0.87663 | 0.00000 → 0.87663 |

两条轨迹均在 5.60–31.50 秒连续检查 12,801 个 300 ms 滑动窗口。分别由实测角位移、速度积分与控制目标比对，允许换向时速度瞬间为零。取卷初段保持上版站姿。额外测试的四组开场重心转移都未通过交接筛查，其中两组出现左食指触碰后短暂分离，未用于成片。

## 完整动作复核

| 指标 | 0.50 ms | 0.25 ms |
| --- | ---: | ---: |
| 四次交接最短共同承载，ms | 248 | 246 |
| 最少绕带圈数 | 2.179 | 2.179 |
| 螺旋推进距离，mm | 44.123 | 44.118 |
| 剪断时刻，s | 20.60200 | 20.60175 |
| 按压后保留的最少粘接点数 | 9 | 9 |
| 松手后观察，s | 3.794 | 3.794 |
| 松手后最大位移，mm | 0.000261 | 0.000281 |

两步长之间卷体最大位置差 0.1076 mm，剪刀端点最大差 0.0071 mm。每条通过 16 项任务检查，另有 34 和 31 项手部对照条件。筛查 26 组参数，共 31 次仿真，其中 19 条完成全程积分。仅最终版本的完整复核作为验收依据。408 项自动测试通过。

逐积分步检查刚体违规接触与左拇指掌骨到掌面间距。以 500 Hz 检查指间、双手、指掌及手布网格，以 100 Hz 检查卷体与布面，后者容差为 0.01 mm。零位已存在的 CMC_VL 安装壳重叠单列。未发现新增违规穿模，采样间接触无法完全排除。约 65 μm 的仿真间距不足以证明实物装配余量。采用固定前臂、降阶柔性布料、模拟粘接和模拟触觉，未进行实机或临床验证。

[双步长对照](../../outputs/video_retarget/feed/bte1_birch.json) · [分阶段左手 RMS 与冲击](../../outputs/video_retarget/feed/bte1_impact.json) · [全身检查](../../outputs/video_retarget/feed/bte1_body.json) · [剪切与回撤](../../outputs/video_retarget/feed/bte1_wrist.json) · [完整验收](../../outputs/video_retarget/feed/bte1_record.json) · [全量筛查](../../outputs/video_retarget/feed/bte1_sweep.json)

## 复现

与 wlc3 相比的控制参数变化如下。

~~~json
{
  "seat_tau_ms": 1.65,
  "seat_fade": 12.17,
  "carry_blend": 1,
  "seat_blend": 0.8,
  "pad_lag_ms": 2.45,
  "pad_start": 6.455,
  "body_follow": 1.1
}
~~~

在本目录运行第一条命令可复核公开存档。重新仿真需要[本地依赖与资产](NIP_CN.md)、[上版的历史输入和原始记录](WILLOW_CN.md)、wlc3 存档和原始记录。重算请使用没有同名仿真结果的工作目录。初次运行筛查若未通过，不会生成完整轨迹。

~~~powershell
python birch_release.py bte1 --verify-only
python -m unittest test_birch_control test_birch_body test_birch_media test_birch test_willow test_willow_control test_willow_body test_willow_media test_cedar test_cedar_control test_cedar_body test_cedar_media test_maple test_maple_control test_maple_body test_maple_media test_larch test_larch_control test_larch_media test_iris test_iris_control test_iris_media test_fern test_fern_control test_fern_media test_reed test_reed_control test_reed_media test_cove test_cove_cushion test_cove_media test_bay_motion test_bay test_ash test_elm test_dawn test_dawn_touch test_cedron test_juniper test_middle_travel test_hemlock test_pad_arrival test_fir_travel test_fir test_canopy test_bower test_catch test_trace test_poise test_shift test_reserve test_settle test_handoff test_glide test_velvet test_feather test_axis test_winding test_nip test_feed_cylinder
python ash_reference.py
python birch_trials.py bte1
python birch_release.py bte1 --render
~~~
