"""rail_sentry：路口/轨道异物检测包。

模块划分：
- core/  纯算法（防抖、YOLO+ByteTrack 掩码、快慢双背景差分、状态机、纹理复核、流水线）
- video/ 视频源（本地文件 / RTSP）、ROI 选点与存取
- io/    报警截图、结果录像、窗口显示
- cli/   统一命令行入口
"""

from .core.compat import ensure_lap

ensure_lap()

__version__ = "0.1.0"
