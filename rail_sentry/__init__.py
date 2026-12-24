"""rail_sentry：路口/轨道异物检测包。

模块划分：
- core/  纯算法（SimpleSlowBackground / SlidingGrid / SlidingWindowTracker 极简流水线）
- video/ 视频源（本地文件 / RTSP）、ROI 选点与存取
- io/    报警截图、结果录像、窗口显示
- cli/   统一命令行入口
"""

from .core.compat import ensure_lap

ensure_lap()

__version__ = "0.1.0"
