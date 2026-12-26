"""
_paths.py —— 全包共用的路径定义
================================

所有脚本都从这里拿路径，好处是：**整个 备赛助手 文件夹可以整体搬到任何地方**，
只要它还放在含 `附件/` 的那个赛题目录里（或赛题目录的任意子目录里），就仍然能找到数据。

目录结构（移动后）
------------------
    赛题目录/
    ├── 附件/                  ← 原始数据（只读）
    ├── 2026妈妈杯初赛A题参考资料/
    └── 备赛助手/              ← 你的全部产出都在这一个文件夹里
        ├── code/              本目录
        ├── 参考/              速查表、精读笔记
        ├── 参考资料文本/       从 PDF 提取的纯文本
        ├── artifacts/         你的数据与结果产物
        └── 临时输出/          演示模式的临时文件（可随时删）
"""

from pathlib import Path

CODE = Path(__file__).resolve().parent      # .../备赛助手/code
PKG = CODE.parent                            # .../备赛助手


def _find_workspace(start: Path) -> Path:
    """向上找到含 `附件/` 的目录；找不到就退回 PKG 的上一级。"""
    for p in [start, *start.parents]:
        if (p / "附件").is_dir():
            return p
    return start.parent


ROOT = _find_workspace(CODE)                 # 赛题目录
ATT = ROOT / "附件"                          # 原始数据
ART = PKG / "artifacts"                      # 你的产物
REF = PKG / "参考"                            # 讲义引用的参考材料
TMP = PKG / "临时输出"                        # 演示模式的临时文件

for _d in (ART, REF):
    _d.mkdir(parents=True, exist_ok=True)
# 临时输出目录**不**预先创建：谁需要谁自己建，免得空目录堆着


if __name__ == "__main__":
    print("赛题目录 :", ROOT)
    print("附件目录 :", ATT, "存在" if ATT.is_dir() else "不存在！")
    print("产物目录 :", ART)
    print("参考目录 :", REF)
    print("临时目录 :", TMP)
