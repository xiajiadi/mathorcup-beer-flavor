# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Create honest AI disclosure inputs and prepare the unsigned official form.

AI-assisted; never inserts a personal signature or claims human approval.
"""

from pathlib import Path
import json
import re
import subprocess
from export_results import find_node

HERE = Path(__file__).resolve().parent
PAPER = HERE / "paper"


def blocks_from_markdown(text):
    blocks = []
    paragraph = []

    def flush():
        if paragraph:
            blocks.append({"type": "p", "text": " ".join(paragraph)})
            paragraph.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped.startswith("# "):
            continue
        if stripped.startswith("## "):
            flush()
            blocks.append({"type": "h1", "text": stripped[3:]})
            continue
        if stripped.startswith("### "):
            flush()
            blocks.append({"type": "h2", "text": stripped[4:]})
            continue
        if re.match(r"^(\d+\.|-) ", stripped):
            flush()
            blocks.append({"type": "note", "text": stripped})
            continue
        paragraph.append(stripped)
    flush()
    return blocks


def run():
    config = json.loads((HERE / "config.json").read_text("utf-8"))
    if config.get("ai_usage_details") == "team_will_write_later":
        raise SystemExit("AI使用详情按用户要求由队伍自行整理，本流程不生成正式说明文件。")
    text = (PAPER / "AI工具使用详情说明.md").read_text("utf-8")
    core = HERE / "verification/core_independent_check.json"
    checks = HERE / "verification/q2_independent_check.json"
    if not core.exists() or not checks.exists():
        raise FileNotFoundError(
            "Final independent checks are required before generating the final AI disclosure"
        )
    visual = HERE / "verification/paper_visual_review.json"
    native = HERE / "verification/xlsx_native_check.json"
    if not visual.exists() or not native.exists():
        raise FileNotFoundError(
            "Actual Word/PDF visual review and native Excel verification are required"
        )
    if json.loads(visual.read_text("utf-8")).get("status") != "passed":
        raise ValueError("Paper visual review is not complete")
    text = text.split("\n## 代表性任务指令与采用范围（摘要）")[0]
    text = re.sub(
        r"\*\*本记录不表示队员已经完成最终人工复核或批准所有结论。\*\*.*?最终状态以提交前最新运行文件为准。",
        "**本记录不表示队员已经完成最终人工复核或批准所有结论。**全部三个问题的程序和三问联表已运行，独立脚本已重算样本划分、评分/基线指标、候选重采样频率、模型回放与最终约束。工作簿经过原生Excel重算；论文经过Word原生导出和版面检查。技术核验不能代替参赛队员对建模解释、数据使用和最终提交的人工判断。",
        text,
        flags=re.S,
    )
    text = text.replace("填写队号与真实队员身份信息", "核对已提供的报名编号并填写真实队员身份信息")
    text += """

## 代表性任务指令与采用范围（摘要）

以下为任务指令的概述，不是逐字交互转录：

- 了解赛题与原始数据差异，参考Nature Communications原研究方法和公开代码。采用了原文的化学/感官建模背景与GBR方法族，并重新核对实际附件及更新版原始评分。
- 完成三问并逐问检查稳健、鲁棒、敏感与效率。采用了嵌套预测、独立校准、100轮真实重采样和约束生成；模型比较和所有数字由代码运行获得。
- 参考其他方案的大纲和图表质量，但自主完成。采用了可追溯科学图、完整候选表和复现代码；未把他队截图中的成绩、原作者回信或营销表述写成本队证据。
- 提供可提交论文与全部资料。AI参与了中文论文生成、Word公式与排版代码、XLSX导出、核验和打包；队员仍须阅读、确认并由本人签署承诺书，最终上传由队员操作。

## 关键交互摘录与回复摘要

- 用户原话摘录：“赛题和数据有一些对不上，以给的数据为准”。采用情况：以实际250款、231个字段、50项专家属性为数据契约，并保留与题面不一致的审计。
- 用户原话摘录：“注意每一问都要有稳健性鲁棒性和敏捷性的分析”。采用情况：逐问加入输入/标签/参数/网络或分布敏感性、真实重采样及运行效率，未用示例数字补齐。
- 用户原话摘录：“你不要被这个差方案影响”。采用情况：保存队员原始初版，另建solution目录重建方法与实现；初版成绩不作为本稿实验证据。
- 用户原话摘录：“遇到任何问题你自己解决  现在立刻开始”。采用情况：本地实现、调试和文档生成由AI持续完成；未据此伪造队员独立完成或人工修改记录。
- AI实际回复摘录：“第二问已通过独立重算：150条 Top-3 都来自207个合格化合物，100轮重采样的入选频率与最终表完全一致，折外性能也能从逐样本结果复现。”相应证据为独立核验JSON和可执行verify_q2.py。
- AI回复内容摘要：原研究的公开R²与本任务协议不能直接比较；必须在相同目标和外层划分重训作者算法族。采纳为共同外层索引、嵌套缩减搜索和固定预测配对Bootstrap，搜索预算与额外监督均明确说明。

## 采纳内容与人工修改情况

队员提供了题目、数据、初版文件和参考大纲；AI在新目录中实现了本稿的方法流程、代码、实验、图表及整稿。截至技术包生成时，未获得队员对最终模型、代码或论文的实际人工修改清单，因此本说明不编造“已由队员独立设计”“已人工逐项确认”等记录。队员若采用这些材料，应自行完成核心建模与分析，并如实保存实际采纳、验证和修改情况。

## 官方规定与独立完成边界

赛事官方AI规定：https://m.saikr.com/contest/notice_detail/49194（2026-10-16发布，2026-10-27核对）。其中要求核心建模、算法设计、求解与分析由参赛队员独立完成。披露、程序通过和队员签名不能自动替代这一要求。本AI主导技术稿供队伍独立研究参考，不被本说明宣称为已满足独立完成条件的可直接提交作品。

## 未由AI完成或不能替代的工作

没有向原作者、组委会或其他队伍发送邮件/私信，没有代替队员签名、提交参赛作品，也没有实际酿造、加标或盲品实验。生成风味谱、迁移效果和感官缺陷保护均在论文标明统计设计/模型代理的证据范围。
"""
    (PAPER / "AI工具使用详情说明.md").write_text(text, encoding="utf-8")
    doc = {"kind": "note", "title": "AI工具使用详情说明", "body": blocks_from_markdown(text)}
    payload = PAPER / "ai_disclosure_blocks.json"
    payload.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    subprocess.run(
        [
            find_node(),
            str(HERE / "build_docx.mjs"),
            "--input",
            str(payload),
            "--output",
            str(PAPER / "AI工具使用详情说明.docx"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            str(HERE / "render_paper.ps1"),
            "-DocxPath",
            str(PAPER / "AI工具使用详情说明.docx"),
        ],
        check=True,
    )


if __name__ == "__main__":
    run()
