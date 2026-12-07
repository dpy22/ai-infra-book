"""Tests for Quarto book validation and repository book integrity."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_VALIDATOR_PATH = Path(__file__).resolve().parent.parent / "scripts" / "validate_book.py"
_SPEC = importlib.util.spec_from_file_location("validate_book", _VALIDATOR_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_VALIDATOR: Any = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _VALIDATOR
_SPEC.loader.exec_module(_VALIDATOR)
validate_book = _VALIDATOR.validate_book


def _write_minimal_book(root: Path) -> Path:
    book_dir = root / "book"
    (book_dir / "chapters").mkdir(parents=True)
    (book_dir / "appendices").mkdir(parents=True)

    (book_dir / "_quarto.yml").write_text(
        """project:
  type: book
book:
  chapters:
    - index.qmd
    - chapters/01-intro.qmd
  appendices:
    - appendices/a-notes.qmd
bibliography: references.bib
""",
        encoding="utf-8",
    )
    (book_dir / "references.bib").write_text(
        """@article{vaswani2017attention,
  title = {Attention Is All You Need},
  author = {Vaswani, Ashish},
  year = {2017}
}
""",
        encoding="utf-8",
    )
    (book_dir / "index.qmd").write_text("# Book Home\n\nWelcome.\n", encoding="utf-8")
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        "# Intro {#sec-ch01}\n\nSee @vaswani2017attention and @sec-ch01.\n",
        encoding="utf-8",
    )
    (book_dir / "appendices" / "a-notes.qmd").write_text(
        "# Appendix A {#sec-app-a}\n\n```python\n@decorator\ndef f():\n    pass\n```\n",
        encoding="utf-8",
    )
    return book_dir


def test_validate_minimal_book_passes(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    result = validate_book(book_dir)
    assert result.ok
    assert len(result.checked_files) == 3
    assert result.cited_keys == {"vaswani2017attention"}


def test_validate_detects_missing_declared_file(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").unlink()
    result = validate_book(book_dir)
    assert not result.ok
    assert any("does not exist" in err for err in result.errors)


def test_validate_detects_undefined_citation(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        "# Intro\n\nMissing citation @unknown2099.\n",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert not result.ok
    assert any("@unknown2099" in err for err in result.errors)


def test_validate_detects_forbidden_phrase_and_private_path(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        "# Intro\n\n这里出现了黑魔法，路径在 /root/secret 下。\n",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert not result.ok
    assert any("黑魔法" in err for err in result.errors)
    assert any("/root/" in err for err in result.errors)


def test_validate_detects_unclosed_fence_and_orphan_file(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        "# Intro\n\n```python\nx = 1\n",
        encoding="utf-8",
    )
    (book_dir / "chapters" / "99-orphan.qmd").write_text("# Orphan\n", encoding="utf-8")
    result = validate_book(book_dir)
    assert not result.ok
    assert any("Unclosed fenced code block" in err for err in result.errors)
    assert any("Orphan .qmd file" in err for err in result.errors)


def test_validate_detects_excessive_body_list_density(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """# Intro {#sec-ch01}

第一段正文先交代背景问题。

第二段正文补充少量上下文。

- 条目一说明某个细节。
- 条目二说明另一个细节。
- 条目三说明第三个细节。
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert not result.ok
    assert any("Excessive body list density" in err for err in result.errors)
    stats = result.style_stats["chapters/01-intro.qmd"]
    assert stats.list_line_count == 3
    assert stats.body_line_count == 5


def test_validate_detects_manual_style_bold_lead_lists_even_with_low_ratio(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    prose_paragraphs = "\n\n".join(f"这是第 {i} 段完整的叙事教材正文。" for i in range(1, 26))
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- **第一项**：这是典型的说明书体写法。
- **第二项：** 冒号放在粗体内部也应当被捕获。
- **第三项**。句号紧跟粗体小标题同样属于说明书体。
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert not result.ok
    assert any("Manual-style bold-lead lists" in err for err in result.errors)
    assert not any("Excessive body list density" in err for err in result.errors)
    stats = result.style_stats["chapters/01-intro.qmd"]
    assert stats.manual_style_count == 3
    assert stats.list_ratio <= 0.15


def test_validate_excludes_non_body_blocks_from_list_density(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """# Intro {#sec-ch01}

::: {.callout-note title="本章学习地图"}
- **前置要求**：学习地图内部不计入正文主体。
- **驱动问题**：列表与加粗均应被豁免。
- **学习目标**：第三条豁免项。
:::

正文第一段自然叙述问题来源。

```markdown
- 代码块里的列表不计入正文
- **标题**：也不计入说明书体
```

$$
x = 1 + 2
$$ {#eq-demo}

| 指标 | 含义 |
| :--- | :--- |
| TTFT | 首字延迟 |

: 示例表格 {#tbl-demo}

正文第二段给出核心解释，保持散文推进。

## 本章习题 {#sec-ch01-exercises}

1. **★ 习题一**：验证概念。
2. **★★ 习题二**：验证估算。
3. **★★★ 习题三**：验证实验。

## 延伸阅读

- **经典论文**：见 @vaswani2017attention。
- 补充条目一。
- 补充条目二。
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert result.ok, f"Unexpected errors: {result.errors}"
    stats = result.style_stats["chapters/01-intro.qmd"]
    assert stats.body_line_count == 2
    assert stats.list_line_count == 0
    assert stats.manual_style_count == 0


def test_validate_exempts_draft_skeleton_from_prose_style_but_keeps_other_checks(
    tmp_path: Path,
) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """# Draft Chapter {#sec-ch01}

::: {.callout-note title="编写状态与素材来源"}
**当前状态**：骨架就绪，待撰写。
:::

- **提纲一**：第一条大纲。
- **提纲二**：第二条大纲。
- **提纲三**：第三条大纲。
- **提纲四**：第四条大纲。
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert result.ok, f"Draft skeleton should be exempt from prose style: {result.errors}"
    assert "chapters/01-intro.qmd" not in result.style_stats

    # Structural and citation checks must still run on draft skeletons
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """# Draft Chapter {#sec-ch01}

::: {.callout-note title="编写状态与素材来源"}
**当前状态**：骨架就绪，引用了 @missing_ref_2099。
:::

- **提纲一**：第一条大纲。
""",
        encoding="utf-8",
    )
    bad_result = validate_book(book_dir)
    assert not bad_result.ok
    assert any("@missing_ref_2099" in err for err in bad_result.errors)


def test_validate_strips_yaml_frontmatter_and_tilde_code_blocks(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """---
title: "Intro"
keywords:
  - GPU
  - KV Cache
  - Prefill
---

# Intro {#sec-ch01}

这是一段流畅的教材正文。

~~~markdown
- 代码块里的条目一
- 代码块里的条目二
- @not_a_citation
~~~
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert result.ok, f"Unexpected errors: {result.errors}"
    stats = result.style_stats["chapters/01-intro.qmd"]
    assert stats.body_line_count == 1
    assert stats.list_line_count == 0


def test_validate_handles_inline_closing_math_and_wrapped_or_quoted_lists(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """# Intro {#sec-ch01}

第一段正文。

$$
x = 1 + 2 $$

- 第一条较长的列表项
  换行继续说明第一条
> - 引用块内的列表项
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert not result.ok
    assert any("Excessive body list density" in err for err in result.errors)
    stats = result.style_stats["chapters/01-intro.qmd"]
    assert stats.body_line_count == 4
    assert stats.list_line_count == 3


def test_validate_excludes_heading_style_learning_map_and_flags_unclosed_div(
    tmp_path: Path,
) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """# Intro {#sec-ch01}

::: {.callout-note}
## 本章学习地图

- 前置要求一
- 核心问题二
- 学习目标三
:::

正文自然段。
""",
        encoding="utf-8",
    )
    ok_result = validate_book(book_dir)
    assert ok_result.ok, f"Unexpected errors: {ok_result.errors}"
    stats = ok_result.style_stats["chapters/01-intro.qmd"]
    assert stats.body_line_count == 1
    assert stats.list_line_count == 0

    # Unclosed learning-map div must fail instead of silently swallowing the rest of the chapter
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """# Intro {#sec-ch01}

::: {.callout-note title="本章学习地图"}
忘记闭合围栏。

- **第一项**：被吞掉的内容。
- **第二项**：被吞掉的内容。
- **第三项**：被吞掉的内容。
""",
        encoding="utf-8",
    )
    bad_result = validate_book(book_dir)
    assert not bad_result.ok
    assert any("fenced div" in err for err in bad_result.errors)


def test_validate_detects_manual_style_parenthetical_and_dash_variants(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    prose_paragraphs = "\n\n".join(f"这是第 {i} 段完整的叙事教材正文。" for i in range(1, 31))
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- **KV Cache**（键值缓存）：带括号注释的说明书体。
- **Prefill** —— 使用破折号的说明书体。
- **Decode** - 使用短横线分隔的说明书体。
- **正常加粗词** 放在句首但作为完整句子主语，不应当误判为说明书体。
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert not result.ok
    assert any("Manual-style bold-lead lists" in err for err in result.errors)
    stats = result.style_stats["chapters/01-intro.qmd"]
    assert stats.manual_style_count == 3
    assert stats.list_ratio <= 0.15


def test_validate_detects_consecutive_list_blocks_adjacent_or_blank_line(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    prose_paragraphs = "\n\n".join(
        f"这是第 {i} 段完整的叙事教材正文，用来铺垫系统机制与量化权衡。" for i in range(1, 31)
    )

    # 0 lines between unordered and ordered list blocks
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- 约束条件一。
- 约束条件二。
1. 第一步计算。
2. 第二步计算。
""",
        encoding="utf-8",
    )
    adjacent = validate_book(book_dir)
    assert not adjacent.ok
    assert any("Consecutive list blocks" in err for err in adjacent.errors)
    assert not any("Excessive body list density" in err for err in adjacent.errors)
    assert adjacent.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1

    # Only a blank line between unordered and ordered list blocks
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- 约束条件一。
- 约束条件二。

1. 第一步计算。
2. 第二步计算。
""",
        encoding="utf-8",
    )
    blank_sep = validate_book(book_dir)
    assert not blank_sep.ok
    assert any("Consecutive list blocks" in err for err in blank_sep.errors)
    assert blank_sep.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1

    # Same bullet marker separated only by a fenced code block (no prose transition)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- 约束条件一。
- 约束条件二。

```python
x = 1 + 2
```

- 约束条件三。
- 约束条件四。
""",
        encoding="utf-8",
    )
    code_sep = validate_book(book_dir)
    assert not code_sep.ok
    assert any("Consecutive list blocks" in err for err in code_sep.errors)
    assert code_sep.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1


def test_validate_detects_consecutive_list_blocks_with_weak_transition(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    prose_paragraphs = "\n\n".join(
        f"这是第 {i} 段完整的叙事教材正文，用来铺垫系统机制与量化权衡。" for i in range(1, 31)
    )

    # Short single-line transition between two lists in the same section
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- 约束条件一。
- 约束条件二。

接下来按如下步骤核算：

1. 第一步计算。
2. 第二步计算。
""",
        encoding="utf-8",
    )
    short_trans = validate_book(book_dir)
    assert not short_trans.ok
    assert any("Consecutive list blocks" in err for err in short_trans.errors)
    assert short_trans.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1

    # Long colon-only lead-in without any completed sentence still lacks substantial prose
    long_colon_lead = (
        "为了把上面这些抽象的硬件规格参数进一步落实到单卡显存核算、"
        "批处理吞吐推演以及线上服务等级协议容量评估中，请按如下步骤依次展开："
    )
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- 约束条件一。
- 约束条件二。

{long_colon_lead}

1. 第一步计算。
2. 第二步计算。
""",
        encoding="utf-8",
    )
    colon_only = validate_book(book_dir)
    assert not colon_only.ok
    assert any("Consecutive list blocks" in err for err in colon_only.errors)
    assert colon_only.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1

    # Non-prose blocks (horizontal rule and table) between two lists do not count as prose
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- 约束条件一。
- 约束条件二。

---

| 指标 | 数值 |
| :--- | :--- |
| TTFT | 40 ms |

- 约束条件三。
- 约束条件四。
""",
        encoding="utf-8",
    )
    non_prose_sep = validate_book(book_dir)
    assert not non_prose_sep.ok
    assert any("Consecutive list blocks" in err for err in non_prose_sep.errors)
    assert non_prose_sep.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1


def test_validate_allows_substantial_prose_transition_heading_and_loose_list(
    tmp_path: Path,
) -> None:
    book_dir = _write_minimal_book(tmp_path)
    prose_paragraphs = "\n\n".join(
        f"这是第 {i} 段完整的叙事教材正文，用来铺垫系统机制与量化权衡。" for i in range(1, 41)
    )
    substantial_transition = (
        "上述两组边界条件共同刻画了单卡静态容量上限，但真实在线流量是动态到达且长度参差不齐的。"
        "当短请求与长上下文请求交错进入推理引擎时，单纯按最大序列长度预留显存会造成严重碎片浪费。"
        "下面通过一个三步微例定量核算动态调度下的真实吞吐："
    )
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

## 第一节

1. 先对输入文本执行子词切分。

2. 再在预填充阶段并行计算整段提示词并写出初始缓存。

3. 最后进入逐字解码循环直至命中终止标记。

{substantial_transition}

- 估算单请求首字延迟。
- 估算逐字解码平均间隔。

## 第二节

- 另一节里的独立边界条件一。
- 另一节里的独立边界条件二。
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert result.ok, f"Unexpected errors: {result.errors}"
    stats = result.style_stats["chapters/01-intro.qmd"]
    assert stats.consecutive_list_block_count == 0
    assert stats.list_ratio <= 0.15


def test_validate_allows_indented_blocks_nested_homogeneous_and_auto_numbered_lists(
    tmp_path: Path,
) -> None:
    book_dir = _write_minimal_book(tmp_path)
    prose_paragraphs = "\n\n".join(
        f"这是第 {i} 段完整的叙事教材正文，用来铺垫系统机制与量化权衡。" for i in range(1, 61)
    )
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

## 第一节

1. 先运行启动命令验证单卡推理服务：

   ```bash
   python -m vllm.entrypoints.openai.api_server
   ```

2. 再按如下时间账本校验延迟边界：

   $$
   T = T_{{\\mathrm{{prefill}}}} + T_{{\\mathrm{{decode}}}}
   $$

3. 最后对比流式实测结果与理论下界。

## 第二节

- 约束条件一：
  - 子条件一。
  - 子条件二。
- 约束条件二。

## 第三节

1. 自动编号松散项一。

1. 自动编号松散项二。
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert result.ok, f"Unexpected errors: {result.errors}"
    stats = result.style_stats["chapters/01-intro.qmd"]
    assert stats.consecutive_list_block_count == 0


def test_validate_catches_tricky_consecutive_list_bypasses(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    prose_paragraphs = "\n\n".join(
        f"这是第 {i} 段完整的叙事教材正文，用来铺垫系统机制与量化权衡。" for i in range(1, 41)
    )

    # 1) Colon-only lead-in with dotted identifiers in inline code and URLs
    dotted_lead = (
        "下面结合 `scripts/validate_book.py`、`model.prefill` 与 "
        "[文档](https://example.com/guide.html) 围绕显存边界按如下步骤展开："
    )
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- 约束一。
- 约束二。

{dotted_lead}

1. 第一步。
2. 第二步。
""",
        encoding="utf-8",
    )
    code_dot = validate_book(book_dir)
    assert not code_dot.ok
    assert code_dot.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1

    # 2) Standalone image between two lists is not prose transition
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

- 约束一。
- 约束二。

![一张展示推理引擎整体调度与显存分配关系的架构示意图与延迟拆解图](assets/scheduler.svg){{#fig-arch}}

- 约束三。
- 约束四。
""",
        encoding="utf-8",
    )
    image_sep = validate_book(book_dir)
    assert not image_sep.ok
    assert image_sep.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1
    assert image_sep.style_stats["chapters/01-intro.qmd"].body_line_count == 44

    # 3) Blockquoted HR + table between quoted lists is not prose transition
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

> - 约束一。
> - 约束二。
>
> ---
> | 指标名称 | 物理含义说明 |
> | :--- | :--- |
> | TTFT.v1 | 从请求发出到收到首字的完整耗时说明与对比分析 |
>
> - 约束三。
> - 约束四。
""",
        encoding="utf-8",
    )
    quoted_non_prose = validate_book(book_dir)
    assert not quoted_non_prose.ok
    assert quoted_non_prose.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 1
    assert quoted_non_prose.style_stats["chapters/01-intro.qmd"].body_line_count == 44

    # 4) Nested list switching marker kind at same indent + ordered numbering reset
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        f"""# Intro {{#sec-ch01}}

{prose_paragraphs}

## 第一节

- 父项一
  - 无序子项一
  1. 有序子项一

## 第二节

1. 第一组步骤一。
2. 第一组步骤二。

1. 第二组步骤一。
2. 第二组步骤二。
""",
        encoding="utf-8",
    )
    nested_and_reset = validate_book(book_dir)
    assert not nested_and_reset.ok
    assert nested_and_reset.style_stats["chapters/01-intro.qmd"].consecutive_list_block_count == 2


def test_validate_checks_section_crossref_targets_and_cjk_spacing(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        "# Intro {#sec-ch01}\n\n"
        "详见第@sec-ch01 章以及第 @sec-missing 章、@fig-missing 图、@tbl-missing 表、"
        "@eq-missing 式，还有 @vaswani2017attention提出的方法。\n",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert not result.ok
    assert any("Missing space around reference/citation" in err for err in result.errors)
    assert any("@vaswani2017attention提" in err for err in result.errors)
    assert any("@sec-missing" in err for err in result.errors)
    assert any("@fig-missing" in err for err in result.errors)
    assert any("@tbl-missing" in err for err in result.errors)
    assert any("@eq-missing" in err for err in result.errors)


def test_validate_rejects_oversized_tables_over_six_columns(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        """# Intro {#sec-ch01}

| C1 | C2 | C3 | C4 | C5 | C6 | C7 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 2 | 3 | 4 | 5 | 6 | 7 |
""",
        encoding="utf-8",
    )
    result = validate_book(book_dir)
    assert not result.ok
    assert any("Oversized table" in err and "7 columns" in err for err in result.errors)


def test_validate_rejects_raw_non_executable_mermaid_fence(tmp_path: Path) -> None:
    book_dir = _write_minimal_book(tmp_path)
    (book_dir / "chapters" / "01-intro.qmd").write_text(
        "# Intro {#sec-ch01}\n\n```mermaid\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    bad = validate_book(book_dir)
    assert not bad.ok
    assert any("Non-executable Mermaid fence" in err for err in bad.errors)

    (book_dir / "chapters" / "01-intro.qmd").write_text(
        "# Intro {#sec-ch01}\n\n```{mermaid}\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    good = validate_book(book_dir)
    assert good.ok, f"Unexpected errors: {good.errors}"


def test_repository_book_is_valid() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    book_dir = repo_root / "book"
    result = validate_book(book_dir)
    assert result.ok, f"Repository book validation errors: {result.errors}"
    assert len(result.checked_files) == 30
    finished_chapters = {
        "chapters/01-tour-of-inference.qmd",
        "chapters/02-transformer-anatomy.qmd",
        "chapters/03-gpu-and-roofline.qmd",
        "chapters/04-prefill-decode-kv-cache.qmd",
        "chapters/05-memory-accounting-and-batching.qmd",
        "chapters/06-continuous-batching.qmd",
        "chapters/07-paged-attention-prefix-cache.qmd",
        "chapters/08-flash-attention-decoding.qmd",
        "chapters/09-cuda-graph-fusion-triton.qmd",
        "chapters/10-weight-quantization-w4a16.qmd",
        "chapters/11-low-precision-compute-fp8-kv.qmd",
        "chapters/12-speculative-decoding.qmd",
        "chapters/13-mini-vllm-capstone.qmd",
        "chapters/14-collective-comm-and-tp.qmd",
        "chapters/15-pipeline-parallelism.qmd",
        "chapters/16-pd-disaggregation.qmd",
        "chapters/17-moe-and-expert-parallelism.qmd",
        "chapters/18-mla-and-kv-compression.qmd",
        "chapters/19-context-parallelism-ring.qmd",
        "chapters/20-structured-decoding-fsm.qmd",
        "chapters/21-vlm-and-long-cot.qmd",
        "chapters/22-cluster-routing-kv-pool.qmd",
        "chapters/23-profiling-sla-goodput.qmd",
        "chapters/24-serving-engines-panorama.qmd",
    }
    assert len(finished_chapters) == 24
    assert set(result.style_stats) == {"index.qmd", "preface.qmd"} | finished_chapters
    assert result.style_stats["index.qmd"].list_ratio < 0.10
    assert result.style_stats["preface.qmd"].list_ratio < 0.10
    for chapter in finished_chapters:
        stats = result.style_stats[chapter]
        assert stats.list_ratio <= 0.12
        assert stats.manual_style_count == 0
    for stats in result.style_stats.values():
        assert stats.consecutive_list_block_count == 0

    # Verify every local image referenced by finished chapters exists on disk
    # and no Mermaid fences remain in the repository manuscript
    import re

    img_ref_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    for chapter in finished_chapters:
        chapter_path = book_dir / chapter
        raw = chapter_path.read_text(encoding="utf-8")
        assert "```{mermaid}" not in raw and "```mermaid" not in raw, (
            f"Unexpected Mermaid fence remaining in {chapter}"
        )
        for rel_target in img_ref_re.findall(raw):
            if rel_target.startswith(("http://", "https://")):
                continue
            resolved = (chapter_path.parent / rel_target).resolve()
            assert resolved.is_file(), f"Broken image link '{rel_target}' in {chapter}"
