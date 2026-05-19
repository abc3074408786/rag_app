from __future__ import annotations

import json
import sys

import pytest


def test_rule_desensitizer_masks_common_sensitive_values() -> None:
    from scripts.desensitize import RuleDesensitizer

    text = (
        "联系人: 张三，电话: +86 138 1234 5678，座机: 021-12345678，"
        "邮箱: zhang.san+test@company.com，身份证: 110105199003071234，"
        "银行卡: 6222021234567890123，统一社会信用代码: 91310000677833266F，"
        "客户: 北京未来科技有限公司，地址: 北京市海淀区中关村大街27号，"
        "金额 500 元，token=sk-abcdefghijklmnopqrstuvwxyz123456"
    )

    cleaned = RuleDesensitizer().desensitize(text)

    assert "[姓名_001]" in cleaned
    assert "138****5678" in cleaned
    assert "021-****5678" in cleaned
    assert "z***@company.com" in cleaned
    assert "zhang.san+test" not in cleaned
    assert "110***********1234" in cleaned
    assert "110105199003071234" not in cleaned
    assert "6222021234567890123" not in cleaned
    assert "91310000677833266F" not in cleaned
    assert "[公司_001]" in cleaned
    assert "[地址_001]" in cleaned
    assert "[金额_001]" in cleaned
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in cleaned


def test_rule_desensitizer_does_not_treat_yuan_festival_as_money() -> None:
    from scripts.desensitize import RuleDesensitizer

    text = "路在脚下，共同努力——2016元旦祝词。预算是 500 元，另有123万元。"

    cleaned = RuleDesensitizer().desensitize(text)

    assert "2016元旦祝词" in cleaned
    assert "[金额_001]" in cleaned
    assert "[金额_002]" in cleaned
    assert "[金额_001]旦" not in cleaned


def test_rule_desensitizer_masks_chinese_name_lists_before_de_particle() -> None:
    from scripts.desensitize import RuleDesensitizer

    cleaned = RuleDesensitizer().desensitize(
        "2024.1.18 叶飞、刘占军、雷刚龙 的收徒回帖.md；思想、行动的关系。"
    )

    assert "叶飞" not in cleaned
    assert "刘占军" not in cleaned
    assert "雷刚龙" not in cleaned
    assert "[姓名_001]、[姓名_002]、[姓名_003] 的收徒回帖.md" in cleaned
    assert "思想、行动的关系" in cleaned


def test_jsonl_desensitizes_only_content_field(tmp_path) -> None:
    from scripts.desensitize import RuleDesensitizer, process_jsonl

    source_value = "客户/北京未来科技有限公司/原始路径.md"
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "out" / "input.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "id": "1",
                "source": source_value,
                "content": "联系人: 张三，电话: 13812345678",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    process_jsonl(input_path, output_path, RuleDesensitizer())

    record = json.loads(output_path.read_text(encoding="utf-8").strip())
    assert record["source"] == source_value
    assert "[姓名_001]" in record["content"]
    assert "138****5678" in record["content"]


def test_jsonl_can_desensitize_multiple_fields(tmp_path) -> None:
    from scripts.desensitize import RuleDesensitizer, process_jsonl

    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "out" / "input.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "id": "1",
                "source": "客户/北京未来科技有限公司/原始路径.md",
                "content": "联系人: 张三，电话: 13812345678",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    info = process_jsonl(
        input_path,
        output_path,
        RuleDesensitizer(),
        content_fields=["content", "source"],
    )

    record = json.loads(output_path.read_text(encoding="utf-8").strip())
    assert info["changed_records"] == 1
    assert info["changed_fields"]["content"] == 1
    assert info["changed_fields"]["source"] == 1
    assert "北京未来科技有限公司" not in record["source"]
    assert "[公司_001]" in record["source"]
    assert "[姓名_001]" in record["content"]
    assert "138****5678" in record["content"]


def test_remote_llm_desensitize_is_rejected_by_default() -> None:
    from scripts.desensitize import llm_desensitize

    with pytest.raises(ValueError, match="公网"):
        llm_desensitize(
            "联系人: 张三",
            base_url="https://api.openai.com/v1",
            model="example",
            api_key="",
        )


def test_desensitized_marker_validation(tmp_path) -> None:
    from rag.desensitization import (
        DesensitizationRequiredError,
        validate_desensitized_source_dir,
        write_desensitized_marker,
    )

    with pytest.raises(DesensitizationRequiredError):
        validate_desensitized_source_dir(tmp_path)

    write_desensitized_marker(
        tmp_path,
        mode="纯规则",
        content_field="content",
        files_processed=1,
    )
    validate_desensitized_source_dir(tmp_path)


def test_main_returns_nonzero_and_skips_marker_on_file_failure(tmp_path, monkeypatch) -> None:
    import scripts.desensitize as desensitize
    from rag.desensitization import DESENSITIZED_MARKER_FILENAME

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "a.md").write_text("hello", encoding="utf-8")
    output_dir = tmp_path / "output"

    def fail_process_file(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(desensitize, "process_file", fail_process_file)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "desensitize.py",
            "--input",
            str(input_dir),
            "--output",
            str(output_dir),
        ],
    )

    assert desensitize.main() == 1
    assert not (output_dir / DESENSITIZED_MARKER_FILENAME).exists()
