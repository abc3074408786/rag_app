from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from rag.ingestion.metadata_extractor import LLMMetadataExtractor
from rag_vllm.chat import VLLMChatClient


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        llm_model="Qwen3.6-35B-A3B-NVFP4",
        vllm_api_key="test-key",
        llm_base_url="http://vllm-llm:8000",
        model_request_timeout=30.0,
        llm_provider="vllm",
    )


class _FakeExtractionClient:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.calls = []

    def invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return (
            '{"title":"工作报告","date":"2024-01-02","author":"张三",'
            '"topic":"管理","entities":["张三"],"summary":"张三撰写工作报告。"}'
        )


def test_metadata_extractor_disables_qwen_thinking_for_structured_calls():
    fake_client = _FakeExtractionClient()

    with patch(
        "rag.ingestion.metadata_extractor.VLLMChatClient",
        return_value=fake_client,
    ):
        extractor = LLMMetadataExtractor(_config(), concurrency=1)
        metadata = extractor._extract_single("张三在2024年1月2日写了工作报告。" * 20)

    assert metadata.title == "工作报告"
    assert fake_client.calls
    _, kwargs = fake_client.calls[0]
    assert kwargs["disable_thinking"] is True


def test_vllm_chat_client_maps_disable_thinking_to_extra_body():
    class FakeChatOpenAI:
        last_kwargs = None

        def __init__(self, **kwargs):
            self.init_kwargs = kwargs

        def invoke(self, messages, **kwargs):
            FakeChatOpenAI.last_kwargs = kwargs
            return SimpleNamespace(content='{"ok": true}')

    with patch("rag_vllm.chat.ChatOpenAI", FakeChatOpenAI):
        client = VLLMChatClient(
            model="Qwen3.6-35B-A3B-NVFP4",
            api_key="test-key",
            base_url="http://vllm-llm:8000",
            timeout=30.0,
            provider="vllm",
        )
        result = client.invoke(
            [("user", "只输出 JSON")],
            max_tokens=192,
            disable_thinking=True,
            extra_body={"chat_template_kwargs": {"foo": "bar"}},
        )

    assert result == '{"ok": true}'
    assert FakeChatOpenAI.last_kwargs == {
        "max_tokens": 192,
        "extra_body": {
            "chat_template_kwargs": {
                "foo": "bar",
                "enable_thinking": False,
            },
        },
    }
