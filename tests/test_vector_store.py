"""向量存储模块单元测试"""

from __future__ import annotations

from rag.indexing.vector_store import create_chroma_settings


def test_create_chroma_settings_disables_telemetry_by_default(rag_config):
    """测试默认情况下 Chroma 设置是否禁用遥测"""
    settings = create_chroma_settings(rag_config)

    assert settings.anonymized_telemetry is False
    assert settings.chroma_product_telemetry_impl == "rag.telemetry.NoOpProductTelemetry"
    assert settings.chroma_telemetry_impl == "rag.telemetry.NoOpProductTelemetry"


def test_create_chroma_settings_respects_enabled_telemetry(rag_config):
    """测试启用遥测时 Chroma 设置是否正确配置"""
    rag_config.anonymized_telemetry = True

    settings = create_chroma_settings(rag_config)

    assert settings.anonymized_telemetry is True
    assert settings.chroma_product_telemetry_impl == "chromadb.telemetry.product.posthog.Posthog"
    assert settings.chroma_telemetry_impl == "chromadb.telemetry.product.posthog.Posthog"
