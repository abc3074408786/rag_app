# -*- coding: utf-8 -*-
"""
配置模块单元测试

测试 rag.config 模块的核心功能：
- load_config() 正确加载环境变量
- 辅助函数 _first_non_empty, _env_bool, _env_int, _env_float 的行为
- RagConfig 的 validate() 方法
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


class TestFirstNonEmpty:
    """_first_non_empty 辅助函数测试类"""

    def test_返回第一个非空值(self):
        """测试返回第一个非空的字符串值"""
        from rag.config import _first_non_empty

        result = _first_non_empty("hello", "world", default="fallback")
        assert result == "hello"

    def test_跳过空字符串返回后续值(self):
        """测试跳过空字符串，返回第一个有内容的值"""
        from rag.config import _first_non_empty

        result = _first_non_empty("", "world", default="fallback")
        assert result == "world"

    def test_跳过空白字符串(self):
        """测试跳过仅包含空白字符的字符串"""
        from rag.config import _first_non_empty

        result = _first_non_empty("   ", None, "world", default="fallback")
        assert result == "world"

    def test_全部为空时返回默认值(self):
        """测试当所有值都为空时返回默认值"""
        from rag.config import _first_non_empty

        result = _first_non_empty("", None, "   ", default="fallback")
        assert result == "fallback"

    def test_none值被跳过(self):
        """测试 None 值被正确跳过"""
        from rag.config import _first_non_empty

        result = _first_non_empty(None, None, "found", default="fallback")
        assert result == "found"


class TestEnvBool:
    """_env_bool 辅助函数测试类"""

    def test_读取真值_true(self, monkeypatch):
        """测试环境变量值为 'true' 时返回 True"""
        from rag.config import _env_bool

        monkeypatch.setenv("TEST_BOOL", "true")
        assert _env_bool("TEST_BOOL", False) is True

    def test_读取真值_1(self, monkeypatch):
        """测试环境变量值为 '1' 时返回 True"""
        from rag.config import _env_bool

        monkeypatch.setenv("TEST_BOOL", "1")
        assert _env_bool("TEST_BOOL", False) is True

    def test_读取真值_yes(self, monkeypatch):
        """测试环境变量值为 'yes' 时返回 True"""
        from rag.config import _env_bool

        monkeypatch.setenv("TEST_BOOL", "yes")
        assert _env_bool("TEST_BOOL", False) is True

    def test_读取真值_on(self, monkeypatch):
        """测试环境变量值为 'on' 时返回 True"""
        from rag.config import _env_bool

        monkeypatch.setenv("TEST_BOOL", "on")
        assert _env_bool("TEST_BOOL", False) is True

    def test_读取假值_false(self, monkeypatch):
        """测试环境变量值为 'false' 时返回 False"""
        from rag.config import _env_bool

        monkeypatch.setenv("TEST_BOOL", "false")
        assert _env_bool("TEST_BOOL", True) is False

    def test_读取假值_0(self, monkeypatch):
        """测试环境变量值为 '0' 时返回 False"""
        from rag.config import _env_bool

        monkeypatch.setenv("TEST_BOOL", "0")
        assert _env_bool("TEST_BOOL", True) is False

    def test_环境变量不存在时返回默认值(self, monkeypatch):
        """测试环境变量不存在时返回默认值"""
        from rag.config import _env_bool

        monkeypatch.delenv("TEST_BOOL_NONEXIST", raising=False)
        assert _env_bool("TEST_BOOL_NONEXIST", True) is True


class TestEnvInt:
    """_env_int 辅助函数测试类"""

    def test_读取整数(self, monkeypatch):
        """测试正确读取整数值"""
        from rag.config import _env_int

        monkeypatch.setenv("TEST_INT", "42")
        assert _env_int("TEST_INT", 0) == 42

    def test_读取负整数(self, monkeypatch):
        """测试正确读取负整数值"""
        from rag.config import _env_int

        monkeypatch.setenv("TEST_INT", "-10")
        assert _env_int("TEST_INT", 0) == -10

    def test_无效值返回默认值(self, monkeypatch):
        """测试无效值时返回默认值"""
        from rag.config import _env_int

        monkeypatch.setenv("TEST_INT", "not_a_number")
        assert _env_int("TEST_INT", 99) == 99

    def test_环境变量不存在时返回默认值(self, monkeypatch):
        """测试环境变量不存在时返回默认值"""
        from rag.config import _env_int

        monkeypatch.delenv("TEST_INT_NONEXIST", raising=False)
        assert _env_int("TEST_INT_NONEXIST", 100) == 100


class TestEnvFloat:
    """_env_float 辅助函数测试类"""

    def test_读取浮点数(self, monkeypatch):
        """测试正确读取浮点数值"""
        from rag.config import _env_float

        monkeypatch.setenv("TEST_FLOAT", "3.14")
        assert _env_float("TEST_FLOAT", 0.0) == pytest.approx(3.14)

    def test_读取整数作为浮点数(self, monkeypatch):
        """测试整数值也能正确读取为浮点数"""
        from rag.config import _env_float

        monkeypatch.setenv("TEST_FLOAT", "42")
        assert _env_float("TEST_FLOAT", 0.0) == pytest.approx(42.0)

    def test_无效值返回默认值(self, monkeypatch):
        """测试无效值时返回默认值"""
        from rag.config import _env_float

        monkeypatch.setenv("TEST_FLOAT", "not_a_float")
        assert _env_float("TEST_FLOAT", 1.5) == pytest.approx(1.5)

    def test_环境变量不存在时返回默认值(self, monkeypatch):
        """测试环境变量不存在时返回默认值"""
        from rag.config import _env_float

        monkeypatch.delenv("TEST_FLOAT_NONEXIST", raising=False)
        assert _env_float("TEST_FLOAT_NONEXIST", 2.5) == pytest.approx(2.5)


class TestLoadConfig:
    """load_config 函数测试类"""

    def test_load_config返回RagConfig实例(self):
        """测试 load_config 返回 RagConfig 实例"""
        from rag.config import load_config, RagConfig

        config = load_config()
        assert isinstance(config, RagConfig)

    def test_load_config默认值正确(self):
        """测试 load_config 加载的默认配置值正确"""
        from rag.config import load_config

        config = load_config()
        # 验证默认值
        assert config.chunk_size > 0
        assert config.chunk_overlap >= 0
        assert config.vector_top_k > 0
        assert config.bm25_top_k > 0
        assert config.hybrid_top_k > 0
        assert config.final_top_k > 0
        assert config.rrf_k > 0
        assert config.anonymized_telemetry is False

    def test_load_config通过环境变量覆盖(self, monkeypatch, tmp_path):
        """测试通过环境变量覆盖默认配置值"""
        from rag.config import load_config

        # 设置环境变量覆盖默认值
        monkeypatch.setenv("CHUNK_SIZE", "200")
        monkeypatch.setenv("CHUNK_OVERLAP", "30")
        monkeypatch.setenv("VECTOR_TOP_K", "5")
        monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
        monkeypatch.setenv("ANONYMIZED_TELEMETRY", "true")

        config = load_config()
        assert config.chunk_size == 200
        assert config.chunk_overlap == 30
        assert config.vector_top_k == 5
        assert config.anonymized_telemetry is True

    def test_load_config存储路径解析(self, monkeypatch, tmp_path):
        """测试存储路径被正确解析为绝对路径"""
        from rag.config import load_config

        monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
        monkeypatch.setenv("BM25_INDEX_PATH", str(tmp_path / "bm25" / "index.pkl"))

        config = load_config()
        assert config.chroma_persist_dir.is_absolute()
        assert config.bm25_index_path.is_absolute()


class TestRagConfigValidate:
    """RagConfig.validate() 方法测试类"""

    def test_正常配置验证通过(self, rag_config):
        """测试正常配置通过验证"""
        rag_config.validate()  # 不应抛出异常

    def test_chunk_size过小抛出异常(self, rag_config):
        """测试 chunk_size 小于 100 时抛出 ValueError"""
        rag_config.chunk_size = 50
        with pytest.raises(ValueError, match="chunk_size"):
            rag_config.validate()

    def test_chunk_overlap大于等于chunk_size抛出异常(self, rag_config):
        """测试 chunk_overlap 大于等于 chunk_size 时抛出 ValueError"""
        rag_config.chunk_size = 500
        rag_config.chunk_overlap = 500
        with pytest.raises(ValueError, match="chunk_overlap"):
            rag_config.validate()

    def test_vector_top_k小于1抛出异常(self, rag_config):
        """测试 vector_top_k 小于 1 时抛出 ValueError"""
        rag_config.vector_top_k = 0
        with pytest.raises(ValueError, match="vector_top_k"):
            rag_config.validate()

    def test_自动创建存储目录(self, rag_config, tmp_path):
        """测试验证时自动创建不存在的存储目录"""
        # 设置一个不存在的目录路径
        new_dir = tmp_path / "nonexistent" / "chroma"
        rag_config.chroma_persist_dir = new_dir

        # 目录不存在
        assert not new_dir.exists()

        # 验证后应自动创建
        rag_config.validate()
        assert new_dir.exists()


class TestValidateUrl:
    """_validate_url URL 格式验证函数测试类"""

    def test_http_url通过验证(self):
        """测试 http:// 开头的 URL 通过验证"""
        from rag.config import _validate_url

        result = _validate_url("http://localhost:8000", "测试URL")
        assert result == "http://localhost:8000"

    def test_https_url通过验证(self):
        """测试 https:// 开头的 URL 通过验证"""
        from rag.config import _validate_url

        result = _validate_url("https://api.example.com/v1", "测试URL")
        assert result == "https://api.example.com/v1"

    def test_无协议前缀抛出异常(self):
        """测试无协议前缀的 URL 抛出 ValueError"""
        from rag.config import _validate_url

        with pytest.raises(ValueError, match="测试URL"):
            _validate_url("localhost:8000", "测试URL")

    def test_ftp协议抛出异常(self):
        """测试 ftp:// 协议抛出 ValueError"""
        from rag.config import _validate_url

        with pytest.raises(ValueError, match="测试URL"):
            _validate_url("ftp://files.example.com", "测试URL")
