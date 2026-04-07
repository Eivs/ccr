"""
配置模块 - 使用 Pydantic Settings 管理环境变量和配置
"""

import os
from functools import lru_cache
from typing import Dict, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig:
    """模型配置"""

    def __init__(self):
        self.model_mapping: Dict[str, str] = self._load_model_mapping()

    def _load_model_mapping(self) -> Dict[str, str]:
        """加载模型名称映射

        将 Claude 的模型名称映射到后端 OpenAI-compatible API 的实际模型名称
        """
        mapping = {}
        # 从环境变量加载，格式: CLAUDE_MODEL=BACKEND_MODEL,...
        mapping_env = os.getenv("MODEL_MAPPING", "")
        if mapping_env:
            for pair in mapping_env.split(","):
                if "=" in pair:
                    src, dst = pair.split("=", 1)
                    mapping[src.strip()] = dst.strip()

        # 默认映射
        defaults = {
            # Claude 官方模型 -> 后端映射
            "claude-3-opus-20240229": os.getenv("DEFAULT_MODEL", "gpt-4"),
            "claude-3-sonnet-20240229": os.getenv("DEFAULT_MODEL", "gpt-4"),
            "claude-3-haiku-20240307": os.getenv("DEFAULT_MODEL", "gpt-3.5-turbo"),
            "claude-3-5-sonnet-20240620": os.getenv("DEFAULT_MODEL", "gpt-4"),
            "claude-3-5-sonnet-20241022": os.getenv("DEFAULT_MODEL", "gpt-4"),
            "claud": os.getenv("DEFAULT_MODEL", "gpt-4"),
            "claude": os.getenv("DEFAULT_MODEL", "gpt-4"),
            # 更多映射可以根据需要添加
        }
        mapping.update(defaults)
        return mapping


class Settings(BaseSettings):
    """应用配置"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # 忽略未定义的环境变量
    )

    # 服务器配置
    host: str = Field(default="0.0.0.0", description="服务器监听地址")
    port: int = Field(default=8082, description="服务器端口")
    debug: bool = Field(default=False, description="调试模式")

    # 后端 API 配置 (OpenAI-compatible)
    backend_base_url: str = Field(
        default="https://api.openai.com",
        description="后端 OpenAI-compatible API 基础 URL",
    )
    backend_api_key: str = Field(
        default="",
        description="后端 API 认证 Token",
    )
    backend_timeout: int = Field(
        default=300,
        description="后端请求超时时间(秒)",
    )

    # 默认模型配置
    default_backend_model: str = Field(
        default="gpt-4",
        description="当未指定模型时的默认模型",
    )

    # 日志配置
    log_level: str = Field(
        default="INFO",
        description="日志级别: DEBUG, INFO, WARNING, ERROR",
    )
    log_file: Optional[str] = Field(
        default=None,
        description="日志文件路径，为空则只输出到控制台",
    )

    @property
    def available_models(self) -> Dict[str, str]:
        """返回可用的 Claude 模型列表"""
        return {
            "claude-3-opus-20240229": "Claude 3 Opus",
            "claude-3-sonnet-20240229": "Claude 3 Sonnet",
            "claude-3-haiku-20240307": "Claude 3 Haiku",
            "claude-3-5-sonnet-20240620": "Claude 3.5 Sonnet",
            "claude-3-5-sonnet-20241022": "Claude 3.5 Sonnet (New)",
        }


@lru_cache()
def get_settings() -> Settings:
    """获取缓存的配置实例"""
    return Settings()


# 全局配置实例
settings = get_settings()
