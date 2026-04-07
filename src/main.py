"""
OpenAI-compatible API to Claude API Adapter
将 OpenAI 格式的 API 转换为 Claude Code 可用的格式
"""

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import settings, ModelConfig

# 配置日志
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(settings.log_file) if settings.log_file else logging.NullHandler(),
    ],
)
logger = logging.getLogger("claude-adapter")


# ============== 数据模型 ==============

class ClaudeContentBlock(BaseModel):
    """Claude API 内容块"""
    type: str
    text: Optional[str] = None
    id: Optional[str] = None
    name: Optional[str] = None
    input: Optional[Dict] = None


class ClaudeMessage(BaseModel):
    """Claude API 消息格式"""
    role: str
    content: str | List[ClaudeContentBlock]


class ClaudeTool(BaseModel):
    """Claude API 工具定义"""
    name: str
    description: Optional[str] = None
    input_schema: Dict = Field(default_factory=dict, alias="input_schema")


class ClaudeMessagesRequest(BaseModel):
    """Claude Messages API 请求格式"""
    model: str
    messages: List[ClaudeMessage]
    max_tokens: Optional[int] = 4096
    system: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[List[str]] = None
    stream: bool = False
    tools: Optional[List[ClaudeTool]] = None
    thinking: Optional[Dict] = None


class OpenAIToolFunction(BaseModel):
    """OpenAI Tool Function 定义"""
    name: str
    description: Optional[str] = None
    parameters: Dict = Field(default_factory=dict)


class OpenAITool(BaseModel):
    """OpenAI Tool 定义"""
    type: str = "function"
    function: OpenAIToolFunction


class OpenAIMessage(BaseModel):
    """OpenAI API 消息格式"""
    role: str
    content: Optional[str | List[Dict]] = None
    tool_calls: Optional[List[Dict]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class OpenAIChatRequest(BaseModel):
    """OpenAI Chat Completions API 请求格式"""
    model: str
    messages: List[OpenAIMessage]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    stop: Optional[List[str]] = None
    stream: bool = False
    tools: Optional[List[OpenAITool]] = None
    tool_choice: Optional[str | Dict] = None


# ============== 转换器 ==============

class ClaudeToOpenAIConverter:
    """Claude API 格式到 OpenAI API 格式的转换器"""

    def __init__(self, model_config: Optional[ModelConfig] = None):
        self.model_config = model_config

    def convert_messages(
        self, claude_messages: List[ClaudeMessage], system: Optional[str] = None
    ) -> List[OpenAIMessage]:
        """将 Claude 消息格式转换为 OpenAI 格式"""
        openai_messages = []

        # 添加 system 消息
        if system:
            openai_messages.append(OpenAIMessage(role="system", content=system))

        for msg in claude_messages:
            if isinstance(msg.content, str):
                openai_messages.append(OpenAIMessage(role=msg.role, content=msg.content))
            elif isinstance(msg.content, list):
                # 处理包含多个块的内容（如文本+工具使用）
                for block in msg.content:
                    if block.type == "text":
                        openai_messages.append(
                            OpenAIMessage(role=msg.role, content=block.text or "")
                        )
                    elif block.type == "tool_use":
                        # 工具调用输出，需要在 assistant 消息中添加 tool_calls
                        tool_calls = [{
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": json.dumps(block.input) if block.input else "{}",
                            }
                        }]
                        openai_messages.append(
                            OpenAIMessage(role="assistant", tool_calls=tool_calls)
                        )
                    elif block.type == "tool_result":
                        # 工具结果，转换为 tool 角色消息
                        openai_messages.append(
                            OpenAIMessage(
                                role="tool",
                                content=block.text or "",
                                tool_call_id=block.id,
                            )
                        )

        return self._merge_consecutive_messages(openai_messages)

    def _merge_consecutive_messages(
        self, messages: List[OpenAIMessage]
    ) -> List[OpenAIMessage]:
        """合并连续相同角色的消息"""
        if not messages:
            return messages

        merged = [messages[0]]
        for msg in messages[1:]:
            last_msg = merged[-1]
            if msg.role == last_msg.role and not last_msg.tool_calls and not msg.tool_calls:
                # 合并文本内容
                last_content = last_msg.content or ""
                new_content = msg.content or ""
                if isinstance(last_content, str) and isinstance(new_content, str):
                    last_msg.content = last_content + "\n" + new_content
                else:
                    # 如果内容格式复杂，保留为独立消息
                    merged.append(msg)
            else:
                merged.append(msg)
        return merged

    def convert_tools(self, claude_tools: Optional[List[ClaudeTool]]) -> Optional[List[OpenAITool]]:
        """将 Claude 工具定义转换为 OpenAI 格式"""
        if not claude_tools:
            return None

        return [
            OpenAITool(
                type="function",
                function=OpenAIToolFunction(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.input_schema,
                ),
            )
            for tool in claude_tools
        ]

    def convert_request(self, claude_req: ClaudeMessagesRequest) -> OpenAIChatRequest:
        """将 Claude 请求转换为 OpenAI 请求"""
        model_name = self._map_model_name(claude_req.model)

        return OpenAIChatRequest(
            model=model_name,
            messages=self.convert_messages(claude_req.messages, claude_req.system),
            max_tokens=claude_req.max_tokens,
            temperature=claude_req.temperature,
            top_p=claude_req.top_p,
            stop=claude_req.stop_sequences,
            stream=claude_req.stream,
            tools=self.convert_tools(claude_req.tools),
        )

    def _map_model_name(self, claude_model: str) -> str:
        """映射模型名称"""
        if self.model_config and claude_model in self.model_config.model_mapping:
            return self.model_config.model_mapping[claude_model]
        return settings.default_backend_model or claude_model


class OpenAIToClaudeConverter:
    """OpenAI API 格式到 Claude API 格式的转换器"""

    def __init__(self, model_config: Optional[ModelConfig] = None):
        self.model_config = model_config

    def convert_chunk(self, chunk: Dict, model: str, message_id: str) -> Optional[Dict]:
        """将 OpenAI 流式响应块转换为 Claude 格式"""
        if not chunk.get("choices"):
            return None

        choice = chunk["choices"][0]
        delta = choice.get("delta", {})

        event_type = None
        content_block = None

        # 处理内容增量
        if delta.get("content"):
            event_type = "content_block_delta"
            content_block = {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": delta["content"]},
            }
        # 处理工具调用
        elif delta.get("tool_calls"):
            tool_call = delta["tool_calls"][0]
            event_type = "content_block_delta"
            content_block = {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "tool_use_delta",
                    "id": tool_call.get("id", ""),
                    "name": tool_call.get("function", {}).get("name", ""),
                    "partial_json": tool_call.get("function", {}).get("arguments", ""),
                },
            }
        # 处理完成标记
        elif choice.get("finish_reason"):
            event_type = "message_stop"
            content_block = {"type": "message_stop"}

        if not event_type:
            return None

        return {
            "type": event_type,
            **content_block,
        }

    def convert_response(self, openai_resp: Dict) -> Dict:
        """将 OpenAI 完整响应转换为 Claude 格式"""
        choice = openai_resp["choices"][0]
        message = choice["message"]

        # 构建 Claude 格式的 content
        content = []

        # 处理普通文本响应
        if message.get("content"):
            content.append({
                "type": "text",
                "text": message["content"],
            })

        # 处理工具调用
        if message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                func = tool_call.get("function", {})
                try:
                    tool_input = json.loads(func.get("arguments", "{}"))
                except json.JSONDecodeError:
                    tool_input = {}

                content.append({
                    "type": "tool_use",
                    "id": tool_call["id"],
                    "name": func.get("name", ""),
                    "input": tool_input,
                })

        return {
            "id": f"msg_{openai_resp.get('id', str(uuid.uuid4()))}",
            "type": "message",
            "role": "assistant",
            "model": openai_resp.get("model", "unknown"),
            "content": content,
            "stop_reason": choice.get("finish_reason"),
            "usage": {
                "input_tokens": openai_resp.get("usage", {}).get("prompt_tokens", 0),
                "output_tokens": openai_resp.get("usage", {}).get("completion_tokens", 0),
            },
        }


# ============== FastAPI 应用 ==============

app = FastAPI(title="Claude API Adapter", version="1.0.0")

# 创建全局转换器实例
claude_to_openai = ClaudeToOpenAIConverter()
openai_to_claude = OpenAIToClaudeConverter()


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """记录所有请求日志"""
    start_time = time.time()
    request_id = str(uuid.uuid4())[:8]

    logger.info(f"[{request_id}] {request.method} {request.url.path} - Started")

    try:
        response = await call_next(request)
        duration = time.time() - start_time
        logger.info(
            f"[{request_id}] {request.method} {request.url.path} - "
            f"{response.status_code} - {duration:.2f}s"
        )
        return response
    except Exception as e:
        duration = time.time() - start_time
        logger.error(
            f"[{request_id}] {request.method} {request.url.path} - "
            f"Error: {str(e)} - {duration:.2f}s"
        )
        raise


@app.get("/v1/models")
async def list_models():
    """列出可用模型（模拟 Claude API 格式）"""
    models = []
    for model_id, display_name in settings.available_models.items():
        models.append({
            "type": "model",
            "id": model_id,
            "display_name": display_name,
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-01T00:00:00Z",
        })

    return {"data": models, "has_more": False, "first_id": None, "last_id": None}


@app.post("/v1/messages")
async def create_message(request: Request):
    """处理 Claude Messages API 请求并转发到 OpenAI-compatible 后端"""
    body = await request.json()
    logger.debug(f"Received request: {json.dumps(body, indent=2)}")

    try:
        claude_req = ClaudeMessagesRequest(**body)
    except Exception as e:
        logger.error(f"Invalid request format: {e}")
        raise HTTPException(status_code=400, detail=f"Invalid request: {str(e)}")

    # 转换请求
    openai_req = claude_to_openai.convert_request(claude_req)
    logger.debug(f"Converted to OpenAI format: {openai_req.model_dump_json()}")

    # 获取后端配置
    backend_url = settings.backend_base_url.rstrip("/") + "/v1/chat/completions"
    api_key = settings.backend_api_key

    if not api_key:
        logger.error("Backend API key not configured")
        raise HTTPException(status_code=500, detail="Backend API key not configured")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    # 处理流式请求
    if claude_req.stream:
        return await handle_streaming_request(
            backend_url, headers, openai_req, claude_req.model
        )

    # 处理非流式请求
    return await handle_non_streaming_request(backend_url, headers, openai_req)


async def handle_streaming_request(
    url: str, headers: Dict, openai_req: OpenAIChatRequest, model: str
) -> StreamingResponse:
    """处理流式请求"""

    async def generate_sse() -> AsyncGenerator[str, None]:
        message_id = f"msg_{uuid.uuid4().hex[:24]}"

        # 发送消息开始事件
        yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': message_id, 'type': 'message', 'role': 'assistant', 'model': model, 'content': [], 'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': 0, 'output_tokens': 0}}})}\n\n"

        # 发送内容块开始
        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"

        async with httpx.AsyncClient(timeout=settings.backend_timeout) as client:
            try:
                async with client.stream(
                    "POST",
                    url,
                    headers=headers,
                    json=openai_req.model_dump(exclude_none=True),
                ) as response:
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str == "[DONE]":
                                break

                            try:
                                chunk = json.loads(data_str)
                                converted = openai_to_claude.convert_chunk(
                                    chunk, model, message_id
                                )
                                if converted:
                                    yield f"event: {converted['type']}\ndata: {json.dumps(converted)}\n\n"
                            except json.JSONDecodeError:
                                logger.warning(f"Failed to parse SSE chunk: {data_str}")
                                continue

            except httpx.HTTPStatusError as e:
                logger.error(f"Backend error: {e}")
                error_data = {
                    "type": "error",
                    "error": {"type": "api_error", "message": str(e)},
                }
                yield f"event: error\ndata: {json.dumps(error_data)}\n\n"

        # 发送内容块结束
        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"

        # 发送消息停止事件
        yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"

    return StreamingResponse(
        generate_sse(),
        media_type="text/event-stream",
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


async def handle_non_streaming_request(
    url: str, headers: Dict, openai_req: OpenAIChatRequest
) -> Dict:
    """处理非流式请求"""
    async with httpx.AsyncClient(timeout=settings.backend_timeout) as client:
        try:
            response = await client.post(
                url,
                headers=headers,
                json=openai_req.model_dump(exclude_none=True),
            )
            response.raise_for_status()

            openai_resp = response.json()
            logger.debug(f"Backend response: {json.dumps(openai_resp, indent=2)}")

            return openai_to_claude.convert_response(openai_resp)

        except httpx.HTTPStatusError as e:
            logger.error(f"Backend error: {e.response.text}")
            try:
                error_detail = e.response.json()
            except:
                error_detail = {"error": str(e)}
            raise HTTPException(status_code=e.response.status_code, detail=error_detail)
        except Exception as e:
            logger.error(f"Request failed: {e}")
            raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def catch_all(request: Request, path: str):
    """捕获所有未处理的请求"""
    logger.warning(f"Unhandled request: {request.method} /{path}")
    raise HTTPException(status_code=404, detail=f"Endpoint /{path} not implemented")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
