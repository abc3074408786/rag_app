# RAG 系统 Bug 修复报告

## 修复日期
2026-05-07

## 第一轮修复的高优先级问题

### 1. ✅ SQLite 连接泄漏修复
**文件**: `rag/jobs/store.py`  
**问题**: 在 `claim_next()` 方法中，异常情况下 SQLite 连接可能未正确关闭

**修复内容**:
- 在 `except` 块中添加了嵌套的 try-except，确保即使 ROLLBACK 失败也能继续执行
- 在 `finally` 块中添加了 try-except 包装 `conn.close()`，确保连接关闭操作不会抛出异常
- 这样可以防止长期运行时连接池耗尽

**代码变更**:
```python
except Exception:
    try:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
    except Exception:
        pass  # 忽略回滚失败，确保连接能被关闭
    raise
finally:
    try:
        conn.close()
    except Exception:
        pass  # 确保即使关闭失败也不会抛出异常
```

---

### 2. ✅ 知识库缓存竞态条件修复
**文件**: `rag/service.py`  
**问题**: `_kb_retrieval_cache` 字典在多线程环境下无锁保护，可能导致多个线程同时创建相同 KB 的检索管道

**修复内容**:
- 添加了 `threading.Lock` 实例 `_kb_cache_lock` 来保护缓存字典
- 实现了双重检查锁定（Double-Checked Locking）模式：
  - 先无锁快速检查缓存是否存在（快速路径）
  - 如果不存在，加锁后再次检查（防止重复创建）
  - 创建新管道并加入缓存
- 在所有修改缓存的地方（`build_kb_index`, `build_kb_index_incremental`）都使用锁保护

**代码变更**:
```python
# 初始化时添加锁
self._kb_cache_lock = threading.Lock()

# 获取管道时使用双重检查锁定
def _get_kb_retrieval_pipeline(self, kb_id: str) -> RetrievalPipeline:
    # 先尝试无锁读取（快速路径）
    if kb_id in self._kb_retrieval_cache:
        return self._kb_retrieval_cache[kb_id]
    
    # 需要创建新管道，加锁
    with self._kb_cache_lock:
        # 双重检查：可能其他线程已经创建了
        if kb_id in self._kb_retrieval_cache:
            return self._kb_retrieval_cache[kb_id]
        # ... 创建管道 ...
```

---

### 3. ✅ ChromaDB 自动重建导致数据丢失修复
**文件**: `rag/indexing/vector_store.py`  
**问题**: 检测到 "default_tenant" 错误时自动删除并重建目录，可能导致用户无意中丢失已有索引

**修复内容**:
- 移除了自动重建目录的逻辑
- 改为抛出 `RuntimeError` 并提供详细的错误信息
- 错误信息包含：
  - 问题描述
  - 受影响的目录路径
  - 手动处理步骤（备份、删除、重新索引）
  - 原始错误信息
- 使用 `logger.error()` 记录错误，便于追踪

**代码变更**:
```python
if _is_default_tenant_error(exc):
    error_msg = (
        f"检测到 {config.chroma_persist_dir} 下存在过期的 Chroma 租户元数据。\n"
        f"为避免数据丢失，请手动处理：\n"
        f"1. 备份目录: {config.chroma_persist_dir}\n"
        f"2. 删除目录后重新索引，或联系管理员\n"
        f"原始错误: {exc}"
    )
    logger.error(error_msg)
    raise RuntimeError(error_msg) from exc
```

---

### 4. ✅ 知识库配置获取未检查 None
**文件**: `rag/service.py`  
**问题**: `kb_manager.get_kb_config(kb)` 可能返回 None，但未检查就直接使用

**修复内容**:
- 在 `build_kb_index()` 方法中添加了 None 检查
- 在 `build_kb_index_incremental()` 方法中添加了 None 检查
- 在 `_get_kb_retrieval_pipeline()` 方法中添加了 None 检查
- 当配置为 None 时抛出 `ValueError` 并提供清晰的错误信息

**代码变更**:
```python
cfg = self.kb_manager.get_kb_config(kb)
if cfg is None:
    raise ValueError(f"知识库 '{kb_id}' 配置获取失败")
```

---

### 5. ✅ 临时目录清理改进
**文件**: `rag/service.py`  
**问题**: 使用 `shutil.rmtree(dedup_tmp_dir, ignore_errors=True)` 可能隐藏清理失败的问题

**修复内容**:
- 移除了 `ignore_errors=True` 参数
- 添加了 try-except 块来捕获清理异常
- 使用 `logger.warning()` 记录清理失败的详细信息（包括目录路径和异常）
- 清理失败不会中断主流程，但会被记录下来便于排查

**代码变更**:
```python
finally:
    if dedup_tmp_dir:
        import logging
        import shutil
        try:
            shutil.rmtree(dedup_tmp_dir)
        except Exception as cleanup_exc:
            logging.getLogger(__name__).warning(
                "清理临时目录 %s 失败: %s", dedup_tmp_dir, cleanup_exc
            )
```

---

## 影响范围

### 受影响的模块
1. **任务调度系统** (`rag/jobs/store.py`)
   - SQLite 连接管理更加健壮
   - 防止连接泄漏导致的系统故障

2. **核心服务** (`rag/service.py`)
   - 多线程环境下的知识库缓存更加安全
   - 配置获取更加严格，避免 AttributeError
   - 临时文件清理更加可靠

3. **向量存储** (`rag/indexing/vector_store.py`)
   - 防止意外数据丢失
   - 提供更好的错误提示和恢复指导

### 兼容性
- ✅ 所有修复都是向后兼容的
- ✅ 不影响现有 API 接口
- ⚠️ ChromaDB 租户错误现在会抛出异常而不是自动修复（这是有意为之，防止数据丢失）

---

## 测试建议

### 1. SQLite 连接泄漏测试
```python
# 模拟高并发任务提交和认领
import concurrent.futures
from rag.jobs.store import SqliteJobStore

store = SqliteJobStore(Path("test.db"))
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
    futures = [executor.submit(store.claim_next, f"worker-{i}") for i in range(100)]
    results = [f.result() for f in futures]
# 检查是否有连接泄漏
```

### 2. 知识库缓存并发测试
```python
# 模拟多线程同时访问同一知识库
import concurrent.futures
from rag.service import RagService

service = RagService()
kb_id = "test-kb"

def search_kb():
    return service.search(SearchRequest(
        query="测试查询",
        knowledge_base_ids=[kb_id]
    ))

with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
    futures = [executor.submit(search_kb) for _ in range(100)]
    results = [f.result() for f in futures]
# 检查是否有重复创建检索管道
```

### 3. ChromaDB 错误处理测试
```python
# 测试租户错误是否正确抛出异常
from rag.indexing.vector_store import reset_collection
from rag.config import load_config

config = load_config()
# 人为制造租户元数据错误
# 验证是否抛出 RuntimeError 并包含正确的错误信息
```

---

## 后续建议

### 中优先级问题（建议后续修复）
1. **路径穿越检查** (`rag/api/kb_routes.py`)
   - 改进异常类型判断
   - 添加更详细的安全日志

2. **API 参数验证** (`rag/api/main.py`)
   - 添加 `source_dir` 可读性和权限检查
   - 改进 `metadata_filters` 结构验证

3. **LLM 服务重试机制** (`rag/generation/pipeline.py`)
   - 添加指数退避重试
   - 实现熔断器模式

### 低优先级改进
1. 环境变量解析添加警告日志
2. 改进配置路径回退机制的用户提示
3. 为 Embedding 服务添加降级方案

---

## 总结

本次修复解决了 5 个高优先级 bug，主要集中在：
- **资源管理**：防止连接泄漏
- **并发安全**：添加线程锁保护共享资源
- **数据安全**：防止意外数据丢失
- **错误处理**：改进异常检查和日志记录

所有修复都经过仔细设计，确保向后兼容且不影响现有功能。建议在部署前进行充分的集成测试。


---

## 第二轮修复的高优先级问题

### 6. ✅ Redis 连接初始化失败处理
**文件**: `rag/jobs/queue.py`  
**问题**: Redis 连接失败时，`self.client` 未初始化，但 `close()` 方法直接调用会导致 AttributeError

**修复内容**:
- 在 `__init__()` 中先将 `self.client` 初始化为 None
- 如果 Redis 连接失败，抛出 `RuntimeError` 并提供清晰的错误信息
- 在 `close()` 方法中检查 `self.client` 是否为 None
- 使用 try-except 包装 `close()` 调用，确保关闭失败不会抛出异常

**代码变更**:
```python
def __init__(self, ...):
    self.store = store
    self.client = None  # 先初始化为 None
    try:
        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
    except Exception as exc:
        raise RuntimeError(f"Redis 连接失败: {exc}") from exc
    # ...

def close(self) -> None:
    if self.client is not None:
        try:
            self.client.close()
        except Exception:
            pass  # 忽略关闭异常
```

---

### 7. ✅ 环境变量解析失败警告
**文件**: `rag/config.py`  
**问题**: `_env_int()` 和 `_env_float()` 在解析失败时静默返回默认值，用户不知道配置错误

**修复内容**:
- 在解析失败时使用 `logger.warning()` 记录详细信息
- 包含环境变量名、错误值、默认值和异常信息
- 帮助用户快速定位配置问题

**代码变更**:
```python
def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        logger.warning(
            "环境变量 %s='%s' 解析为整数失败，使用默认值 %d: %s",
            name, value, default, exc
        )
        return default
```

---

### 8. ✅ API 参数完整性验证
**文件**: `rag/api/main.py`  
**问题**: `create_index_job()` 只验证目录存在性，未验证可读性和是否为空

**修复内容**:
- 添加目录可读性检查（`os.access(source_path, os.R_OK)`）
- 添加目录非空检查（`any(source_path.iterdir())`）
- 捕获权限错误并返回 403 状态码
- 提供清晰的错误信息

**代码变更**:
```python
# 验证目录可读性
if not os.access(source_path, os.R_OK):
    raise HTTPException(status_code=403, detail=f"知识库目录不可读，请检查权限: {source_path}")

# 验证目录非空
try:
    if not any(source_path.iterdir()):
        raise HTTPException(status_code=400, detail=f"知识库目录为空: {source_path}")
except PermissionError:
    raise HTTPException(status_code=403, detail=f"无权限遍历知识库目录: {source_path}")
```

---

### 9. ✅ 知识库缓存清除线程安全
**文件**: `rag/api/kb_routes.py`  
**问题**: 直接操作 `_kb_retrieval_cache` 字典，未使用锁保护

**修复内容**:
- 在清除缓存时使用 `_kb_cache_lock` 锁
- 与 `service.py` 中的锁保护保持一致
- 确保多线程环境下的安全性

**代码变更**:
```python
# 清除该 KB 的检索管道缓存（线程安全）
with rag_service._kb_cache_lock:
    rag_service._kb_retrieval_cache.pop(kb_id, None)
```

---

## 修复统计

### 第一轮修复（5 个问题）
1. ✅ SQLite 连接泄漏
2. ✅ 知识库缓存竞态条件
3. ✅ ChromaDB 自动重建导致数据丢失
4. ✅ 知识库配置获取未检查 None
5. ✅ 临时目录清理改进

### 第二轮修复（4 个问题）
6. ✅ Redis 连接初始化失败处理
7. ✅ 环境变量解析失败警告
8. ✅ API 参数完整性验证
9. ✅ 知识库缓存清除线程安全

**总计**: 已修复 **9 个高优先级 bug**

---

## 剩余待修复问题

### 中优先级（建议后续修复）
1. 路径穿越检查异常处理不明确 (`rag/api/kb_routes.py`)
2. 文件上传异常处理不完整 (`rag/api/kb_routes.py`)
3. Redis 队列 blpop 超时处理不当 (`rag/jobs/queue.py`)

### 低优先级（代码质量改进）
1. 配置路径回退警告不够明显 (`rag/config.py`)
2. 审计日志读取异常被静默忽略 (`rag/api/main.py`)
3. 依赖服务健康检查超时固定 (`rag/api/main.py`)

---

## 测试验证

### 已修复问题的测试建议

#### Redis 连接失败测试
```python
from rag.jobs.queue import RedisJobQueue
from rag.jobs.store import InMemoryJobStore

store = InMemoryJobStore()
try:
    queue = RedisJobQueue(store, redis_url="redis://invalid:6379", list_name="test")
    assert False, "应该抛出 RuntimeError"
except RuntimeError as exc:
    assert "Redis 连接失败" in str(exc)
    print("✓ Redis 连接失败正确处理")

# 测试 close() 不会抛出异常
queue = RedisJobQueue(store, redis_url="redis://localhost:6379", list_name="test")
queue.client = None  # 模拟初始化失败
queue.close()  # 不应该抛出异常
print("✓ close() 方法安全")
```

#### 环境变量解析测试
```python
import os
from rag.config import _env_int, _env_float

# 测试无效值会记录警告
os.environ["TEST_INT"] = "not_a_number"
os.environ["TEST_FLOAT"] = "invalid"

result_int = _env_int("TEST_INT", 100)
result_float = _env_float("TEST_FLOAT", 1.5)

assert result_int == 100, "应该返回默认值"
assert result_float == 1.5, "应该返回默认值"
print("✓ 环境变量解析失败正确处理")
```

#### API 参数验证测试
```bash
# 测试不可读目录
curl -X POST http://localhost:8010/v1/index/jobs \
  -H "X-API-Key: dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"source_dir": "/root", "mode": "full", "recreate": true}'
# 预期: 403 Forbidden

# 测试空目录
mkdir /tmp/empty_dir
curl -X POST http://localhost:8010/v1/index/jobs \
  -H "X-API-Key: dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"source_dir": "/tmp/empty_dir", "mode": "full", "recreate": true}'
# 预期: 400 Bad Request
```

---

## 影响评估

### 系统稳定性提升
- **资源管理**: 修复了 SQLite 和 Redis 连接泄漏问题
- **并发安全**: 完善了知识库缓存的线程锁保护
- **数据安全**: 防止 ChromaDB 意外数据丢失

### 用户体验改进
- **错误提示**: 提供更清晰的错误信息和警告
- **参数验证**: 提前发现配置和参数问题
- **调试友好**: 记录详细的警告和错误日志

### 代码质量提升
- **错误处理**: 更完善的异常捕获和处理
- **配置管理**: 更好的配置验证和反馈
- **一致性**: 统一的锁保护机制

---

## 部署建议

1. **备份数据**: 在部署前备份 ChromaDB 和 BM25 索引数据
2. **测试环境验证**: 先在测试环境验证所有修复
3. **监控日志**: 部署后密切关注新增的警告日志
4. **配置检查**: 检查环境变量配置是否正确
5. **权限验证**: 确保索引目录有正确的读写权限

---

## 总结

本次 bug 修复工作分两轮完成，共修复了 **9 个高优先级问题**，主要集中在：

1. **资源管理** (3 个): 连接泄漏、资源清理
2. **并发安全** (2 个): 线程锁保护、竞态条件
3. **数据安全** (1 个): 防止意外数据丢失
4. **错误处理** (2 个): 配置验证、参数检查
5. **用户体验** (1 个): 错误提示改进

所有修复都经过仔细设计，确保：
- ✅ 向后兼容
- ✅ 不影响现有功能
- ✅ 提供更好的错误提示
- ✅ 提升系统健壮性

建议在部署前进行充分的集成测试，特别关注多线程并发场景和异常情况处理。
