/**
 * RAG 生产级服务器 - API 客户端
 * 负责与后端 API 进行通信，封装所有 HTTP 请求
 */

// ==================== API 客户端类 ====================
class RAGApiClient {
    constructor() {
        /** @type {string} API 基础 URL
         *  优先级：localStorage 保存值 > 同源地址 > 默认 8010 端口
         *  当前端由 FastAPI 同源托管时自动使用当前域名，无需手动配置。
         */
        this.baseUrl = this._detectBaseUrl();
        /** @type {string|null} API Key */
        this.apiKey = null;

        // 从 localStorage 加载配置
        this._loadConfig();
    }

    /**
     * 自动检测 API 基础 URL：
     * 1. 如果当前页面就是由 API 服务器托管（同源），直接用 origin
     * 2. 否则回退到 localhost:8010（默认 API 端口）
     * @returns {string}
     */
    _detectBaseUrl() {
        const origin = window.location.origin;
        // 如果不是本地文件协议且不是纯前端开发服务器的常见端口，认为是同源部署
        if (origin && !origin.startsWith('file://')) {
            // 纯前端预览端口（如 5173/3000/8080 等）不应作为 API 地址
            const devPorts = ['3000', '5173', '5174', '4200', '8080'];
            const port = window.location.port;
            if (!devPorts.includes(port)) {
                return origin;
            }
        }
        return 'http://localhost:8010';
    }

    // ==================== 配置管理 ====================

    /**
     * 从 localStorage 加载保存的配置
     */
    _loadConfig() {
        try {
            const savedUrl = localStorage.getItem('rag_api_base_url');
            if (savedUrl) {
                this.baseUrl = savedUrl.replace(/\/+$/, ''); // 移除末尾斜杠
            }
            const savedKey = localStorage.getItem('rag_api_key');
            if (savedKey) {
                this.apiKey = savedKey;
            }
        } catch (e) {
            console.warn('无法从 localStorage 加载配置:', e);
        }
    }

    /**
     * 保存配置到 localStorage
     * @param {string} url - API 基础 URL
     * @param {string} apiKey - API Key
     */
    saveConfig(url, apiKey) {
        this.baseUrl = url.replace(/\/+$/, '');
        this.apiKey = apiKey || null;
        try {
            localStorage.setItem('rag_api_base_url', this.baseUrl);
            if (this.apiKey) {
                localStorage.setItem('rag_api_key', this.apiKey);
            } else {
                localStorage.removeItem('rag_api_key');
            }
        } catch (e) {
            console.warn('无法保存配置到 localStorage:', e);
        }
    }

    /**
     * 获取当前配置
     * @returns {{baseUrl: string, apiKey: string|null}}
     */
    getConfig() {
        return {
            baseUrl: this.baseUrl,
            apiKey: this.apiKey ? '••••••••' + (this.apiKey.length > 8 ? this.apiKey.slice(-4) : '') : null
        };
    }

    // ==================== HTTP 请求封装 ====================

    /**
     * 构建请求头
     * @returns {HeadersInit}
     */
    _getHeaders() {
        const headers = {
            'Content-Type': 'application/json',
        };
        if (this.apiKey) {
            headers['X-API-Key'] = this.apiKey;
        }
        return headers;
    }

    /**
     * 发送 HTTP 请求
     * @param {string} endpoint - API 端点路径（不含基础 URL）
     * @param {RequestInit} options - fetch 选项
     * @returns {Promise<any>} 响应数据
     */
    async request(endpoint, options = {}) {
        const url = `${this.baseUrl}${endpoint}`;
        const config = {
            ...options,
            headers: {
                ...this._getHeaders(),
                ...options.headers,
            },
        };

        try {
            const response = await fetch(url, config);

            // 处理非 JSON 响应
            const contentType = response.headers.get('content-type');
            let data;
            if (contentType && contentType.includes('application/json')) {
                data = await response.json();
            } else {
                data = await response.text();
            }

            // 处理 HTTP 错误
            if (!response.ok) {
                const error = new Error(data.detail || data.message || `HTTP ${response.status}: ${response.statusText}`);
                error.status = response.status;
                error.data = data;
                throw error;
            }

            return data;
        } catch (error) {
            // 网络错误
            if (error.name === 'TypeError' && error.message.includes('fetch')) {
                const networkError = new Error(`无法连接到服务器: ${this.baseUrl}`);
                networkError.status = 0;
                networkError.isNetworkError = true;
                throw networkError;
            }
            throw error;
        }
    }

    /**
     * 发送 GET 请求
     * @param {string} endpoint - API 端点
     * @param {Record<string, string>} params - 查询参数
     * @returns {Promise<any>}
     */
    async get(endpoint, params = {}) {
        let url = endpoint;
        const queryString = new URLSearchParams(params).toString();
        if (queryString) {
            url += `?${queryString}`;
        }
        return this.request(url, { method: 'GET' });
    }

    /**
     * 发送 POST 请求
     * @param {string} endpoint - API 端点
     * @param {any} body - 请求体
     * @returns {Promise<any>}
     */
    async post(endpoint, body = {}) {
        return this.request(endpoint, {
            method: 'POST',
            body: JSON.stringify(body),
        });
    }

    /**
     * 发送 PUT 请求
     * @param {string} endpoint - API 端点
     * @param {any} body - 请求体
     * @returns {Promise<any>}
     */
    async put(endpoint, body = {}) {
        return this.request(endpoint, {
            method: 'PUT',
            body: JSON.stringify(body),
        });
    }

    /**
     * 发送 DELETE 请求
     * @param {string} endpoint - API 端点
     * @returns {Promise<any>}
     */
    async delete(endpoint) {
        return this.request(endpoint, { method: 'DELETE' });
    }

    // ==================== API 接口方法 ====================

    // ---------- 健康检查 ----------

    /**
     * 获取 API 健康状态
     * @returns {Promise<{status: string, version?: string, uptime?: number}>}
     */
    async healthCheck() {
        return this.get('/health');
    }

    // ---------- 系统信息 ----------

    /**
     * 获取系统状态概览
     * @returns {Promise<object>}
     */
    async getSystemStatus() {
        return this.get('/v1/system/status');
    }

    /**
     * 获取系统配置信息
     * @returns {Promise<object>}
     */
    async getSystemConfig() {
        return this.get('/v1/system/config');
    }

    // ---------- 索引管理 ----------

    /**
     * 创建索引任务
     * @param {object} params - 索引参数
     * @param {string} params.knowledge_base_dir - 知识库目录
     * @param {string} [params.index_mode='incremental'] - 索引模式
     * @param {boolean} [params.rebuild=false] - 是否重建
     * @param {boolean|null} [params.enable_llm_extraction=null] - 是否启用 LLM 元数据抽取
     * @returns {Promise<object>} 任务信息
     */
    async createIndexTask(params) {
        const payload = {
            source_dir: params.knowledge_base_dir,
            mode: params.index_mode || 'incremental',
            recreate: params.rebuild || false,
        };
        if (params.enable_llm_extraction !== undefined && params.enable_llm_extraction !== null) {
            payload.enable_llm_extraction = params.enable_llm_extraction;
        }
        return this.post('/v1/index/jobs', payload);
    }

    /**
     * 获取索引任务列表
     * @param {object} [params] - 查询参数
     * @param {number} [params.limit=20] - 返回数量
     * @param {number} [params.offset=0] - 偏移量
     * @param {string} [params.status] - 按状态筛选
     * @returns {Promise<object>}
     */
    async getIndexTasks(params = {}) {
        return this.get('/v1/index/jobs', {
            limit: params.limit || 20,
            offset: params.offset || 0,
            ...(params.status ? { status: params.status } : {}),
        });
    }

    /**
     * 获取单个索引任务详情
     * @param {string} taskId - 任务 ID
     * @returns {Promise<object>}
     */
    async getIndexTaskDetail(taskId) {
        return this.get(`/v1/index/jobs/${taskId}`);
    }

    /**
     * 获取单个索引任务详情（兼容旧调用名）
     * @param {string} taskId - 任务 ID
     * @returns {Promise<object>}
     */
    async getIndexTask(taskId) {
        return this.getIndexTaskDetail(taskId);
    }

    /**
     * 删除已结束的索引任务历史记录
     * @param {string} taskId - 任务 ID
     * @returns {Promise<object>}
     */
    async deleteIndexTask(taskId) {
        return this.delete(`/v1/index/jobs/${encodeURIComponent(taskId)}`);
    }

    /**
     * 获取已索引的文档源列表
     * @returns {Promise<object>}
     */
    async getIndexedSources() {
        return this.get('/v1/index/sources');
    }

    /**
     * 删除指定文档源的索引
     * @param {string} source - 文档源路径
     * @returns {Promise<object>}
     */
    async deleteIndexedSource(source) {
        return this.delete(`/v1/index/sources?source=${encodeURIComponent(source)}`);
    }

    /**
     * 获取索引统计信息
     * @returns {Promise<object>}
     */
    async getIndexStats() {
        return this.get('/v1/index/metadata');
    }

    // ---------- 知识库（多库）----------

    /**
     * 列出全部知识库
     * @returns {Promise<Array>}
     */
    async listKnowledgeBases() {
        return this.get('/v1/knowledge-bases');
    }

    /**
     * 获取单个知识库
     * @param {string} kbId - 知识库 ID
     */
    async getKnowledgeBase(kbId) {
        return this.get(`/v1/knowledge-bases/${encodeURIComponent(kbId)}`);
    }

    /**
     * 创建知识库
     * @param {object} payload - { id, name, description?, source_dir? }
     */
    async createKnowledgeBase(payload) {
        return this.post('/v1/knowledge-bases', payload);
    }

    /**
     * 更新知识库元数据
     * @param {string} kbId
     * @param {object} fields - { name?, description?, source_dir? }
     */
    async updateKnowledgeBase(kbId, fields) {
        return this.put(`/v1/knowledge-bases/${encodeURIComponent(kbId)}`, fields);
    }

    /**
     * 删除知识库（含索引数据，取决于后端实现）
     * @param {string} kbId
     */
    async deleteKnowledgeBase(kbId) {
        return this.delete(`/v1/knowledge-bases/${encodeURIComponent(kbId)}`);
    }

    /**
     * 对指定知识库执行索引（同步完成后返回统计）
     * @param {string} kbId
     * @param {object} [params] - { source_dir?, mode?, recreate?, enable_llm_extraction? }
     */
    async createKbIndexJob(kbId, params = {}) {
        const body = {
            mode: params.mode || 'full',
            recreate: params.recreate !== undefined ? !!params.recreate : true,
        };
        if (params.source_dir) body.source_dir = params.source_dir;
        if (params.enable_llm_extraction !== undefined && params.enable_llm_extraction !== null) {
            body.enable_llm_extraction = !!params.enable_llm_extraction;
        }
        return this.post(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/index-jobs`, body);
    }

    /**
     * 浏览知识库中文档分块
     * @param {string} kbId
     * @param {object} [params] - limit, offset, source, book
     */
    async listKbDocuments(kbId, params = {}) {
        return this.get(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/documents`, {
            limit: params.limit ?? 20,
            offset: params.offset ?? 0,
            ...(params.source ? { source: params.source } : {}),
            ...(params.book ? { book: params.book } : {}),
        });
    }

    /**
     * 知识库统计（块数、来源分布等）
     * @param {string} kbId
     */
    async getKbStats(kbId) {
        return this.get(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/stats`);
    }

    // ---------- 文件上传 / 管理 ----------

    /**
     * 上传文件到知识库
     * @param {string} kbId
     * @param {FileList|File[]} files
     * @param {object} options - { relativePaths?: string[], autoIndex?: boolean, onProgress?: fn }
     * @returns {Promise<object>}
     */
    async uploadFilesToKb(kbId, files, options = {}) {
        const formData = new FormData();
        for (const file of files) {
            formData.append('files', file);
        }
        if (options.relativePaths && options.relativePaths.length) {
            formData.append('relative_paths', JSON.stringify(options.relativePaths));
        }
        if (options.autoIndex) {
            formData.append('auto_index', 'true');
        }

        const url = `${this.baseUrl}/v1/knowledge-bases/${encodeURIComponent(kbId)}/upload`;
        const headers = {};
        if (this.apiKey) headers['X-API-Key'] = this.apiKey;

        return new Promise((resolve, reject) => {
            const xhr = new XMLHttpRequest();
            xhr.open('POST', url);
            Object.entries(headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));
            console.log(`[Upload] XHR POST ${url}, files=${files.length}, apiKey=${this.apiKey ? 'set' : 'missing'}`);

            if (options.onProgress) {
                xhr.upload.addEventListener('progress', (e) => {
                    if (e.lengthComputable) {
                        options.onProgress(Math.round((e.loaded / e.total) * 100));
                    }
                });
            }
            xhr.onload = () => {
                console.log(`[Upload] XHR completed status=${xhr.status}, response=${xhr.responseText?.slice(0, 500) || ''}`);
                if (xhr.status >= 200 && xhr.status < 300) {
                    resolve(JSON.parse(xhr.responseText));
                } else {
                    try { reject(new Error(JSON.parse(xhr.responseText).detail || xhr.statusText)); }
                    catch { reject(new Error(xhr.statusText)); }
                }
            };
            xhr.onerror = () => {
                console.error(`[Upload] XHR network error status=${xhr.status}, readyState=${xhr.readyState}`);
                reject(new Error('网络错误'));
            };
            xhr.onabort = () => {
                console.error(`[Upload] XHR aborted status=${xhr.status}, readyState=${xhr.readyState}`);
                reject(new Error('上传连接已中断'));
            };
            xhr.send(formData);
        });
    }

    /**
     * 从服务器本机路径导入文件或目录到知识库
     * @param {string} kbId
     * @param {string} path - 服务器本机路径，如 /kb_data/data2/docs 或 /data/file.md
     * @param {object} options - { autoIndex?: boolean }
     * @returns {Promise<object>}
     */
    async importLocalPathToKb(kbId, path, options = {}) {
        return this.post(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/import-local`, {
            path,
            auto_index: !!options.autoIndex,
        });
    }

    /**
     * 列出知识库中的文件
     */
    async listKbFiles(kbId) {
        return this.get(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/files`);
    }

    /**
     * 删除知识库中的指定文件
     */
    async deleteKbFile(kbId, filePath) {
        return this.delete(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/files/${encodeURIComponent(filePath)}`);
    }

    // ---------- 智能路由 / 模板 / API Key 绑定 ----------

    /**
     * 智能路由：根据查询自动选择最相关的知识库
     */
    async autoRouteQuery(query, topN = 3) {
        return this.post('/v1/knowledge-bases/auto-route', { query, top_n: topN });
    }

    /**
     * 获取知识库模板列表
     */
    async listKbTemplates() {
        return this.get('/v1/knowledge-bases/templates');
    }

    /**
     * 获取知识库绑定的 API Key 列表
     */
    async getKbApiKeys(kbId) {
        return this.get(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/api-keys`);
    }

    /**
     * 更新知识库绑定的 API Key 列表
     */
    async updateKbApiKeys(kbId, keys) {
        return this.put(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/api-keys`, { allowed_api_keys: keys });
    }

    // ---------- 智能问答 ----------

    /**
     * 提交问答请求
     * @param {object} params - 问答参数
     * @param {string} params.question - 问题
     * @param {string} [params.strategy='hybrid'] - 检索策略
     * @param {number} [params.top_k=5] - 返回结果数量
     * @param {string[]} [params.knowledge_base_ids] - 指定检索的知识库 ID，不传则走默认知识库
     * @param {object} [params.metadata_filters] - 元数据过滤
     * @returns {Promise<object>} 问答结果
     */
    async askQuestion(params) {
        const body = {
            query: params.question,
            strategy: params.strategy || 'hybrid',
            top_k: params.top_k || 5,
            enable_evaluation: !!params.enable_evaluation,
        };
        if (params.knowledge_base_ids && params.knowledge_base_ids.length > 0) {
            body.knowledge_base_ids = params.knowledge_base_ids;
        }
        if (params.metadata_filters && Object.keys(params.metadata_filters).length > 0) {
            body.metadata_filters = params.metadata_filters;
        }
        return this.post('/v1/qa', body);
    }

    /**
     * 获取问答历史记录
     * @param {object} [params] - 查询参数
     * @param {number} [params.limit=10] - 返回数量
     * @returns {Promise<object>}
     */
    async getQAHistory(params = {}) {
        return this.get('/v1/qa/history', {
            limit: params.limit || 10,
        });
    }

    // ---------- 监控 ----------

    /**
     * 获取依赖服务状态
     * @returns {Promise<object>}
     */
    async getDependencies() {
        return this.get('/v1/monitoring/dependencies');
    }

    /**
     * 获取审计日志
     * @param {object} [params] - 查询参数
     * @param {number} [params.limit=50] - 返回数量
     * @param {number} [params.offset=0] - 偏移量
     * @returns {Promise<object>}
     */
    async getAuditLogs(params = {}) {
        return this.get('/v1/monitoring/audit-logs', {
            limit: params.limit || 50,
            offset: params.offset || 0,
        });
    }

    // ---------- 设置 ----------

    /**
     * 获取模型配置
     * @returns {Promise<object>}
     */
    async getModelConfig() {
        return this.get('/v1/settings/models');
    }

    /**
     * 获取检索参数配置
     * @returns {Promise<object>}
     */
    async getRetrievalConfig(kbId) {
        if (kbId) return this.get(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/settings/retrieval`);
        return this.get('/v1/settings/retrieval');
    }

    /**
     * 获取分块参数配置
     * @returns {Promise<object>}
     */
    async getChunkingConfig(kbId) {
        if (kbId) return this.get(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/settings/chunking`);
        return this.get('/v1/settings/chunking');
    }

    /**
     * 更新模型配置
     * @param {object} params - 要更新的模型配置字段
     * @returns {Promise<object>}
     */
    async updateModelConfig(params) {
        return this.put('/v1/settings/models', params);
    }

    /**
     * 更新检索参数配置
     * @param {object} params - 要更新的检索参数
     * @returns {Promise<object>}
     */
    async updateRetrievalConfig(params, kbId) {
        if (kbId) return this.put(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/settings/retrieval`, params);
        return this.put('/v1/settings/retrieval', params);
    }

    /**
     * 更新分块参数配置
     * @param {object} params - 要更新的分块参数
     * @returns {Promise<object>}
     */
    async updateChunkingConfig(params, kbId) {
        if (kbId) return this.put(`/v1/knowledge-bases/${encodeURIComponent(kbId)}/settings/chunking`, params);
        return this.put('/v1/settings/chunking', params);
    }

    /**
     * 获取高级 RAG 配置
     * @returns {Promise<object>}
     */
    async getAdvancedRagConfig() {
        return this.get('/v1/settings/advanced-rag');
    }

    /**
     * 更新高级 RAG 配置
     * @param {object} params - 要更新的参数
     * @returns {Promise<object>}
     */
    async updateAdvancedRagConfig(params) {
        return this.put('/v1/settings/advanced-rag', params);
    }

    /**
     * 将当前配置持久化到文件
     * @returns {Promise<object>}
     */
    async persistSettings() {
        return this.post('/v1/settings/persist');
    }
}

// 创建全局 API 客户端实例
const apiClient = new RAGApiClient();
