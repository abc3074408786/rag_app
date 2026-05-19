/**
 * RAG 生产级服务器 - 主应用逻辑
 * 负责页面初始化、事件绑定、数据加载和页面交互
 */

// ==================== 应用主类 ====================
class RAGApp {
    constructor() {
        /** @type {string} 当前激活的页面 */
        this.currentPage = 'dashboard';

        /** @type {number|null} 监控页面自动刷新定时器 */
        this.healthCheckTimer = null;

        /** @type {boolean} 是否启用自动刷新 */
        this.autoRefresh = true;

        /** @type {number} 自动刷新间隔（毫秒） */
        this.refreshInterval = 30000;

        /** @type {number} 自动刷新倒计时 */
        this.refreshCountdown = 30;

        /** @type {number|null} 倒计时定时器 */
        this.countdownTimer = null;

        /** @type {Array} 本地存储的问答历史（用于前端缓存） */
        this.qaHistory = [];

        /** @type {number|null} 上传后的索引任务轮询定时器 */
        this.uploadIndexPollTimer = null;

        /** @type {string|null} 当前上传后需要轮询的任务 ID */
        this.pendingUploadIndexJobId = null;
    }

    _getRetrievalFlowHint(strategy) {
        switch (strategy) {
            case 'vector':
                return '内部链路：向量召回 → Rerank';
            case 'bm25':
                return '内部链路：BM25 召回 → Rerank';
            case 'exact':
                return '内部链路：精确匹配 → BM25 回退 → Rerank';
            case 'hybrid':
            default:
                return '内部链路：原问题 + 改写查询 → RRF 融合 → 父子补召回 → Rerank';
        }
    }

    _syncRetrievalFlowHints() {
        const kbStrategy = document.getElementById('kb-test-strategy');
        const kbHint = document.getElementById('kb-test-strategy-hint');
        if (kbStrategy && kbHint) {
            kbHint.textContent = this._getRetrievalFlowHint(kbStrategy.value);
        }

        const qaStrategy = document.getElementById('select-strategy');
        const qaHint = document.getElementById('qa-strategy-hint');
        if (qaStrategy && qaHint) {
            qaHint.textContent = this._getRetrievalFlowHint(qaStrategy.value);
        }
    }

    // ==================== 初始化 ====================

    /**
     * 应用初始化入口
     */
    init() {
        // 初始化组件
        Toast.init();
        Loading.init();
        Markdown.init();

        // 绑定事件
        this._bindEvents();

        // 加载保存的 API 配置到表单
        this._loadApiConfigToForm();

        // 更新侧边栏连接状态显示
        this._updateConnectionDisplay();

        // 初始化表格排序
        this._initTableSort();

        // 绑定设置表单事件
        this._bindSettingsForms();

        // 加载当前页面数据
        this._loadPageData(this.currentPage);

        window.addEventListener('beforeunload', () => this._stopUploadIndexPolling());
        document.addEventListener('visibilitychange', () => {
            if (document.hidden && this.currentPage !== 'knowledge') {
                this._stopUploadIndexPolling();
            }
        });

        console.log('[RAG Console] 应用初始化完成');
    }

    // ==================== 事件绑定 ====================

    /**
     * 绑定所有事件监听器
     */
    _bindEvents() {
        // ---------- 侧边栏导航 ----------
        document.querySelectorAll('.nav-item[data-page]').forEach(item => {
            item.addEventListener('click', (e) => {
                e.preventDefault();
                const page = item.dataset.page;
                this._navigateTo(page);
            });
        });

        // ---------- 侧边栏折叠 ----------
        const sidebarToggle = document.getElementById('sidebar-toggle');
        if (sidebarToggle) {
            sidebarToggle.addEventListener('click', () => this._toggleSidebar());
        }

        // ---------- 移动端菜单 ----------
        const mobileMenuToggle = document.getElementById('mobile-menu-toggle');
        if (mobileMenuToggle) {
            mobileMenuToggle.addEventListener('click', () => this._toggleMobileMenu());
        }

        // ---------- 顶部刷新按钮 ----------
        const btnRefresh = document.getElementById('btn-refresh');
        if (btnRefresh) {
            btnRefresh.addEventListener('click', () => this._loadPageData(this.currentPage));
        }

        // ---------- API 配置弹窗 ----------
        const btnApiConfig = document.getElementById('btn-api-config');
        if (btnApiConfig) {
            btnApiConfig.addEventListener('click', () => {
                // 同步当前配置到弹窗表单
                document.getElementById('modal-input-api-base-url').value = apiClient.baseUrl;
                document.getElementById('modal-input-api-key').value = apiClient.apiKey || '';
                Modal.open('modal-api-config');
            });
        }

        // 弹窗保存
        const modalSave = document.getElementById('modal-api-config-save');
        if (modalSave) {
            modalSave.addEventListener('click', () => this._saveApiConfigFromModal());
        }

        // 弹窗取消
        const modalCancel = document.getElementById('modal-api-config-cancel');
        if (modalCancel) {
            modalCancel.addEventListener('click', () => Modal.close('modal-api-config'));
        }

        const modalClose = document.getElementById('modal-api-config-close');
        if (modalClose) {
            modalClose.addEventListener('click', () => Modal.close('modal-api-config'));
        }

        const modalChunkClose = document.getElementById('modal-kb-chunk-detail-close');
        const modalChunkCloseBtn = document.getElementById('modal-kb-chunk-detail-close-btn');
        if (modalChunkClose) {
            modalChunkClose.addEventListener('click', () => Modal.close('modal-kb-chunk-detail'));
        }
        if (modalChunkCloseBtn) {
            modalChunkCloseBtn.addEventListener('click', () => Modal.close('modal-kb-chunk-detail'));
        }

        const kbStrategy = document.getElementById('kb-test-strategy');
        if (kbStrategy) {
            kbStrategy.addEventListener('change', () => this._syncRetrievalFlowHints());
        }
        const qaStrategy = document.getElementById('select-strategy');
        if (qaStrategy) {
            qaStrategy.addEventListener('change', () => this._syncRetrievalFlowHints());
        }
        this._syncRetrievalFlowHints();

        // ---------- 设置页面 API 配置表单 ----------
        const formApiConfig = document.getElementById('form-api-config');
        if (formApiConfig) {
            formApiConfig.addEventListener('submit', (e) => {
                e.preventDefault();
                this._saveApiConfigFromSettings();
            });
        }

        // API Key 可见性切换
        const btnToggleKey = document.getElementById('btn-toggle-key-visibility');
        if (btnToggleKey) {
            btnToggleKey.addEventListener('click', () => {
                const input = document.getElementById('input-api-key');
                input.type = input.type === 'password' ? 'text' : 'password';
            });
        }

        // 测试连接按钮
        const btnTestConn = document.getElementById('btn-test-connection');
        if (btnTestConn) {
            btnTestConn.addEventListener('click', () => this._testConnection());
        }

        // ---------- 知识库管理 ----------
        const btnRefreshTasks = document.getElementById('btn-refresh-tasks');
        if (btnRefreshTasks) {
            btnRefreshTasks.addEventListener('click', () => this._loadIndexTasks());
        }

        // 索引任务 tab 筛选
        document.querySelectorAll('#task-status-filter .tab-filter-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('#task-status-filter .tab-filter-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                this._applyTaskFilter();
            });
        });

        // ---------- 知识库列表 ----------
        const btnKbRefresh = document.getElementById('btn-knowledge-bases-refresh');
        if (btnKbRefresh) {
            btnKbRefresh.addEventListener('click', () => this._loadKnowledgeBasesGrid());
        }
        const btnKbCreate = document.getElementById('btn-knowledge-base-create');
        if (btnKbCreate) {
            btnKbCreate.addEventListener('click', () => this._openCreateKbModal());
        }
        const modalKbCreateClose = document.getElementById('modal-kb-create-close');
        const modalKbCreateCancel = document.getElementById('modal-kb-create-cancel');
        if (modalKbCreateClose) modalKbCreateClose.addEventListener('click', () => Modal.close('modal-kb-create'));
        if (modalKbCreateCancel) modalKbCreateCancel.addEventListener('click', () => Modal.close('modal-kb-create'));
        // 向导按钮
        const btnWizardNext = document.getElementById('btn-kb-wizard-next');
        const btnWizardPrev = document.getElementById('btn-kb-wizard-prev');
        if (btnWizardNext) btnWizardNext.addEventListener('click', () => this._kbWizardNext());
        if (btnWizardPrev) btnWizardPrev.addEventListener('click', () => this._kbWizardPrev());

        // 创建知识库弹窗（索引弹窗）
        const modalKbIndexClose = document.getElementById('modal-kb-index-close');
        const modalKbIndexCancel = document.getElementById('modal-kb-index-cancel');
        if (modalKbIndexClose) modalKbIndexClose.addEventListener('click', () => Modal.close('modal-kb-index'));
        if (modalKbIndexCancel) modalKbIndexCancel.addEventListener('click', () => Modal.close('modal-kb-index'));
        const modalKbIndexRun = document.getElementById('modal-kb-index-run');
        if (modalKbIndexRun) {
            modalKbIndexRun.addEventListener('click', () => this._runKbIndexJob());
        }

        // ---------- 知识库详情视图 ----------
        const btnKbBack = document.getElementById('btn-kb-back');
        if (btnKbBack) btnKbBack.addEventListener('click', () => this._closeKbDetail());

        // 详情页 Tab 切换（限定在详情视图作用域内，避免同名类互相影响）
        const kbDetailView = document.getElementById('kb-detail-view');
        if (kbDetailView) {
            document.querySelectorAll('.kb-tab').forEach(tab => {
                tab.addEventListener('click', () => {
                    document.querySelectorAll('.kb-tab').forEach(t => t.classList.remove('active'));
                    tab.classList.add('active');
                    document.querySelectorAll('.kb-tab-pane').forEach(p => p.classList.remove('active'));
                    const pane = document.getElementById('kb-tab-' + tab.dataset.tab);
                    if (pane) pane.classList.add('active');
                });
            });
        }

        // 详情页顶部操作按钮
        const btnKbDetailIndex = document.getElementById('btn-kb-detail-index');
        if (btnKbDetailIndex) {
            btnKbDetailIndex.addEventListener('click', () => {
                if (this._currentKbId) this._openKbIndexModal(this._encodeActionValue(this._currentKbId));
            });
        }
        const btnKbDetailDelete = document.getElementById('btn-kb-detail-delete');
        if (btnKbDetailDelete) {
            btnKbDetailDelete.addEventListener('click', () => {
                if (this._currentKbId) this._deleteKnowledgeBase(this._encodeActionValue(this._currentKbId));
            });
        }

        // 文档列表刷新和过滤
        const btnKbDocRefresh = document.getElementById('btn-kb-doc-refresh');
        if (btnKbDocRefresh) btnKbDocRefresh.addEventListener('click', () => this._loadKbDocuments());
        const kbDocFilterSource = document.getElementById('kb-doc-filter-source');
        if (kbDocFilterSource) {
            kbDocFilterSource.addEventListener('keyup', Utils.debounce(() => this._loadKbDocuments(), 500));
        }

        // 设置表单 - 基本信息
        const formKbSettings = document.getElementById('form-kb-settings');
        if (formKbSettings) {
            formKbSettings.addEventListener('submit', (e) => { e.preventDefault(); this._saveKbSettings(); });
        }
        // 设置表单 - 分块参数
        const formKbChunking = document.getElementById('form-kb-chunking');
        if (formKbChunking) {
            formKbChunking.addEventListener('submit', async (e) => {
                e.preventDefault();
                if (!this._currentKbId) return;
                try {
                    const params = this._collectForm('form-kb-chunking');
                    await apiClient.updateChunkingConfig(params, this._currentKbId);
                    Toast.success('分块参数已保存');
                } catch (error) {
                    Toast.error('保存分块参数失败: ' + error.message);
                }
            });
        }
        // 设置表单 - 检索参数
        const formKbRetrieval = document.getElementById('form-kb-retrieval');
        if (formKbRetrieval) {
            formKbRetrieval.addEventListener('submit', async (e) => {
                e.preventDefault();
                if (!this._currentKbId) return;
                try {
                    const params = this._collectForm('form-kb-retrieval');
                    await apiClient.updateRetrievalConfig(params, this._currentKbId);
                    Toast.success('检索参数已保存');
                } catch (error) {
                    Toast.error('保存检索参数失败: ' + error.message);
                }
            });
        }

        // 设置表单 - API Key 绑定
        const formKbApiKeys = document.getElementById('form-kb-api-keys');
        if (formKbApiKeys) {
            formKbApiKeys.addEventListener('submit', async (e) => {
                e.preventDefault();
                if (!this._currentKbId) return;
                try {
                    const raw = document.getElementById('kb-setting-api-keys')?.value || '';
                    const keys = raw.split('\n').map(s => s.trim()).filter(Boolean);
                    await apiClient.updateKbApiKeys(this._currentKbId, keys);
                    Toast.success('权限设置已保存');
                } catch (error) {
                    Toast.error('保存权限设置失败: ' + error.message);
                }
            });
        }
        // 设置表单 - 高级选项 (dedup)
        const formKbAdvanced = document.getElementById('form-kb-advanced');
        if (formKbAdvanced) {
            formKbAdvanced.addEventListener('submit', async (e) => {
                e.preventDefault();
                if (!this._currentKbId) return;
                try {
                    const dedup = document.getElementById('kb-setting-dedup')?.checked || false;
                    await apiClient.updateKnowledgeBase(this._currentKbId, { dedup_enabled: dedup });
                    Toast.success('高级选项已保存');
                } catch (error) {
                    Toast.error('保存失败: ' + error.message);
                }
            });
        }

        // ---------- 文件上传 ----------
        this._bindUploadEvents();

        // ---------- 智能问答 ----------
        const formQA = document.getElementById('form-qa');
        if (formQA) {
            formQA.addEventListener('submit', (e) => {
                e.preventDefault();
                this._submitQuestion();
            });
        }

        const btnToggleContext = document.getElementById('btn-toggle-context');
        if (btnToggleContext) {
            btnToggleContext.addEventListener('click', () => this._toggleAllContext());
        }

        // ---------- 监控页面 ----------
        const btnToggleAutoRefresh = document.getElementById('btn-toggle-auto-refresh');
        if (btnToggleAutoRefresh) {
            btnToggleAutoRefresh.addEventListener('click', () => this._toggleAutoRefresh());
        }

        const btnRefreshLogs = document.getElementById('btn-refresh-logs');
        if (btnRefreshLogs) {
            btnRefreshLogs.addEventListener('click', () => this._loadAuditLogs());
        }

        // ---------- 任务详情弹窗 ----------
        const modalTaskClose = document.getElementById('modal-task-detail-close');
        if (modalTaskClose) {
            modalTaskClose.addEventListener('click', () => Modal.close('modal-task-detail'));
        }
        const modalTaskCloseBtn = document.getElementById('modal-task-detail-close-btn');
        if (modalTaskCloseBtn) {
            modalTaskCloseBtn.addEventListener('click', () => Modal.close('modal-task-detail'));
        }

        // ---------- 卡片内导航链接 ----------
        document.querySelectorAll('[data-navigate]').forEach(link => {
            link.addEventListener('click', (e) => {
                e.preventDefault();
                this._navigateTo(link.dataset.navigate);
            });
        });
    }

    // ==================== 导航 ====================

    /**
     * 导航到指定页面
     * @param {string} page - 页面名称
     */
    _navigateTo(page) {
        // 停止监控页面的自动刷新（如果离开监控页面）
        if (this.currentPage === 'monitoring') {
            this._stopAutoRefresh();
        }
        if (this.currentPage === 'knowledge' && page !== 'knowledge') {
            this._stopUploadIndexPolling();
        }

        this.currentPage = page;

        // 更新侧边栏激活状态
        document.querySelectorAll('.nav-item').forEach(item => {
            item.classList.toggle('active', item.dataset.page === page);
        });

        // 切换页面显示
        document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
        const targetPage = document.getElementById(`page-${page}`);
        if (targetPage) {
            targetPage.classList.add('active');
        }

        // 更新页面标题
        const titleMap = {
            dashboard: '仪表盘',
            knowledge: '知识库管理',
            qa: '智能问答',
            monitoring: '系统监控',
            settings: '系统设置',
        };
        const pageTitle = document.getElementById('page-title');
        if (pageTitle) {
            pageTitle.textContent = titleMap[page] || page;
        }

        // 加载页面数据
        this._loadPageData(page);

        // 关闭移动端菜单
        this._closeMobileMenu();
    }

    // ==================== 侧边栏 ====================

    /**
     * 切换侧边栏折叠状态
     */
    _toggleSidebar() {
        const sidebar = document.getElementById('sidebar');
        sidebar.classList.toggle('collapsed');
    }

    /**
     * 切换移动端菜单
     */
    _toggleMobileMenu() {
        const sidebar = document.getElementById('sidebar');
        sidebar.classList.toggle('mobile-open');
    }

    /**
     * 关闭移动端菜单
     */
    _closeMobileMenu() {
        const sidebar = document.getElementById('sidebar');
        sidebar.classList.remove('mobile-open');
    }

    // ==================== API 配置 ====================

    /**
     * 加载 API 配置到设置页面表单
     */
    _loadApiConfigToForm() {
        const urlInput = document.getElementById('input-api-base-url');
        const keyInput = document.getElementById('input-api-key');
        if (urlInput) urlInput.value = apiClient.baseUrl;
        if (keyInput) keyInput.value = apiClient.apiKey || '';
    }

    /**
     * 从弹窗保存 API 配置
     */
    _saveApiConfigFromModal() {
        const url = document.getElementById('modal-input-api-base-url').value.trim();
        const key = document.getElementById('modal-input-api-key').value.trim();

        if (!url) {
            Toast.warning('请输入 API 基础 URL');
            return;
        }

        apiClient.saveConfig(url, key);
        this._loadApiConfigToForm();
        this._updateConnectionDisplay();
        Modal.close('modal-api-config');
        Toast.success('API 配置已保存');

        // 重新加载当前页面数据
        this._loadPageData(this.currentPage);
    }

    /**
     * 从设置页面保存 API 配置
     */
    _saveApiConfigFromSettings() {
        const url = document.getElementById('input-api-base-url').value.trim();
        const key = document.getElementById('input-api-key').value.trim();

        if (!url) {
            Toast.warning('请输入 API 基础 URL');
            return;
        }

        apiClient.saveConfig(url, key);
        this._updateConnectionDisplay();
        Toast.success('API 配置已保存');

        // 重新加载设置页面数据
        this._loadSettingsData();
    }

    /**
     * 测试 API 连接
     */
    async _testConnection() {
        try {
            Toast.info('正在测试连接...');
            const result = await apiClient.healthCheck();
            Toast.success(`连接成功! 服务状态: ${result.status || 'OK'}`);
        } catch (error) {
            Toast.error(`连接失败: ${error.message}`);
        }
    }

    /**
     * 更新连接状态显示
     */
    _updateConnectionDisplay() {
        const display = document.getElementById('api-url-display');
        const statusDot = document.getElementById('connection-status');
        if (display) {
            try {
                const url = new URL(apiClient.baseUrl);
                display.textContent = `${url.hostname}:${url.port || '80'}`;
            } catch (e) {
                display.textContent = apiClient.baseUrl;
            }
        }
    }

    // ==================== 表格排序初始化 ====================

    /**
     * 初始化所有可排序表格
     */
    _initTableSort() {
        const tables = document.querySelectorAll('table.sortable');
        tables.forEach(table => TableSort.init(table));
    }

    // ==================== 页面数据加载 ====================

    /**
     * 根据当前页面加载对应数据
     * @param {string} page - 页面名称
     */
    _loadPageData(page) {
        switch (page) {
            case 'dashboard':
                this._loadDashboardData();
                break;
            case 'knowledge':
                this._loadKnowledgeData();
                break;
            case 'monitoring':
                this._loadMonitoringData();
                this._startAutoRefresh();
                break;
            case 'settings':
                this._loadSettingsData();
                break;
            case 'qa':
                this._loadQAKnowledgeSelectors();
                break;
        }
    }

    // ==================== 仪表盘 ====================

    /**
     * 加载仪表盘数据
     */
    async _loadDashboardData() {
        // 并行加载所有数据
        const promises = [
            this._loadDashboardSystemStatus(),
            this._loadDashboardIndexStats(),
            this._loadDashboardRecentTasks(),
            this._loadDashboardRecentQA(),
        ];
        await Promise.allSettled(promises);
    }

    /**
     * 加载系统状态
     */
    async _loadDashboardSystemStatus() {
        const apiStatus = document.getElementById('dash-api-status');
        const workerStatus = document.getElementById('dash-worker-status');
        const dbStatus = document.getElementById('dash-db-status');
        const apiDetail = document.getElementById('dash-api-detail');
        const workerDetail = document.getElementById('dash-worker-detail');
        const dbDetail = document.getElementById('dash-db-detail');

        // 设置检测中状态
        StatusIndicator.update(apiStatus, 'checking');
        StatusIndicator.update(workerStatus, 'checking');
        StatusIndicator.update(dbStatus, 'checking');

        try {
            const data = await apiClient.getSystemStatus();

            // API 状态（/health 返回 {status: 'ok', time: ...}）
            const apiOnline = data.status === 'ok' || data.api_status === 'online' || data.api_status === 'healthy';
            StatusIndicator.update(apiStatus, apiOnline ? 'online' : 'offline');
            if (apiDetail) {
                apiDetail.textContent = apiOnline
                    ? `运行中 (v${data.version || '--'})`
                    : '服务不可用';
            }

            // Worker 状态
            const workerOnline = data.worker_status === 'online' || data.worker_status === 'running';
            StatusIndicator.update(workerStatus, workerOnline ? 'online' : 'offline');
            if (workerDetail) {
                workerDetail.textContent = data.worker_detail || (
                    workerOnline
                        ? `活跃 Worker: ${data.active_workers ?? '--'}`
                        : 'Worker 未运行'
                );
            }

            // 数据库状态
            const dbOnline = data.db_status === 'online' || data.db_status === 'connected';
            StatusIndicator.update(dbStatus, dbOnline ? 'online' : 'offline');
            if (dbDetail) {
                dbDetail.textContent = data.db_detail || (
                    dbOnline
                        ? 'PostgreSQL 已连接'
                        : '数据库连接失败'
                );
            }

            // 更新侧边栏连接状态
            const connDot = document.getElementById('connection-status');
            if (connDot) {
                connDot.className = `status-dot ${apiOnline ? 'online' : 'offline'}`;
            }
        } catch (error) {
            StatusIndicator.update(apiStatus, 'offline');
            if (apiDetail) apiDetail.textContent = '无法连接';
            StatusIndicator.update(workerStatus, 'offline');
            if (workerDetail) workerDetail.textContent = '无法检测';
            StatusIndicator.update(dbStatus, 'offline');
            if (dbDetail) dbDetail.textContent = '无法检测';

            const connDot = document.getElementById('connection-status');
            if (connDot) connDot.className = 'status-dot offline';
        }
    }

    /**
     * 加载索引统计
     */
    async _loadDashboardIndexStats() {
        const statDocs = document.getElementById('stat-docs');
        const statChunks = document.getElementById('stat-chunks');
        const statVersion = document.getElementById('stat-version');

        try {
            const data = await apiClient.getIndexStats();
            if (statDocs) statDocs.textContent = Utils.formatNumber(data.total_documents ?? data.doc_count ?? '--');
            if (statChunks) statChunks.textContent = Utils.formatNumber(data.total_chunks ?? data.chunk_count ?? '--');
            if (statVersion) statVersion.textContent = data.index_version ?? data.version ?? '--';
        } catch (error) {
            if (statDocs) statDocs.textContent = '--';
            if (statChunks) statChunks.textContent = '--';
            if (statVersion) statVersion.textContent = '--';
        }
    }

    /**
     * 加载最近索引任务
     */
    async _loadDashboardRecentTasks() {
        const tbody = document.querySelector('#dash-recent-tasks tbody');
        if (!tbody) return;

        try {
            const data = await apiClient.getIndexTasks({ limit: 5 });
            const tasks = data.tasks || data.items || data || [];

            if (tasks.length === 0) {
                tbody.innerHTML = '<tr><td colspan="3" class="text-muted text-center">暂无任务</td></tr>';
                return;
            }

            tbody.innerHTML = tasks.map(task => `
                <tr>
                    <td title="${Utils.escapeHtml(task.job_id || task.id || '--')}">${Utils.shortId(task.job_id || task.id)}</td>
                    <td>${Badge.fromStatus(task.status)}</td>
                    <td class="text-muted">${Utils.formatTime(task.submitted_at || task.created_at)}</td>
                </tr>
            `).join('');
        } catch (error) {
            tbody.innerHTML = `<tr><td colspan="3" class="text-muted text-center">加载失败: ${Utils.escapeHtml(error.message)}</td></tr>`;
        }
    }

    /**
     * 加载最近问答记录
     */
    async _loadDashboardRecentQA() {
        const tbody = document.querySelector('#dash-recent-qa tbody');
        if (!tbody) return;

        try {
            const data = await apiClient.getQAHistory({ limit: 5 });
            const records = data.history || data.items || data || [];

            if (records.length === 0) {
                tbody.innerHTML = '<tr><td colspan="2" class="text-muted text-center">暂无记录</td></tr>';
                return;
            }

            tbody.innerHTML = records.map(record => `
                <tr>
                    <td title="${Utils.escapeHtml(record.question || '--')}">${Utils.truncate(record.question, 40)}</td>
                    <td class="text-muted">${Utils.formatTime(record.created_at || record.timestamp)}</td>
                </tr>
            `).join('');
        } catch (error) {
            tbody.innerHTML = '<tr><td colspan="2" class="text-muted text-center">加载失败</td></tr>';
        }
    }

    // ==================== 知识库管理 ====================

    /**
     * 加载知识库管理页面数据
     */
    async _loadKnowledgeData() {
        // 每次进入知识库管理页时回到列表视图
        const listView = document.getElementById('kb-list-view');
        const detailView = document.getElementById('kb-detail-view');
        if (listView) listView.classList.remove('hidden');
        if (detailView) detailView.classList.add('hidden');
        this._currentKbId = null;

        await Promise.allSettled([
            this._loadKnowledgeBasesGrid(),
            this._loadIndexTasks(),
        ]);
    }

    // ==================== 知识库卡片网格 ====================

    /** 颜色池（按 index 循环取） */
    _kbColorPool = ['bg-blue','bg-green','bg-purple','bg-orange','bg-pink','bg-teal'];

    /**
     * 加载知识库卡片网格
     */
    async _loadKnowledgeBasesGrid() {
        const grid = document.getElementById('kb-card-grid');
        if (!grid) return;

        grid.innerHTML = '<div class="kb-card-placeholder"><div class="spinner"></div><span>加载知识库列表...</span></div>';

        try {
            const list = await apiClient.listKnowledgeBases();
            this._kbList = list || [];

            let html = '';
            if (this._kbList.length === 0) {
                html = '';
            }
            this._kbList.forEach((kb, idx) => {
                const color = this._kbColorPool[idx % this._kbColorPool.length];
                const initial = (kb.name || kb.id || '?')[0].toUpperCase();
                const enc = this._encodeActionValue(kb.id || '');
                html += `
                <div class="kb-card" onclick="app._openKbDetail('${enc}')">
                    <div class="kb-card-head">
                        <div class="kb-card-icon ${color}">${Utils.escapeHtml(initial)}</div>
                        <div style="min-width:0;flex:1;">
                            <div class="kb-card-title">${Utils.escapeHtml(kb.name || kb.id)}</div>
                        </div>
                        ${Badge.fromStatus(kb.status || 'unknown')}
                    </div>
                    <div class="kb-card-desc">${Utils.escapeHtml(kb.description || '暂无描述')}</div>
                    <div class="kb-card-footer">
                        <span class="kb-card-stat">
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
                            ${Utils.formatNumber(kb.doc_count)} 文档
                        </span>
                        <span class="kb-card-stat">
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M9 21V9"/></svg>
                            ${Utils.formatNumber(kb.chunk_count)} 分块
                        </span>
                    </div>
                </div>`;
            });

            // 末尾追加"创建知识库"占位卡片
            html += `
            <div class="kb-card kb-card-create" onclick="app._openCreateKbModal()">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                    <line x1="12" y1="5" x2="12" y2="19"/>
                    <line x1="5" y1="12" x2="19" y2="12"/>
                </svg>
                <span style="font-size:0.85rem;">创建知识库</span>
            </div>`;

            grid.innerHTML = html;
        } catch (error) {
            grid.innerHTML = `<div class="kb-card-placeholder"><span>加载失败: ${Utils.escapeHtml(error.message)}</span></div>`;
        }
    }

    // ==================== 知识库详情视图 ====================

    /** 当前查看的知识库 ID */
    _currentKbId = null;
    _currentKbDocOffset = 0;

    /**
     * 打开知识库详情视图（替换列表视图）
     */
    async _openKbDetail(encodedId) {
        const kbId = decodeURIComponent(encodedId);
        this._currentKbId = kbId;
        this._currentKbDocOffset = 0;

        // 切换视图
        document.getElementById('kb-list-view').classList.add('hidden');
        document.getElementById('kb-detail-view').classList.remove('hidden');

        // 重置 tab 到文档列表（限定在详情视图作用域内）
        const kbDetailView = document.getElementById('kb-detail-view');
        if (kbDetailView) {
            kbDetailView.querySelectorAll('.kb-tab').forEach(t => t.classList.remove('active'));
            const documentsTab = kbDetailView.querySelector('.kb-tab[data-tab="documents"]');
            if (documentsTab) documentsTab.classList.add('active');
            kbDetailView.querySelectorAll('.kb-tab-pane').forEach(p => p.classList.remove('active'));
            const documentsPane = kbDetailView.querySelector('#kb-tab-documents');
            if (documentsPane) documentsPane.classList.add('active');
        }

        // 加载数据
        await this._loadKbDetailData(kbId);
    }

    /**
     * 返回知识库列表视图
     */
    _closeKbDetail() {
        this._currentKbId = null;
        document.getElementById('kb-detail-view').classList.add('hidden');
        document.getElementById('kb-list-view').classList.remove('hidden');
        // 刷新卡片（可能有变化）
        this._loadKnowledgeBasesGrid();
    }

    /**
     * 加载知识库详情数据（元信息 + 统计 + 文档列表）
     */
    async _loadKbDetailData(kbId) {
        // 先设占位
        document.getElementById('kb-detail-name').textContent = '加载中...';
        document.getElementById('kb-detail-id').textContent = kbId;
        document.getElementById('kb-detail-status').innerHTML = '';

        try {
            const [kb, stats] = await Promise.all([
                apiClient.getKnowledgeBase(kbId),
                apiClient.getKbStats(kbId),
            ]);

            document.getElementById('kb-detail-name').textContent = kb.name || kbId;
            document.getElementById('kb-detail-id').textContent = kbId;
            document.getElementById('kb-detail-status').innerHTML = Badge.fromStatus(kb.status || 'unknown');

            const statSources = document.getElementById('kb-stat-sources');
            const statChunks = document.getElementById('kb-stat-chunks');
            if (statSources) statSources.textContent = Utils.formatNumber(stats.book_count ?? 0);
            if (statChunks) statChunks.textContent = Utils.formatNumber(stats.total_chunks ?? kb.chunk_count ?? 0);
            const statCollection = document.getElementById('kb-stat-collection');
            const statUpdated = document.getElementById('kb-stat-updated');
            if (statCollection) statCollection.textContent = kb.collection || '--';
            if (statUpdated) statUpdated.textContent = Utils.formatTime(kb.updated_at) || '--';

            // 填充设置表单
            const nameInput = document.getElementById('kb-setting-name');
            const descInput = document.getElementById('kb-setting-description');
            const srcInput = document.getElementById('kb-setting-source-dir');
            if (nameInput) nameInput.value = kb.name || '';
            if (descInput) descInput.value = kb.description || '';
            if (srcInput) srcInput.value = kb.source_dir || '';

            // 填充 API Key 绑定
            const apiKeysEl = document.getElementById('kb-setting-api-keys');
            if (apiKeysEl) apiKeysEl.value = (kb.allowed_api_keys || []).join('\n');
            // 填充去重开关
            const dedupEl = document.getElementById('kb-setting-dedup');
            if (dedupEl) dedupEl.checked = !!kb.dedup_enabled;

            // 加载文档列表 + 设置表单
            await Promise.allSettled([
                this._loadKbDocuments(kbId),
                this._loadKbRetrievalConfig(kbId),
                this._loadKbChunkingConfig(kbId),
            ]);
        } catch (error) {
            document.getElementById('kb-detail-name').textContent = '加载失败';
            Toast.error(`加载知识库详情失败: ${error.message}`);
        }
    }

    /**
     * 加载知识库文档列表
     */
    async _loadKbDocuments(kbId, offset = 0) {
        kbId = kbId || this._currentKbId;
        if (!kbId) return;
        this._currentKbDocOffset = offset;

        const container = document.getElementById('kb-doc-list');
        const pagination = document.getElementById('kb-doc-pagination');
        const sourceFilter = document.getElementById('kb-doc-filter-source')?.value?.trim() || null;
        if (!container) return;

        container.innerHTML = '<p class="text-muted text-center" style="padding:30px 0;">加载中...</p>';

        try {
            const stats = await apiClient.getKbStats(kbId);
            const docs = stats.books || [];
            const filteredDocs = sourceFilter
                ? docs.filter(d => String(d.book_name || '').toLowerCase().includes(sourceFilter.toLowerCase()))
                : docs;

            if (filteredDocs.length === 0) {
                container.innerHTML = '<p class="text-muted text-center" style="padding:40px 0;">暂无书籍数据，请先建立索引。</p>';
                if (pagination) pagination.innerHTML = '';
                return;
            }

            this._kbBookChunkState = {};
            container.innerHTML = filteredDocs.map((d, i) => `
                <div class="kb-doc-book" id="kb-doc-book-${i}">
                    <div class="kb-doc-row kb-doc-row-clickable" onclick="app._toggleKbBookChunks('${this._encodeActionValue(d.book_name || '')}', ${i}, ${Number(d.chunk_count ?? 0)})">
                        <span class="kb-doc-row-num">${i + 1}</span>
                        <div class="kb-doc-row-body">
                            <div class="kb-doc-row-source" title="${Utils.escapeHtml(d.book_name || '')}">${Utils.escapeHtml(d.book_name || '未知书籍')}</div>
                            <div class="kb-doc-row-count">分块数量：${Utils.formatNumber(d.chunk_count ?? 0)}</div>
                        </div>
                        <span class="kb-doc-row-toggle" id="kb-doc-toggle-${i}">展开</span>
                    </div>
                    <div class="kb-doc-chunks hidden" id="kb-doc-chunks-${i}"></div>
                </div>
            `).join('');

            if (pagination) {
                pagination.innerHTML = `<span class="text-muted text-sm">共 ${Utils.formatNumber(filteredDocs.length)} 本书，${Utils.formatNumber(stats.total_chunks ?? 0)} 个分块</span>`;
            }
        } catch (error) {
            container.innerHTML = `<p class="text-muted text-center" style="padding:30px 0;">加载失败: ${Utils.escapeHtml(error.message)}</p>`;
        }
    }

    /**
     * 展开/收起单本书的分块列表。
     */
    async _toggleKbBookChunks(encodedBook, rowIndex, totalChunks = 0) {
        const book = decodeURIComponent(encodedBook);
        const chunksEl = document.getElementById(`kb-doc-chunks-${rowIndex}`);
        const toggleEl = document.getElementById(`kb-doc-toggle-${rowIndex}`);
        if (!chunksEl || !this._currentKbId) return;

        if (!chunksEl.classList.contains('hidden')) {
            chunksEl.classList.add('hidden');
            if (toggleEl) toggleEl.textContent = '展开';
            return;
        }

        chunksEl.classList.remove('hidden');
        if (toggleEl) toggleEl.textContent = '收起';
        this._kbBookChunkState = this._kbBookChunkState || {};
        this._kbBookChunkState[rowIndex] = {
            book,
            totalChunks: Number(totalChunks) || 0,
        };

        if (chunksEl.dataset.loaded === '1') return;
        await this._loadKbBookChunks(book, rowIndex, 0, false, totalChunks);
    }

    /**
     * 加载单本书的分块列表。
     */
    async _loadKbBookChunks(book, rowIndex, offset = 0, append = false, totalChunks = 0) {
        const chunksEl = document.getElementById(`kb-doc-chunks-${rowIndex}`);
        if (!chunksEl || !this._currentKbId) return;

        if (!append) {
            chunksEl.innerHTML = '<p class="text-muted text-center" style="padding:16px 0;">加载分块中...</p>';
        }

        try {
            const limit = 5;
            const data = await apiClient.listKbDocuments(this._currentKbId, { limit, offset, book });
            const chunks = data.documents || [];
            const bookName = book || '未知书籍';
            this._kbChunkData = this._kbChunkData || {};

            const html = chunks.map((chunk, i) => {
                const meta = chunk.metadata || {};
                const chunkIndex = meta.chunk_index ?? (offset + i);
                const chunkName = meta.chunk_title || meta.section || meta.chapter || `分块 ${Number(chunkIndex) + 1}`;
                const dataKey = `${rowIndex}-${offset + i}`;
                this._kbChunkData[dataKey] = {
                    book_name: bookName,
                    chunk_name: chunkName,
                    doc_type: meta.doc_type || '',
                    chunk_type: meta.chunk_type || '',
                    chapter: meta.chapter || '',
                    section: meta.section || '',
                    chunk_char_count: meta.chunk_char_count ?? '',
                    id: chunk.id || '',
                    source: chunk.source || '',
                    snippet: chunk.snippet || '',
                    metadata: meta,
                };
                return `
                    <div class="kb-doc-chunk-row kb-doc-chunk-clickable" onclick="app._toggleKbChunkData('${dataKey}')">
                        <span class="kb-doc-chunk-name" title="${Utils.escapeHtml(chunk.id || '')}">
                            ${Utils.escapeHtml(bookName)} - ${Utils.escapeHtml(chunkName)}
                        </span>
                    </div>
                `;
            }).join('');

            const nextOffset = offset + chunks.length;
            const hasMore = totalChunks > nextOffset;
            const moreHtml = hasMore
                ? `<button class="btn btn-sm btn-outline kb-doc-load-more" onclick="app._loadMoreKbBookChunks(event, ${rowIndex}, ${nextOffset})">加载更多</button>`
                : '';

            if (append) {
                const oldMore = chunksEl.querySelector('.kb-doc-load-more');
                if (oldMore) oldMore.remove();
                chunksEl.insertAdjacentHTML('beforeend', html + moreHtml);
            } else {
                chunksEl.innerHTML = html || '<p class="text-muted text-center" style="padding:16px 0;">暂无分块</p>';
                if (moreHtml) chunksEl.insertAdjacentHTML('beforeend', moreHtml);
                chunksEl.dataset.loaded = '1';
            }
        } catch (error) {
            chunksEl.innerHTML = `<p class="text-muted text-center" style="padding:16px 0;">加载分块失败: ${Utils.escapeHtml(error.message)}</p>`;
        }
    }

    /**
     * 继续加载单本书的后续分块。
     */
    async _loadMoreKbBookChunks(event, rowIndex, nextOffset) {
        if (event) event.stopPropagation();
        const state = this._kbBookChunkState?.[rowIndex];
        if (!state) return;

        const button = event?.currentTarget;
        if (button) {
            button.disabled = true;
            button.textContent = '加载中...';
        }

        await this._loadKbBookChunks(
            state.book,
            rowIndex,
            nextOffset,
            true,
            state.totalChunks,
        );
    }

    /**
     * 在对话框中显示单个分块的结构化数据。
     */
    _toggleKbChunkData(dataKey) {
        const data = this._kbChunkData?.[dataKey];
        if (!data) return;

        const titleEl = document.getElementById('modal-kb-chunk-detail-title');
        const subtitleEl = document.getElementById('modal-kb-chunk-detail-subtitle');
        const contentEl = document.getElementById('modal-kb-chunk-detail-json');
        if (!contentEl) return;

        if (titleEl) titleEl.textContent = data.chunk_name || '分块详情';
        if (subtitleEl) {
            subtitleEl.textContent = `${data.book_name || '未知书籍'}${data.source ? ` · ${data.source}` : ''}`;
        }
        contentEl.textContent = JSON.stringify(data, null, 2);
        Modal.open('modal-kb-chunk-detail');
    }

    /**
     * 从来源路径中取书名。
     */
    _getBookNameFromSource(source) {
        const parts = String(source || '').split(/[\\/]/);
        return parts[parts.length - 1] || source || '未知书籍';
    }

    _buildRetrievalMetaLine(item) {
        const parts = [];
        if (item.stage) parts.push(`<span class="kb-meta-pill kb-meta-pill-stage">${Utils.escapeHtml(item.stage)}</span>`);
        if (item.page && item.page !== 'na') parts.push(`<span class="kb-meta-pill">${Utils.escapeHtml(`页 ${item.page}`)}</span>`);
        if (item.chunkTitle) parts.push(`<span class="kb-meta-pill">${Utils.escapeHtml(item.chunkTitle)}</span>`);
        if (item.parentChunkTitle && item.parentChunkTitle !== item.chunkTitle) {
            parts.push(`<span class="kb-meta-pill kb-meta-pill-muted">${Utils.escapeHtml(item.parentChunkTitle)}</span>`);
        }
        if (item.parentChunkId) parts.push(`<span class="kb-meta-pill kb-meta-pill-muted">${Utils.escapeHtml(item.parentChunkId)}</span>`);
        return parts.join('');
    }

    /**
     * 保存知识库设置
     */
    async _saveKbSettings() {
        const kbId = this._currentKbId;
        if (!kbId) return;
        const name = document.getElementById('kb-setting-name')?.value?.trim();
        const description = document.getElementById('kb-setting-description')?.value?.trim();
        const source_dir = document.getElementById('kb-setting-source-dir')?.value?.trim();

        if (!name) { Toast.warning('显示名称不能为空'); return; }

        try {
            await apiClient.updateKnowledgeBase(kbId, { name, description, source_dir });
            Toast.success('设置已保存');
            await this._loadKbDetailData(kbId);
        } catch (error) {
            Toast.error(`保存失败: ${error.message}`);
        }
    }

    // 兼容旧方法名：供表格中 onclick 调用
    async _loadKnowledgeBasesTable() { return this._loadKnowledgeBasesGrid(); }

    // ==================== 向导式创建知识库 ====================

    _kbWizardStep = 1;

    _openCreateKbModal() {
        // 重置表单
        ['input-kb-id', 'input-kb-name', 'input-kb-source-dir'].forEach(id => {
            const el = document.getElementById(id); if (el) el.value = '';
        });
        const descEl = document.getElementById('input-kb-description');
        if (descEl) descEl.value = '';
        const autoIdx = document.getElementById('kb-wizard-auto-index');
        if (autoIdx) autoIdx.checked = false;
        const tmplEl = document.getElementById('input-kb-template');
        if (tmplEl) tmplEl.value = '';
        const dedupEl = document.getElementById('input-kb-dedup');
        if (dedupEl) dedupEl.checked = false;

        // 重置到第 1 步
        this._kbWizardStep = 1;
        this._updateKbWizardUI();
        Modal.open('modal-kb-create');
        const idInput = document.getElementById('input-kb-id');
        if (idInput) setTimeout(() => idInput.focus(), 100);
    }

    _updateKbWizardUI() {
        const step = this._kbWizardStep;
        // 步骤指示器
        document.querySelectorAll('#kb-wizard-steps .wizard-step').forEach(el => {
            const s = parseInt(el.dataset.step);
            el.classList.remove('active', 'done');
            if (s === step) el.classList.add('active');
            else if (s < step) el.classList.add('done');
        });
        // 内容面板
        for (let i = 1; i <= 3; i++) {
            const pane = document.getElementById(`kb-wizard-step-${i}`);
            if (pane) pane.classList.toggle('active', i === step);
        }
        // 按钮
        const prevBtn = document.getElementById('btn-kb-wizard-prev');
        const nextBtn = document.getElementById('btn-kb-wizard-next');
        if (prevBtn) prevBtn.style.display = step > 1 ? '' : 'none';
        if (nextBtn) nextBtn.textContent = step === 3 ? '创建' : '下一步';
    }

    _kbWizardNext() {
        const step = this._kbWizardStep;
        if (step === 1) {
            // 验证必填
            const id = document.getElementById('input-kb-id')?.value.trim();
            const name = document.getElementById('input-kb-name')?.value.trim();
            if (!id || !name) { Toast.warning('请填写知识库 ID 与显示名称'); return; }
            if (!/^[a-zA-Z0-9_-]+$/.test(id)) { Toast.warning('ID 仅允许字母、数字、下划线与短横线'); return; }
            this._kbWizardStep = 2;
            this._updateKbWizardUI();
        } else if (step === 2) {
            // 填充预览
            const id = document.getElementById('input-kb-id')?.value.trim();
            const name = document.getElementById('input-kb-name')?.value.trim();
            const desc = document.getElementById('input-kb-description')?.value.trim();
            const src = document.getElementById('input-kb-source-dir')?.value.trim();
            const tmpl = document.getElementById('input-kb-template')?.value || '';
            const tmplLabel = tmpl ? document.getElementById('input-kb-template')?.selectedOptions[0]?.text : '（不使用）';
            const dedup = document.getElementById('input-kb-dedup')?.checked;
            const preview = document.getElementById('kb-wizard-preview');
            if (preview) {
                preview.innerHTML = `
                    <div><strong>ID：</strong><code>${Utils.escapeHtml(id)}</code></div>
                    <div><strong>名称：</strong>${Utils.escapeHtml(name)}</div>
                    <div><strong>描述：</strong>${Utils.escapeHtml(desc || '（无）')}</div>
                    <div><strong>数据源：</strong>${Utils.escapeHtml(src || '（稍后指定）')}</div>
                    <div><strong>模板：</strong>${Utils.escapeHtml(tmplLabel)}</div>
                    <div><strong>跨库去重：</strong>${dedup ? '✓ 已启用' : '未启用'}</div>
                `;
            }
            this._kbWizardStep = 3;
            this._updateKbWizardUI();
        } else if (step === 3) {
            this._submitCreateKnowledgeBase();
        }
    }

    _kbWizardPrev() {
        if (this._kbWizardStep > 1) {
            this._kbWizardStep--;
            this._updateKbWizardUI();
        }
    }

    async _submitCreateKnowledgeBase() {
        const id = document.getElementById('input-kb-id')?.value.trim();
        const name = document.getElementById('input-kb-name')?.value.trim();
        const desc = document.getElementById('input-kb-description')?.value.trim();
        const src = document.getElementById('input-kb-source-dir')?.value.trim();
        const autoIndex = document.getElementById('kb-wizard-auto-index')?.checked;
        const templateId = document.getElementById('input-kb-template')?.value || '';
        const dedupEnabled = document.getElementById('input-kb-dedup')?.checked || false;

        if (!id || !name) { Toast.warning('请填写知识库 ID 与显示名称'); return; }

        try {
            await apiClient.createKnowledgeBase({
                id, name,
                description: desc || '',
                source_dir: src || '',
                template_id: templateId,
                dedup_enabled: dedupEnabled,
            });
            Modal.close('modal-kb-create');
            Toast.success('知识库已创建');
            await this._loadKnowledgeBasesGrid();
            if (this.currentPage === 'qa') {
                await this._loadQAKnowledgeSelectors();
            }
            // 如果勾选了自动索引，打开索引弹窗
            if (autoIndex && src) {
                this._openKbIndexModal(this._encodeActionValue(id));
            }
        } catch (error) {
            Toast.error(`创建失败: ${error.message}`);
        }
    }

    _openKbIndexModal(encodedId) {
        const kbId = decodeURIComponent(encodedId);
        const hidden = document.getElementById('input-kb-index-target-id');
        const label = document.getElementById('modal-kb-index-label');
        const srcInput = document.getElementById('input-kb-index-source-dir');
        if (hidden) hidden.value = kbId;
        if (label) label.textContent = `目标知识库 ID：${kbId}`;
        if (srcInput) srcInput.value = '';
        Modal.open('modal-kb-index');
    }

    async _runKbIndexJob() {
        const kbId = document.getElementById('input-kb-index-target-id')?.value?.trim();
        if (!kbId) return;

        const sourceDir = document.getElementById('input-kb-index-source-dir')?.value?.trim();
        const mode = document.getElementById('select-kb-index-mode')?.value || 'full';
        const recreate = document.getElementById('select-kb-index-recreate')?.value === 'true';
        const enableLlmExtraction = this._parseOptionalBoolean(
            document.getElementById('select-kb-index-llm-extraction')?.value,
        );

        Loading.show('正在建立索引，耗时取决于数据量…');
        try {
            await apiClient.createKbIndexJob(kbId, {
                source_dir: sourceDir || undefined,
                mode,
                recreate,
                enable_llm_extraction: enableLlmExtraction,
            });
            Modal.close('modal-kb-index');
            Toast.success('索引已完成');
            // 如果在详情视图中，刷新详情
            if (this._currentKbId === kbId) {
                await this._loadKbDetailData(kbId);
            }
            await Promise.allSettled([
                this._loadKnowledgeBasesGrid(),
                this._loadDashboardData(),
            ]);
        } catch (error) {
            Toast.error(`索引失败: ${error.message}`);
        } finally {
            Loading.hide();
        }
    }

    // ==================== 文件上传 ====================

    _bindUploadEvents() {
        const zone = document.getElementById('kb-upload-zone');
        if (!zone) return;

        // 拖拽事件
        zone.addEventListener('dragover', (e) => {
            e.preventDefault();
            zone.classList.add('drag-over');
        });
        zone.addEventListener('dragleave', () => {
            zone.classList.remove('drag-over');
        });
        zone.addEventListener('drop', (e) => {
            e.preventDefault();
            zone.classList.remove('drag-over');
            const items = e.dataTransfer.items;
            if (items) {
                this._handleDropItems(items);
            } else if (e.dataTransfer.files.length) {
                this._handleUpload(Array.from(e.dataTransfer.files), []);
            }
        });
        zone.addEventListener('click', (e) => {
            // 点击上传区空白处时，默认打开“选择文件”
            // 避免影响按钮、复选框等交互控件
            const interactive = e.target.closest('button, input, label, a');
            if (interactive) return;
            const fileInput = document.getElementById('kb-upload-files-input');
            if (fileInput) fileInput.click();
        });

        // 文件选择
        const fileInput = document.getElementById('kb-upload-files-input');
        if (fileInput) {
            fileInput.addEventListener('change', () => {
                console.log(`[Upload] 文件选择器返回 ${fileInput.files.length} 个文件`);
                if (fileInput.files.length) {
                    this._handleUpload(Array.from(fileInput.files), []);
                    fileInput.value = '';
                }
            });
        }
        // 文件夹选择
        const folderInput = document.getElementById('kb-upload-folder-input');
        if (folderInput) {
            // 兼容 Firefox 的目录上传属性
            folderInput.setAttribute('mozdirectory', '');
            folderInput.setAttribute('directory', '');
            folderInput.setAttribute('webkitdirectory', '');

            folderInput.addEventListener('click', () => {
                const browserHint = /firefox/i.test(navigator.userAgent)
                    ? '检测到 Firefox，目录选择可能不稳定，推荐改用“选择文件”多选或拖拽上传。'
                    : /safari/i.test(navigator.userAgent) && !/chrome|chromium|crios/i.test(navigator.userAgent)
                        ? '检测到 Safari，目录选择支持有限，推荐改用“选择文件”多选或拖拽上传。'
                        : null;
                if (browserHint) {
                    Toast.info(browserHint);
                }
            });
            folderInput.addEventListener('change', () => {
                if (folderInput.files.length) {
                    const files = Array.from(folderInput.files);
                    const relativePaths = files.map(f => {
                        const rel = f.webkitRelativePath || f.relativePath || '';
                        return rel || f.name;
                    });
                    this._handleUpload(files, relativePaths);
                    folderInput.value = '';
                }
            });
        }

        const localImportInput = document.getElementById('kb-local-import-path');
        const btnLocalImport = document.getElementById('btn-kb-import-local');
        if (localImportInput && btnLocalImport) {
            btnLocalImport.addEventListener('click', () => {
                void this._handleLocalImport();
            });
            localImportInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    void this._handleLocalImport();
                }
            });
        }
    }

    async _handleDropItems(items) {
        // 尝试读取拖入的文件夹结构
        const files = [];
        const relativePaths = [];

        const readEntry = async (entry, path) => {
            return new Promise((resolve) => {
                if (entry.isFile) {
                    entry.file((f) => {
                        files.push(f);
                        relativePaths.push(path + f.name);
                        resolve();
                    });
                } else if (entry.isDirectory) {
                    const reader = entry.createReader();
                    const currentPath = path + entry.name + '/';
                    const readAll = async () => {
                        reader.readEntries(async (entries) => {
                            if (!entries.length) {
                                resolve();
                                return;
                            }
                            for (const e of entries) {
                                await readEntry(e, currentPath);
                            }
                            // FileSystemDirectoryReader 每次最多返回部分条目，需循环直到空
                            await readAll();
                        });
                    };
                    readAll();
                } else {
                    resolve();
                }
            });
        };

        const promises = [];
        for (const item of items) {
            const entry = item.webkitGetAsEntry ? item.webkitGetAsEntry() : null;
            if (entry) {
                promises.push(readEntry(entry, ''));
            } else if (item.kind === 'file') {
                const fallbackFile = item.getAsFile ? item.getAsFile() : null;
                if (fallbackFile) {
                    files.push(fallbackFile);
                    relativePaths.push(fallbackFile.name);
                }
            }
        }
        await Promise.all(promises);

        if (files.length) {
            this._handleUpload(files, relativePaths);
        }
    }

    async _handleUpload(files, relativePaths) {
        if (!this._currentKbId) {
            Toast.warning('请先打开一个知识库');
            return;
        }
        if (!files.length) return;

        const totalBytes = files.reduce((sum, file) => sum + (file.size || 0), 0);
        const largeFileCount = files.filter(file => (file.size || 0) >= 100 * 1024 * 1024).length;
        const totalSizeText = this._formatFileSize(totalBytes);
        if (files.length >= 30 || totalBytes >= 500 * 1024 * 1024) {
            Toast.warning(`本次将上传 ${files.length} 个文件，总大小约 ${totalSizeText}，可能需要较长时间。`);
        }
        if (largeFileCount > 0) {
            Toast.info(`检测到 ${largeFileCount} 个大文件（≥100MB），上传速度可能较慢。`);
        }

        const uploadControls = [
            document.getElementById('btn-kb-upload-files'),
            document.getElementById('btn-kb-upload-folder'),
            document.getElementById('kb-upload-files-input'),
            document.getElementById('kb-upload-folder-input'),
        ].filter(Boolean);
        uploadControls.forEach(control => {
            control.disabled = true;
            control.classList?.add('is-disabled');
        });

        console.log(`[Upload] 开始上传 ${files.length} 个文件到知识库 ${this._currentKbId}`);

        const progressEl = document.getElementById('kb-upload-progress');
        const fillEl = document.getElementById('kb-upload-progress-fill');
        const textEl = document.getElementById('kb-upload-progress-text');
        const resultEl = document.getElementById('kb-upload-result');
        const autoIndex = document.getElementById('kb-upload-auto-index')?.checked || false;

        // 显示进度
        if (progressEl) progressEl.style.display = 'flex';
        if (resultEl) { resultEl.style.display = 'none'; resultEl.textContent = ''; }
        if (fillEl) fillEl.style.width = '0%';
        if (textEl) textEl.textContent = '0%';

        try {
            const safeRelativePaths = Array.isArray(relativePaths) ? relativePaths : [];
            const result = await apiClient.uploadFilesToKb(this._currentKbId, files, {
                relativePaths: safeRelativePaths.length ? safeRelativePaths : undefined,
                autoIndex,
                onProgress: (pct) => {
                    if (fillEl) fillEl.style.width = pct + '%';
                    if (textEl) textEl.textContent = pct + '%';
                },
            });

            if (fillEl) fillEl.style.width = '100%';
            if (textEl) textEl.textContent = '100%';

            // 显示结果
            if (resultEl) {
                resultEl.style.display = 'block';
                let msg = `✓ ${Utils.escapeHtml(result.message || '上传成功')}`;
                if (result.skipped_files?.length) {
                    msg += `<br><span style="color:var(--warning);">跳过 ${result.skipped_files.length} 个文件</span>`;
                }
                if (result.index_job_id) {
                    const modeText = result.index_mode ? `（${Utils.escapeHtml(result.index_mode)}）` : '';
                    msg += `<br>已提交索引任务${modeText}: <code>${Utils.escapeHtml(result.index_job_id)}</code>`;
                } else if (autoIndex) {
                    msg += `<br><span style="color:var(--warning);">未返回索引任务 ID，请稍后在任务列表中确认索引状态。</span>`;
                }
                resultEl.innerHTML = msg;
            }

            if (result.index_job_id) {
                const modeText = result.index_mode ? `（${result.index_mode}）` : '';
                Toast.success(`上传成功，已提交索引任务${modeText}: ${result.uploaded} 个文件`);
                this._startUploadIndexPolling(result.index_job_id);
            } else {
                Toast.success(`上传完成: ${result.uploaded} 个文件`);
            }
            // 刷新文档列表
            await this._loadKbDocuments(this._currentKbId);
        } catch (error) {
            Toast.error(`上传失败: ${error.message}`);
            if (resultEl) {
                resultEl.style.display = 'block';
                resultEl.innerHTML = `<span style="color:var(--error);">上传失败: ${Utils.escapeHtml(error.message)}</span>`;
            }
        } finally {
            uploadControls.forEach(control => {
                control.disabled = false;
                control.classList?.remove('is-disabled');
            });
        }

        // 3 秒后隐藏进度条
        setTimeout(() => {
            if (progressEl) progressEl.style.display = 'none';
        }, 3000);
    }

    async _handleLocalImport() {
        if (!this._currentKbId) {
            Toast.warning('请先打开一个知识库');
            return;
        }

        const pathInput = document.getElementById('kb-local-import-path');
        const localPath = pathInput?.value?.trim() || '';
        if (!localPath) {
            Toast.warning('请输入服务器本地文件或目录路径');
            return;
        }

        const controls = [
            document.getElementById('btn-kb-import-local'),
            document.getElementById('kb-local-import-path'),
            document.getElementById('btn-kb-upload-files'),
            document.getElementById('btn-kb-upload-folder'),
            document.getElementById('kb-upload-files-input'),
            document.getElementById('kb-upload-folder-input'),
        ].filter(Boolean);
        controls.forEach(control => {
            control.disabled = true;
            control.classList?.add('is-disabled');
        });

        const progressEl = document.getElementById('kb-upload-progress');
        const fillEl = document.getElementById('kb-upload-progress-fill');
        const textEl = document.getElementById('kb-upload-progress-text');
        const resultEl = document.getElementById('kb-upload-result');
        const autoIndex = document.getElementById('kb-upload-auto-index')?.checked || false;

        if (progressEl) progressEl.style.display = 'flex';
        if (fillEl) fillEl.style.width = '12%';
        if (textEl) textEl.textContent = '导入中';
        if (resultEl) { resultEl.style.display = 'none'; resultEl.textContent = ''; }

        try {
            console.log(`[Upload] 开始从服务器本地路径导入: ${localPath}`);
            const result = await apiClient.importLocalPathToKb(this._currentKbId, localPath, { autoIndex });

            if (fillEl) fillEl.style.width = '100%';
            if (textEl) textEl.textContent = '完成';

            if (resultEl) {
                resultEl.style.display = 'block';
                let msg = `✓ ${Utils.escapeHtml(result.message || '本地导入完成')}`;
                msg += `<br>来源: <code>${Utils.escapeHtml(result.source_path || localPath)}</code>`;
                msg += `<br>目标: <code>${Utils.escapeHtml(result.dest_dir || '')}</code>`;
                if (result.skipped_files?.length) {
                    msg += `<br><span style="color:var(--warning);">跳过 ${result.skipped_files.length} 个文件</span>`;
                }
                if (result.index_job_id) {
                    const modeText = result.index_mode ? `（${Utils.escapeHtml(result.index_mode)}）` : '';
                    msg += `<br>已提交索引任务${modeText}: <code>${Utils.escapeHtml(result.index_job_id)}</code>`;
                } else if (autoIndex) {
                    msg += `<br><span style="color:var(--warning);">未返回索引任务 ID，请稍后在任务列表中确认索引状态。</span>`;
                }
                resultEl.innerHTML = msg;
            }

            if (result.index_job_id) {
                const modeText = result.index_mode ? `（${result.index_mode}）` : '';
                Toast.success(`本地导入完成，已提交索引任务${modeText}: ${result.uploaded} 个文件`);
                this._startUploadIndexPolling(result.index_job_id);
            } else {
                Toast.success(`本地导入完成: ${result.uploaded} 个文件`);
            }

            await Promise.allSettled([
                this._loadKbDocuments(this._currentKbId),
                this._loadIndexTasks(),
                this._loadKnowledgeBasesGrid(),
            ]);
        } catch (error) {
            Toast.error(`本地导入失败: ${error.message}`);
            if (resultEl) {
                resultEl.style.display = 'block';
                resultEl.innerHTML = `<span style="color:var(--error);">本地导入失败: ${Utils.escapeHtml(error.message)}</span>`;
            }
        } finally {
            controls.forEach(control => {
                control.disabled = false;
                control.classList?.remove('is-disabled');
            });
            setTimeout(() => {
                if (progressEl) progressEl.style.display = 'none';
            }, 3000);
        }
    }

    _startUploadIndexPolling(jobId) {
        this._stopUploadIndexPolling();
        this.pendingUploadIndexJobId = jobId;
        const poll = async () => {
            if (!this.pendingUploadIndexJobId) return;
            try {
                const task = await apiClient.getIndexTask(this.pendingUploadIndexJobId);
                if (task && !this._isActiveIndexTask(task)) {
                    this._stopUploadIndexPolling();
                    const status = String(task.status || '').toLowerCase();
                    if (status === 'failed') {
                        Toast.error('索引任务已失败，请在任务列表中查看详情');
                    } else if (status === 'succeeded') {
                        Toast.success('索引任务已完成，知识库内容已更新');
                    } else {
                        Toast.info(`索引任务已结束（状态: ${status || 'unknown'}）`);
                    }
                    await Promise.allSettled([
                        this._loadKbDocuments(this._currentKbId),
                        this._loadIndexTasks(),
                        this._loadKnowledgeBasesGrid(),
                    ]);
                }
            } catch (error) {
                console.warn('[Upload] 索引任务轮询失败:', error);
            }
        };
        void poll();
        this.uploadIndexPollTimer = setInterval(() => void poll(), 5000);
    }

    _stopUploadIndexPolling() {
        if (this.uploadIndexPollTimer) {
            clearInterval(this.uploadIndexPollTimer);
            this.uploadIndexPollTimer = null;
        }
        this.pendingUploadIndexJobId = null;
    }

    _formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    }

    async _showKbDetailModal(encodedId) {
        const kbId = decodeURIComponent(encodedId);
        const content = document.getElementById('modal-kb-detail-content');
        if (!content) return;

        Modal.open('modal-kb-detail');
        content.innerHTML = '<div class="loading-spinner"><div class="spinner"></div><span>加载中...</span></div>';

        try {
            const [kb, stats, docs] = await Promise.all([
                apiClient.getKnowledgeBase(kbId),
                apiClient.getKbStats(kbId),
                apiClient.listKbDocuments(kbId, { limit: 20, offset: 0 }),
            ]);

            let html = '<div class="task-detail">';
            html += `<div class="task-detail-row"><span class="task-detail-label">ID</span><span class="task-detail-value"><code>${Utils.escapeHtml(kb.id)}</code></span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">名称</span><span class="task-detail-value">${Utils.escapeHtml(kb.name)}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">描述</span><span class="task-detail-value">${Utils.escapeHtml(kb.description || '—')}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">集合</span><span class="task-detail-value">${Utils.escapeHtml(kb.collection || '—')}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">数据源</span><span class="task-detail-value">${Utils.escapeHtml(kb.source_dir || '—')}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">状态</span><span class="task-detail-value">${Badge.fromStatus(kb.status || 'unknown')}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">文档 / 分块（元数据）</span><span class="task-detail-value">${kb.doc_count ?? 0} / ${kb.chunk_count ?? 0}</span></div>`;
            html += '</div>';

            html += '<h4 class="modal-section-title" style="margin:16px 0 8px;">索引统计</h4>';
            html += `<p class="text-muted text-sm">向量库中约 ${Utils.formatNumber(stats.total_chunks)} 条 chunk；来源种类 ${stats.source_count ?? (stats.sources?.length ?? 0)}。</p>`;
            if (stats.sources && stats.sources.length > 0) {
                html += '<ul class="kb-source-list">';
                stats.sources.slice(0, 15).forEach(s => {
                    html += `<li>${Utils.escapeHtml(s.source || '')} <span class="text-muted">(${s.chunk_count})</span></li>`;
                });
                html += '</ul>';
                if (stats.sources.length > 15) {
                    html += `<p class="text-muted text-sm">… 另有 ${stats.sources.length - 15} 个来源未列出</p>`;
                }
            }

            const docList = docs.documents || [];
            html += '<h4 class="modal-section-title" style="margin:16px 0 8px;">文档分块预览（前 20 条）</h4>';
            if (docList.length === 0) {
                html += '<p class="text-muted text-sm">暂无分块数据，请先建立索引。</p>';
            } else {
                html += '<div class="kb-doc-preview">';
                docList.forEach((d, i) => {
                    const snip = Utils.truncate(d.snippet || '', 200);
                    html += `
                        <div class="kb-doc-item">
                            <div class="kb-doc-meta">${i + 1}. ${Utils.escapeHtml(d.source || '')}</div>
                            <div class="kb-doc-snippet">${Utils.escapeHtml(snip)}</div>
                        </div>`;
                });
                html += '</div>';
            }

            content.innerHTML = html;
        } catch (error) {
            content.innerHTML = `<div class="task-detail-error">加载失败: ${Utils.escapeHtml(error.message)}</div>`;
        }
    }

    async _deleteKnowledgeBase(encodedId) {
        const kbId = decodeURIComponent(encodedId);
        const confirmed = window.confirm(`确定删除知识库「${kbId}」吗？\n\n将删除该库的索引数据（参见后端实现）。`);
        if (!confirmed) return;

        try {
            await apiClient.deleteKnowledgeBase(kbId);
            Toast.success('知识库已删除');
            // 如果在详情视图中删除了当前查看的库，返回列表
            if (this._currentKbId === kbId) {
                this._closeKbDetail();
            } else {
                await this._loadKnowledgeBasesGrid();
            }
            if (this.currentPage === 'qa') {
                await this._loadQAKnowledgeSelectors();
            }
        } catch (error) {
            Toast.error(`删除失败: ${error.message}`);
        }
    }

    /**
     * 智能问答页：加载可选知识库复选框
     */
    async _loadQAKnowledgeSelectors() {
        const container = document.getElementById('qa-kb-checkboxes');
        if (!container) return;

        container.innerHTML = '<span class="text-muted text-sm">加载中…</span>';

        try {
            const list = await apiClient.listKnowledgeBases();
            if (!list || list.length === 0) {
                container.innerHTML = '<span class="text-muted text-sm">暂无多知识库；不勾选时使用默认知识库。可在「知识库管理」中新建。</span>';
                return;
            }
            const preferredIds = new Set(['default', 'kb_default']);
            const rendered = list.map(kb => {
                const id = kb.id || '';
                const shouldCheck = list.length === 1
                    || preferredIds.has(id)
                    || /默认/.test(kb.name || '');
                return `
                <label class="form-checkbox">
                    <input type="checkbox" class="qa-kb-cb" value="${Utils.escapeHtml(id)}"${shouldCheck ? ' checked' : ''}>
                    <span>${Utils.escapeHtml(kb.name || id)} <span class="text-muted">(${Utils.escapeHtml(id)})</span></span>
                </label>`;
            }).join('');
            container.innerHTML = rendered;
        } catch (error) {
            container.innerHTML = `<span class="text-muted text-sm">加载失败：${Utils.escapeHtml(error.message)}</span>`;
        }
    }

    /**
     * 创建索引任务
     */
    async _createIndexTask() {
        const dirInput = document.getElementById('input-kb-dir');
        const modeSelect = document.getElementById('select-index-mode');
        const rebuildSelect = document.getElementById('select-rebuild');
        const llmExtractionSelect = document.getElementById('select-llm-extraction');

        const dir = dirInput.value.trim();
        if (!dir) {
            Toast.warning('请输入知识库目录路径');
            dirInput.focus();
            return;
        }

        try {
            Toast.info('正在创建索引任务...');
            const result = await apiClient.createIndexTask({
                knowledge_base_dir: dir,
                index_mode: modeSelect.value,
                rebuild: rebuildSelect.value === 'true',
                enable_llm_extraction: this._parseOptionalBoolean(llmExtractionSelect?.value),
            });
            Toast.success(`索引任务已创建: ${Utils.shortId(result.job_id || result.task_id || result.id)}`);

            // 刷新任务列表
            this._loadIndexTasks();
        } catch (error) {
            Toast.error(`创建索引任务失败: ${error.message}`);
        }
    }

    /**
     * 解析三态布尔值：true / false / default。
     */
    _parseOptionalBoolean(value) {
        if (value === 'true') return true;
        if (value === 'false') return false;
        return null;
    }

    /**
     * 格式化三态布尔值。
     */
    _formatOptionalBoolean(value) {
        if (value === true) return '启用';
        if (value === false) return '禁用';
        return '跟随系统配置';
    }

    /**
     * 加载索引任务列表（统一表格 + tab 筛选）
     */
    async _loadIndexTasks() {
        const tbody = document.querySelector('#table-index-tasks tbody');
        const summary = document.getElementById('index-task-summary');
        if (!tbody) return;

        tbody.innerHTML = '<tr><td colspan="6" class="text-muted text-center"><div class="spinner" style="margin: 8px auto; width: 20px; height: 20px;"></div></td></tr>';
        this._renderIndexTaskSummary(summary, null);

        try {
            const data = await apiClient.getIndexTasks({ limit: 50 });
            const tasks = data.tasks || data.items || data || [];
            this._allIndexTasks = tasks; // 缓存，供 tab 筛选用
            this._renderIndexTaskSummary(summary, tasks);
            this._applyTaskFilter();
        } catch (error) {
            this._allIndexTasks = [];
            this._renderIndexTaskSummary(summary, [], error);
            tbody.innerHTML = `<tr><td colspan="6" class="text-muted text-center">加载失败: ${Utils.escapeHtml(error.message)}</td></tr>`;
        }
    }

    /**
     * 按当前 tab 筛选并渲染任务表格。
     */
    _applyTaskFilter() {
        const tbody = document.querySelector('#table-index-tasks tbody');
        if (!tbody) return;
        const activeBtn = document.querySelector('#task-status-filter .tab-filter-btn.active');
        const filter = activeBtn?.dataset?.filter || 'all';
        let tasks = this._allIndexTasks || [];

        if (filter === 'active') {
            tasks = tasks.filter(t => this._isActiveIndexTask(t));
        } else if (filter === 'done') {
            tasks = tasks.filter(t => !this._isActiveIndexTask(t));
        }

        if (tasks.length === 0) {
            const msg = filter === 'active' ? '当前没有运行中的任务'
                      : filter === 'done' ? '暂无已完成任务'
                      : '暂无索引任务';
            tbody.innerHTML = `<tr><td colspan="6" class="text-muted text-center">${msg}</td></tr>`;
        } else {
            tbody.innerHTML = this._renderIndexTaskRows(tasks);
        }
    }

    /**
     * 渲染索引任务表格行。
     */
    _renderIndexTaskRows(tasks) {
        return tasks.map(task => {
            const taskId = task.job_id || task.id || '';
            const encodedTaskId = this._encodeActionValue(taskId);
            const deleteButton = this._isActiveIndexTask(task)
                ? ''
                : `<button class="btn btn-sm btn-danger" onclick="app._deleteIndexTask('${encodedTaskId}')">删除</button>`;
            return `
                <tr>
                    <td title="${Utils.escapeHtml(taskId || '--')}">${Utils.shortId(taskId)}</td>
                    <td>${Badge.fromStatus(task.status)}</td>
                    <td>${Badge.create(this._formatIndexMode(task), task.mode === 'full' ? 'info' : 'default')}</td>
                    <td>${this._formatIndexTaskLlm(task.enable_llm_extraction)}</td>
                    <td class="text-muted">${this._formatIndexTaskTime(task)}</td>
                    <td>
                        <button class="btn btn-sm btn-outline" onclick="app._showTaskDetail('${encodedTaskId}')">
                            详情
                        </button>
                        ${deleteButton}
                    </td>
                </tr>
            `;
        }).join('');
    }

    /**
     * 渲染索引任务状态摘要。
     */
    _renderIndexTaskSummary(container, tasks, error = null) {
        if (!container) return;
        if (error) {
            container.className = 'task-summary-inline';
            container.textContent = `加载失败`;
            return;
        }
        if (tasks === null) {
            container.className = 'task-summary-inline';
            container.textContent = '';
            return;
        }

        const activeTasks = tasks.filter(task => this._isActiveIndexTask(task));
        const total = tasks.length;
        if (activeTasks.length === 0) {
            container.className = 'task-summary-inline';
            container.textContent = total > 0 ? `${total} 条记录` : '';
            // 不自动展开
            return;
        }

        container.className = 'task-summary-inline has-active';
        container.textContent = `${activeTasks.length} 个运行中`;
        // 有活跃任务时自动展开折叠区
        const collapse = document.getElementById('kb-tasks-collapse');
        if (collapse) collapse.open = true;
    }

    /**
     * 判断任务是否仍在执行。
     */
    _isActiveIndexTask(task) {
        return ['queued', 'pending', 'running'].includes(String(task.status || '').toLowerCase());
    }

    /**
     * 格式化索引任务模式。
     */
    _formatIndexMode(task) {
        const mode = task.mode || task.index_mode;
        if (mode === 'full' && (task.recreate ?? task.rebuild)) return '全量重建';
        if (mode === 'full') return '全量索引';
        if (mode === 'incremental') return '增量索引';
        return mode || '--';
    }

    /**
     * 格式化任务级 LLM 开关。
     */
    _formatIndexTaskLlm(value) {
        if (value === true) return Badge.create('启用', 'info');
        if (value === false) return Badge.create('禁用', 'default');
        return Badge.create('跟随配置', 'default');
    }

    /**
     * 格式化任务提交和完成时间。
     */
    _formatIndexTaskTime(task) {
        const submitted = Utils.formatTime(task.submitted_at || task.created_at);
        const finishedAt = task.finished_at || task.completed_at;
        const finished = finishedAt ? `完成：${Utils.formatTime(finishedAt)}` : (this._isActiveIndexTask(task) ? '尚未完成' : '完成时间未知');
        return `
            <div class="task-time-stack">
                <span>提交：${submitted}</span>
                <span class="time-finished">${finished}</span>
            </div>
        `;
    }

    /**
     * 显示任务详情弹窗
     * @param {string} taskId - 任务 ID
     */
    async _showTaskDetail(taskId) {
        taskId = decodeURIComponent(taskId);
        const content = document.getElementById('task-detail-content');
        if (!content) return;

        content.innerHTML = '<div class="loading-spinner"><div class="spinner"></div><span>加载中...</span></div>';
        Modal.open('modal-task-detail');

        try {
            const task = await apiClient.getIndexTaskDetail(taskId);

            let html = '<div class="task-detail">';
            html += `<div class="task-detail-row"><span class="task-detail-label">任务 ID</span><span class="task-detail-value">${Utils.escapeHtml(task.job_id || task.id)}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">状态</span><span class="task-detail-value">${Badge.fromStatus(task.status)}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">索引模式</span><span class="task-detail-value">${Utils.escapeHtml(task.mode || task.index_mode || '--')}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">知识库目录</span><span class="task-detail-value">${Utils.escapeHtml(task.source_dir || task.knowledge_base_dir || '--')}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">是否重建</span><span class="task-detail-value">${(task.recreate ?? task.rebuild) ? '是' : '否'}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">LLM 元数据抽取</span><span class="task-detail-value">${this._formatOptionalBoolean(task.enable_llm_extraction)}</span></div>`;
            html += `<div class="task-detail-row"><span class="task-detail-label">创建时间</span><span class="task-detail-value">${Utils.formatTime(task.submitted_at || task.created_at)}</span></div>`;

            if (task.started_at) {
                html += `<div class="task-detail-row"><span class="task-detail-label">开始时间</span><span class="task-detail-value">${Utils.formatTime(task.started_at)}</span></div>`;
            }
            if (task.finished_at || task.completed_at) {
                html += `<div class="task-detail-row"><span class="task-detail-label">完成时间</span><span class="task-detail-value">${Utils.formatTime(task.finished_at || task.completed_at)}</span></div>`;
            }
            if (task.duration != null) {
                html += `<div class="task-detail-row"><span class="task-detail-label">耗时</span><span class="task-detail-value">${Utils.formatDuration(task.duration)}</span></div>`;
            }

            // 显示结果
            if (task.result) {
                html += '<div class="task-detail-row"><span class="task-detail-label">结果</span></div>';
                const resultText = typeof task.result === 'string' ? task.result : JSON.stringify(task.result, null, 2);
                html += `<div class="task-detail-result">${Utils.escapeHtml(resultText)}</div>`;
            }

            // 显示错误
            if (task.error) {
                html += '<div class="task-detail-row"><span class="task-detail-label">错误信息</span></div>';
                const errorText = typeof task.error === 'string' ? task.error : JSON.stringify(task.error, null, 2);
                html += `<div class="task-detail-error">${Utils.escapeHtml(errorText)}</div>`;
            }

            html += '</div>';
            content.innerHTML = html;
        } catch (error) {
            content.innerHTML = `<div class="empty-state"><div class="empty-state-text">加载失败: ${Utils.escapeHtml(error.message)}</div></div>`;
        }
    }

    /**
     * 删除已结束的索引任务历史记录。
     */
    async _deleteIndexTask(encodedTaskId) {
        const taskId = decodeURIComponent(encodedTaskId);
        const confirmed = window.confirm(`确认删除这个索引任务记录吗？\n\n${taskId}\n\n该操作只删除任务历史，不会删除已经生成的索引数据。`);
        if (!confirmed) return;

        try {
            Toast.info('正在删除任务记录...');
            await apiClient.deleteIndexTask(taskId);
            Toast.success('任务记录已删除');
            await Promise.allSettled([
                this._loadIndexTasks(),
                this._loadDashboardRecentTasks(),
            ]);
        } catch (error) {
            Toast.error(`删除任务记录失败: ${error.message}`);
        }
    }

    /**
     * 加载已索引文档源列表
     */
    async _loadIndexedSources() {
        const tbody = document.querySelector('#table-doc-sources tbody');
        if (!tbody) return;

        try {
            const data = await apiClient.getIndexedSources();
            const sources = data.sources || data.items || data || [];

            if (sources.length === 0) {
                tbody.innerHTML = '<tr><td colspan="4" class="text-muted text-center">暂无已索引文档</td></tr>';
                return;
            }

            tbody.innerHTML = sources.map(source => {
                const sourcePath = source.source || source.path || source.file_path || source.name || '--';
                const encodedSource = this._encodeActionValue(sourcePath);
                return `
                    <tr>
                        <td title="${Utils.escapeHtml(sourcePath)}">${Utils.truncate(sourcePath, 60)}</td>
                        <td>${Utils.formatNumber(source.chunk_count ?? source.chunks ?? '--')}</td>
                        <td class="text-muted">${Utils.formatTime(source.indexed_at || source.created_at)}</td>
                        <td>
                            <button class="btn btn-sm btn-danger" onclick="app._deleteIndexedSource('${encodedSource}')">
                                删除索引
                            </button>
                        </td>
                    </tr>
                `;
            }).join('');
        } catch (error) {
            tbody.innerHTML = `<tr><td colspan="4" class="text-muted text-center">加载失败: ${Utils.escapeHtml(error.message)}</td></tr>`;
        }
    }

    /**
     * 删除指定文档源的索引。
     */
    async _deleteIndexedSource(encodedSource) {
        const source = decodeURIComponent(encodedSource);
        const confirmed = window.confirm(`确认删除这个文档源的索引吗？\n\n${source}\n\n该操作会删除向量索引和 BM25 索引中的对应分块，但不会删除原始文件。`);
        if (!confirmed) return;

        try {
            Toast.info('正在删除索引...');
            const result = await apiClient.deleteIndexedSource(source);
            Toast.success(`已删除索引：向量 ${result.vector_chunks_deleted || 0} 个，BM25 ${result.bm25_chunks_deleted || 0} 个`);
            await Promise.allSettled([
                this._loadIndexedSources(),
                this._loadDashboardData(),
            ]);
        } catch (error) {
            Toast.error(`删除索引失败: ${error.message}`);
        }
    }

    /**
     * 编码用于 inline action 的字符串参数。
     */
    _encodeActionValue(value) {
        return encodeURIComponent(value).replace(/'/g, '%27');
    }

    // ==================== 智能问答 ====================

    /**
     * 提交问答请求
     */
    async _submitQuestion() {
        const questionInput = document.getElementById('input-question');
        const strategySelect = document.getElementById('select-strategy');
        const topkInput = document.getElementById('input-topk');
        const btnAsk = document.getElementById('btn-ask');

        const question = questionInput.value.trim();
        if (!question) {
            Toast.warning('请输入问题');
            questionInput.focus();
            return;
        }

        const topK = parseInt(topkInput.value) || 5;

        // 禁用提交按钮，显示加载状态
        btnAsk.disabled = true;
        btnAsk.innerHTML = '<div class="spinner" style="width:16px;height:16px;border-width:2px;"></div> 思考中...';

        // 显示答案卡片（加载中）
        const resultCard = document.getElementById('qa-result-card');
        const answerDiv = document.getElementById('qa-answer');
        resultCard.style.display = 'block';
        answerDiv.innerHTML = '<div class="loading-spinner"><div class="spinner"></div><span>正在检索和生成回答...</span></div>';

        try {
            const enableEval = document.getElementById('checkbox-evaluation')?.checked || false;
            const autoRoute = document.getElementById('qa-auto-route')?.checked || false;

            let kbIds = [];
            if (autoRoute) {
                // 智能选库：调用后端 auto-route 获取推荐的知识库
                try {
                    const routeResult = await apiClient.autoRouteQuery(question);
                    kbIds = routeResult.routed_kb_ids || [];
                    if (kbIds.length > 0) {
                        Toast.info(`智能路由选中: ${kbIds.join(', ')}`);
                    }
                } catch (_) { /* 回退到手动勾选 */ }
            }
            if (!kbIds.length) {
                kbIds = Array.from(document.querySelectorAll('.qa-kb-cb:checked'))
                    .map(cb => cb.value)
                    .filter(Boolean);
            }
            const askPayload = {
                question: question,
                strategy: strategySelect.value,
                top_k: topK,
                enable_evaluation: enableEval,
            };
            if (kbIds.length > 0) {
                askPayload.knowledge_base_ids = kbIds;
            }
            const result = await apiClient.askQuestion(askPayload);

            // 渲染答案（Markdown）—— 后端 AskResponse 字段为 answer
            answerDiv.innerHTML = Markdown.render(result.answer || result.response || '未获取到回答');

            // 代码高亮
            if (typeof hljs !== 'undefined') {
                answerDiv.querySelectorAll('pre code').forEach(block => {
                    hljs.highlightElement(block);
                });
            }

            // 渲染参考来源 —— 后端返回 references 为字符串
            const refs = result.references
                ? (typeof result.references === 'string' ? [{source: result.references}] : result.references)
                : (result.sources || []);
            this._renderQASources(refs);

            // 渲染检索上下文 —— 后端返回 retrievals
            const contexts = (result.retrievals || result.context || result.contexts || []).map(r => ({
                source: r.source || r.path || r.file_path,
                page: r.page,
                score: r.score,
                stage: r.stage,
                chunk_title: r.chunk_title || r.chunk_name,
                parent_chunk_title: r.parent_chunk_title,
                parent_chunk_id: r.parent_chunk_id,
                content: r.snippet || r.content || r.text,
            }));
            this._renderQAContext(contexts);

            // 渲染质量评估（如果有）
            this._renderQAEvaluation(result.evaluation);

            // 缓存到本地历史
            this.qaHistory.unshift({
                question: question,
                answer: result.answer || result.response,
                timestamp: new Date().toISOString(),
            });
            if (this.qaHistory.length > 50) {
                this.qaHistory = this.qaHistory.slice(0, 50);
            }

        } catch (error) {
            answerDiv.innerHTML = `<div class="task-detail-error">请求失败: ${Utils.escapeHtml(error.message)}</div>`;
            Toast.error(`问答请求失败: ${error.message}`);
        } finally {
            btnAsk.disabled = false;
            btnAsk.innerHTML = `
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <line x1="22" y1="2" x2="11" y2="13"/>
                    <polygon points="22 2 15 22 11 13 2 9 22 2"/>
                </svg>
                提问
            `;
        }
    }

    /**
     * 渲染参考来源列表
     * @param {Array} sources - 参考来源数组
     */
    _renderQASources(sources) {
        const card = document.getElementById('qa-sources-card');
        const container = document.getElementById('qa-sources');
        if (!card || !container) return;

        if (!sources || sources.length === 0) {
            card.style.display = 'none';
            return;
        }

        card.style.display = 'block';
        container.innerHTML = sources.map((source, index) => `
            <div class="qa-source-item">
                <span class="qa-source-index">${index + 1}</span>
                <span class="qa-source-path" title="${Utils.escapeHtml(source.path || source.file_path || source.source || '--')}">
                    ${Utils.escapeHtml(source.path || source.file_path || source.source || '--')}
                </span>
                ${source.score != null ? `<span class="qa-source-score">${(source.score * 100).toFixed(1)}%</span>` : ''}
            </div>
        `).join('');
    }

    /**
     * 渲染检索上下文块
     * @param {Array} contexts - 上下文数组
     */
    _renderQAContext(contexts) {
        const card = document.getElementById('qa-context-card');
        const container = document.getElementById('qa-context');
        if (!card || !container) return;

        if (!contexts || contexts.length === 0) {
            card.style.display = 'none';
            return;
        }

        card.style.display = 'block';
        container.innerHTML = contexts.map((ctx, index) => `
            <div class="qa-context-item">
                <div class="qa-context-header" onclick="app._toggleContextItem(this)">
                    <span class="qa-context-title">
                        <span class="qa-source-index">${index + 1}</span>
                        ${Utils.escapeHtml(ctx.path || ctx.file_path || ctx.source || `上下文 ${index + 1}`)}
                    </span>
                    ${ctx.score != null ? `<span class="qa-context-score">${(ctx.score * 100).toFixed(1)}%</span>` : ''}
                </div>
                <div class="qa-context-meta">
                    ${this._buildRetrievalMetaLine({
                        stage: ctx.stage || '',
                        page: ctx.page || '',
                        chunkTitle: ctx.chunk_title || '',
                        parentChunkTitle: ctx.parent_chunk_title || '',
                        parentChunkId: ctx.parent_chunk_id || '',
                    })}
                </div>
                <div class="qa-context-body collapsed">
                    ${Utils.escapeHtml(ctx.content || ctx.text || ctx.chunk || '--')}
                </div>
            </div>
        `).join('');
    }

    /**
     * 渲染质量评估结果
     * @param {object|null} evaluation - 评估数据
     */
    _renderQAEvaluation(evaluation) {
        const card = document.getElementById('qa-evaluation-card');
        const container = document.getElementById('qa-evaluation');
        if (!card || !container) return;

        if (!evaluation) {
            card.style.display = 'none';
            return;
        }

        const status = evaluation.status || (evaluation.error ? 'unavailable' : 'ok');
        const scores = evaluation.scores || evaluation;

        const metrics = [
            { key: 'faithfulness', label: '忠实度', desc: '答案是否基于上下文', weight: '40%' },
            { key: 'relevance', label: '相关性', desc: '答案是否回答了问题', weight: '35%' },
            { key: 'completeness', label: '完整性', desc: '答案是否覆盖了问题各方面', weight: '25%' },
            { key: 'overall', label: '综合得分', desc: '加权综合评分', weight: '' },
            { key: 'citation_quality', label: '引用质量', desc: '引用覆盖率与有效性', weight: '' },
        ];

        const metricHtml = metrics.map(m => {
            const score = m.key === 'citation_quality'
                ? evaluation.citation_quality
                : scores?.[m.key];
            if (score == null) return '';
            const pct = (score * 100).toFixed(1);
            const color = score >= 0.8 ? 'var(--color-success)' : score >= 0.6 ? 'var(--color-warning, #e8a838)' : 'var(--color-danger, #e85d5d)';
            const level = score >= 0.8 ? '优秀' : score >= 0.6 ? '良好' : '需改进';
            return `
                <div class="evaluation-item${m.key === 'overall' ? ' evaluation-overall' : ''}">
                    <div class="evaluation-header">
                        <span class="evaluation-label">${m.label}${m.weight ? ` (${m.weight})` : ''}</span>
                        <span class="evaluation-score" style="color: ${color}">${pct}% ${level}</span>
                    </div>
                    <div class="evaluation-bar-bg">
                        <div class="evaluation-bar" style="width: ${pct}%; background: ${color};"></div>
                    </div>
                    <span class="evaluation-desc">${m.desc}</span>
                </div>
            `;
        }).join('');

        const statusHint = status === 'unavailable'
            ? '<div class="text-muted" style="margin-bottom: 12px;">评估模型暂不可用，以下展示可回退计算的结果与错误信息。</div>'
            : '';

        const detailsText = evaluation.details || evaluation.error || evaluation.error_message;
        const details = detailsText
            ? `<pre class="evaluation-details">${Utils.escapeHtml(detailsText)}</pre>`
            : '';

        if (!metricHtml && !details) {
            card.style.display = 'none';
            return;
        }

        card.style.display = 'block';
        container.innerHTML = statusHint + metricHtml + details;
    }

    /**
     * 切换单个上下文块的展开/折叠
     * @param {HTMLElement} header - 上下文头部元素
     */
    _toggleContextItem(header) {
        const body = header.nextElementSibling;
        if (body) {
            body.classList.toggle('collapsed');
        }
    }

    /**
     * 切换所有上下文块的展开/折叠
     */
    _toggleAllContext() {
        const bodies = document.querySelectorAll('.qa-context-body');
        const allCollapsed = Array.from(bodies).every(b => b.classList.contains('collapsed'));
        bodies.forEach(body => {
            body.classList.toggle('collapsed', !allCollapsed);
        });
    }

    // ==================== 系统监控 ====================

    /**
     * 加载监控页面数据
     */
    async _loadMonitoringData() {
        await Promise.allSettled([
            this._loadHealthStatus(),
            this._loadDependencies(),
            this._loadAuditLogs(),
        ]);
    }

    /**
     * 加载 API 健康状态
     */
    async _loadHealthStatus() {
        const healthApi = document.getElementById('health-api');
        const healthLatency = document.getElementById('health-latency');
        const healthLastCheck = document.getElementById('health-last-check');

        StatusIndicator.update(healthApi, 'checking');

        const startTime = performance.now();
        try {
            const result = await apiClient.healthCheck();
            const latency = Math.round(performance.now() - startTime);

            StatusIndicator.update(healthApi, 'online', '正常');
            if (healthLatency) healthLatency.textContent = `${latency}ms`;
        } catch (error) {
            const latency = Math.round(performance.now() - startTime);
            StatusIndicator.update(healthApi, 'offline', '不可用');
            if (healthLatency) healthLatency.textContent = error.isNetworkError ? '超时' : `${latency}ms`;
        }

        if (healthLastCheck) {
            healthLastCheck.textContent = new Date().toLocaleTimeString('zh-CN');
        }
    }

    /**
     * 加载依赖服务状态
     */
    async _loadDependencies() {
        // 先设置所有为检测中
        ['dep-postgresql', 'dep-redis', 'dep-chromadb', 'dep-vllm'].forEach(id => {
            const card = document.getElementById(id);
            if (card) {
                const indicator = card.querySelector('.status-indicator');
                StatusIndicator.update(indicator, 'checking');
            }
        });

        try {
            const [systemResult, dependencyResult, metadataResult] = await Promise.allSettled([
                apiClient.getSystemStatus(),
                apiClient.getDependencies(),
                apiClient.getIndexStats(),
            ]);

            const system = systemResult.status === 'fulfilled' ? systemResult.value : {};
            const dependencies = dependencyResult.status === 'fulfilled' ? dependencyResult.value : [];
            const metadataOnline = metadataResult.status === 'fulfilled';

            this._setDependencyStatus(
                'dep-postgresql',
                system.db_status === 'connected' ? 'online' : 'offline',
                system.db_detail || (system.db_status === 'connected' ? 'connected' : 'offline'),
            );
            this._setDependencyStatus(
                'dep-redis',
                system.queue_status === 'connected' ? 'online' : 'offline',
                system.queue_status === 'connected' ? 'connected' : 'offline',
            );
            this._setDependencyStatus(
                'dep-chromadb',
                metadataOnline ? 'online' : 'offline',
                metadataOnline ? 'connected' : 'offline',
            );

            const vllmStatus = this._aggregateVllmStatus(dependencies);
            this._setDependencyStatus('dep-vllm', vllmStatus.status, vllmStatus.message);
        } catch (error) {
            ['dep-postgresql', 'dep-redis', 'dep-chromadb', 'dep-vllm'].forEach(id => {
                const card = document.getElementById(id);
                if (card) {
                    const indicator = card.querySelector('.status-indicator');
                    StatusIndicator.update(indicator, 'offline', '检测失败');
                }
            });
        }
    }

    /**
     * 设置依赖服务卡片状态。
     */
    _setDependencyStatus(elementId, status, message) {
        const card = document.getElementById(elementId);
        if (!card) return;
        const indicator = card.querySelector('.status-indicator');
        const statusClass = status === 'online' || status === 'healthy' || status === 'connected'
            ? 'online'
            : status === 'degraded' || status === 'warning' ? 'warning' : 'offline';
        StatusIndicator.update(indicator, statusClass, message || status);
    }

    /**
     * 聚合 LLM / Embedding / Reranker 依赖为一个 vLLM 状态。
     */
    _aggregateVllmStatus(data) {
        const deps = Array.isArray(data)
            ? data
            : Object.values(data.dependencies || data.services || data || {});
        if (!deps.length) {
            return { status: 'offline', message: '未返回依赖状态' };
        }

        const onlineCount = deps.filter(dep => ['online', 'healthy', 'connected'].includes(dep.status)).length;
        const degradedCount = deps.filter(dep => dep.status === 'degraded').length;
        if (onlineCount === deps.length) {
            return { status: 'online', message: `${onlineCount}/${deps.length} online` };
        }
        if (onlineCount + degradedCount === deps.length) {
            return { status: 'warning', message: `${onlineCount}/${deps.length} online` };
        }
        return { status: 'offline', message: `${onlineCount}/${deps.length} online` };
    }

    /**
     * 加载审计日志
     */
    async _loadAuditLogs() {
        const tbody = document.querySelector('#table-audit-logs tbody');
        if (!tbody) return;

        try {
            const data = await apiClient.getAuditLogs({ limit: 50 });
            const rawLogs = data.logs || data.items || data || [];
            const logs = rawLogs.filter(log => log && (log.event || log.action || log.operation || log.message || log.detail));

            if (logs.length === 0) {
                tbody.innerHTML = '<tr><td colspan="4" class="text-muted text-center">暂无审计日志</td></tr>';
                return;
            }

            tbody.innerHTML = logs.map(log => {
                const level = log.level || 'info';
                const levelBadge = {
                    info: 'badge-info',
                    warning: 'badge-warning',
                    error: 'badge-error',
                    debug: 'badge-default',
                }[level] || 'badge-default';

                return `
                    <tr>
                        <td class="text-muted">${Utils.formatTime(log.time || log.timestamp || log.created_at)}</td>
                        <td><span class="badge ${levelBadge}">${Utils.escapeHtml(level)}</span></td>
                        <td>${Utils.escapeHtml(this._formatAuditAction(log))}</td>
                        <td class="text-muted" title="${Utils.escapeHtml(this._formatAuditDetail(log))}">${Utils.truncate(this._formatAuditDetail(log), 90)}</td>
                    </tr>
                `;
            }).join('');
        } catch (error) {
            tbody.innerHTML = '<tr><td colspan="4" class="text-muted text-center">加载失败</td></tr>';
        }
    }

    /**
     * 格式化审计事件名称。
     */
    _formatAuditAction(log) {
        const event = log.action || log.operation || log.event;
        const eventMap = {
            qa: '智能问答',
            create_index_job: '创建索引任务',
            delete_indexed_source: '删除文档索引',
            update_settings: '更新设置',
            persist_settings: '保存设置',
        };
        return eventMap[event] || event || '--';
    }

    /**
     * 格式化审计事件详情。
     */
    _formatAuditDetail(log) {
        if (log.detail || log.message) return log.detail || log.message;
        if (log.event === 'qa') {
            return `${log.status || '--'} · ${log.query || '--'} · ${log.latency_ms ?? '--'}ms`;
        }
        if (log.event === 'create_index_job') {
            return `${log.status || '--'} · ${log.mode || '--'} · ${log.source_dir || '--'} · ${Utils.shortId(log.job_id || '')}`;
        }
        if (log.event === 'delete_indexed_source') {
            return `${log.source || '--'} · 向量 ${log.vector_chunks_deleted ?? 0} · BM25 ${log.bm25_chunks_deleted ?? 0}`;
        }
        return Object.entries(log)
            .filter(([key]) => !['time', 'timestamp', 'level', 'event'].includes(key))
            .map(([key, value]) => `${key}=${typeof value === 'object' ? JSON.stringify(value) : value}`)
            .join(' · ') || '--';
    }

    /**
     * 启动自动刷新
     */
    _startAutoRefresh() {
        if (!this.autoRefresh) return;
        this._stopAutoRefresh();

        this.refreshCountdown = this.refreshInterval / 1000;

        // 更新倒计时显示
        const timerDisplay = document.getElementById('health-refresh-timer');
        if (timerDisplay) timerDisplay.textContent = `${this.refreshCountdown}s`;

        // 倒计时定时器
        this.countdownTimer = setInterval(() => {
            this.refreshCountdown--;
            if (timerDisplay) timerDisplay.textContent = `${this.refreshCountdown}s`;

            if (this.refreshCountdown <= 0) {
                this.refreshCountdown = this.refreshInterval / 1000;
                if (this.currentPage === 'monitoring') {
                    this._loadMonitoringData();
                }
            }
        }, 1000);
    }

    /**
     * 停止自动刷新
     */
    _stopAutoRefresh() {
        if (this.countdownTimer) {
            clearInterval(this.countdownTimer);
            this.countdownTimer = null;
        }
    }

    /**
     * 切换自动刷新
     */
    _toggleAutoRefresh() {
        this.autoRefresh = !this.autoRefresh;
        const btn = document.getElementById('btn-toggle-auto-refresh');
        const timerDisplay = document.getElementById('health-refresh-timer');

        if (this.autoRefresh) {
            btn.textContent = '暂停';
            this._startAutoRefresh();
            Toast.info('已启用自动刷新');
        } else {
            btn.textContent = '启用';
            this._stopAutoRefresh();
            if (timerDisplay) timerDisplay.textContent = '已暂停';
            Toast.info('已暂停自动刷新');
        }
    }

    // ==================== 系统设置 ====================

    /**
     * 加载设置页面数据
     */
    async _loadSettingsData() {
        await Promise.allSettled([
            this._loadModelConfig(),
            this._loadAdvancedRagConfig(),
        ]);
    }

    /**
     * 加载模型配置到表单
     */
    async _loadModelConfig() {
        try {
            const data = await apiClient.getModelConfig();
            this._fillForm('form-settings-models', data);
        } catch (error) {
            Toast.error('加载模型配置失败');
        }
    }

    /**
     * 加载当前知识库的检索参数到详情设置表单
     */
    async _loadKbRetrievalConfig(kbId) {
        try {
            const data = await apiClient.getRetrievalConfig(kbId);
            this._fillForm('form-kb-retrieval', data);
        } catch (error) {
            // 如果后端不支持 per-kb, 回退到全局
            try {
                const global = await apiClient.getRetrievalConfig();
                this._fillForm('form-kb-retrieval', global);
            } catch (_) { /* ignore */ }
        }
    }

    /**
     * 加载当前知识库的分块参数到详情设置表单
     */
    async _loadKbChunkingConfig(kbId) {
        try {
            const data = await apiClient.getChunkingConfig(kbId);
            this._fillForm('form-kb-chunking', data);
        } catch (error) {
            try {
                const global = await apiClient.getChunkingConfig();
                this._fillForm('form-kb-chunking', global);
            } catch (_) { /* ignore */ }
        }
    }

    /**
     * 将数据填入表单的 input 控件（通过 data-field 匹配）
     */
    _fillForm(formId, data) {
        const form = document.getElementById(formId);
        if (!form) return;
        const inputs = form.querySelectorAll('[data-field]');
        inputs.forEach(el => {
            const field = el.dataset.field;
            if (data[field] === undefined || data[field] === null) return;
            if (el.type === 'checkbox') {
                el.checked = !!data[field];
            } else if (el.tagName === 'SELECT') {
                el.value = String(data[field]);
            } else {
                el.value = data[field];
            }
        });
    }

    /**
     * 从表单收集 data-field 对应的字段值
     */
    _collectForm(formId) {
        const form = document.getElementById(formId);
        if (!form) return {};
        const result = {};
        const elements = form.querySelectorAll('[data-field]');
        elements.forEach(el => {
            const field = el.dataset.field;
            if (el.type === 'checkbox') {
                result[field] = el.checked;
            } else if (el.tagName === 'SELECT') {
                result[field] = el.value;
            } else {
                let value = el.value.trim();
                if (el.type === 'number' && value !== '') {
                    value = el.step && el.step.includes('.') ? parseFloat(value) : parseInt(value, 10);
                }
                result[field] = value;
            }
        });
        return result;
    }

    /**
     * 绑定设置表单的保存事件
     */
    _bindSettingsForms() {
        const modelsForm = document.getElementById('form-settings-models');
        if (modelsForm) {
            modelsForm.addEventListener('submit', async (e) => {
                e.preventDefault();
                try {
                    const params = this._collectForm('form-settings-models');
                    await apiClient.updateModelConfig(params);
                    Toast.success('模型配置已保存');
                } catch (error) {
                    Toast.error('保存模型配置失败: ' + error.message);
                }
            });
        }

        // 高级 RAG 配置表单
        const advRagForm = document.getElementById('form-settings-advanced-rag');
        if (advRagForm) {
            advRagForm.addEventListener('submit', async (e) => {
                e.preventDefault();
                try {
                    const params = this._collectForm('form-settings-advanced-rag');
                    await apiClient.updateAdvancedRagConfig(params);
                    // 检查是否修改了索引相关参数，提示需重建索引
                    const indexFields = [
                        'enable_parent_child_chunking', 'parent_chunk_size', 'child_chunk_size', 'child_chunk_overlap',
                        'chunking_method', 'enable_quality_filter', 'quality_filter_threshold',
                        'enable_chunk_denoise', 'enable_chunk_dedup', 'chunk_dedup_threshold', 'semantic_similarity_threshold',
                    ];
                    const touchedIndex = indexFields.some(f => params[f] !== undefined);
                    if (touchedIndex) {
                        Toast.success('高级 RAG 配置已保存。索引相关参数需重建索引后生效！');
                    } else {
                        Toast.success('高级 RAG 配置已保存');
                    }
                } catch (error) {
                    Toast.error('保存高级 RAG 配置失败: ' + error.message);
                }
            });
        }

        const loadAdvRagBtn = document.getElementById('btn-load-advanced-rag');
        if (loadAdvRagBtn) {
            loadAdvRagBtn.addEventListener('click', () => this._loadAdvancedRagConfig());
        }

        const persistBtn = document.getElementById('btn-persist-settings');
        if (persistBtn) {
            persistBtn.addEventListener('click', async () => {
                try {
                    const result = await apiClient.persistSettings();
                    Toast.success(result.message || '配置已保存到文件');
                } catch (error) {
                    Toast.error('持久化失败: ' + error.message);
                }
            });
        }
    }

    /**
     * 加载高级 RAG 配置到表单
     */
    async _loadAdvancedRagConfig() {
        try {
            const data = await apiClient.getAdvancedRagConfig();
            this._fillForm('form-settings-advanced-rag', data);
        } catch (error) {
            // 后端可能未升级，静默忽略
            console.warn('加载高级 RAG 配置失败:', error.message);
        }
    }
}

// ==================== 应用启动 ====================
let app;

document.addEventListener('DOMContentLoaded', () => {
    app = new RAGApp();
    app.init();
});
