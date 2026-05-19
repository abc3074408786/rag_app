/**
 * RAG 生产级服务器 - UI 组件
 * 提供可复用的 UI 组件和辅助函数
 */

// ==================== Toast 通知组件 ====================
const Toast = {
    container: null,

    /**
     * 初始化 Toast 容器
     */
    init() {
        this.container = document.getElementById('toast-container');
    },

    /**
     * 显示 Toast 通知
     * @param {string} message - 消息内容
     * @param {'success'|'error'|'warning'|'info'} [type='info'] - 通知类型
     * @param {number} [duration=4000] - 显示时长（毫秒）
     */
    show(message, type = 'info', duration = 4000) {
        if (!this.container) this.init();

        // 图标 SVG
        const icons = {
            success: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#4caf50" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
            error: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#f44336" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
            warning: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ff9800" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
            info: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#4fc3f7" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
        };

        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.innerHTML = `
            <span class="toast-icon">${icons[type] || icons.info}</span>
            <span class="toast-message">${this._escapeHtml(message)}</span>
            <button class="toast-close">&times;</button>
        `;

        // 关闭按钮事件
        toast.querySelector('.toast-close').addEventListener('click', () => {
            this._dismiss(toast);
        });

        this.container.appendChild(toast);

        // 自动消失
        if (duration > 0) {
            setTimeout(() => this._dismiss(toast), duration);
        }

        return toast;
    },

    /**
     * 关闭 Toast
     * @param {HTMLElement} toast - Toast 元素
     */
    _dismiss(toast) {
        if (!toast || !toast.parentNode) return;
        toast.classList.add('toast-out');
        setTimeout(() => {
            if (toast.parentNode) {
                toast.parentNode.removeChild(toast);
            }
        }, 300);
    },

    /**
     * HTML 转义
     * @param {string} str - 原始字符串
     * @returns {string} 转义后的字符串
     */
    _escapeHtml(str) {
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    },

    // 快捷方法
    success(message, duration) { return this.show(message, 'success', duration); },
    error(message, duration) { return this.show(message, 'error', duration); },
    warning(message, duration) { return this.show(message, 'warning', duration); },
    info(message, duration) { return this.show(message, 'info', duration); },
};

// ==================== 加载状态组件 ====================
const Loading = {
    overlay: null,

    /**
     * 初始化
     */
    init() {
        this.overlay = document.getElementById('loading-overlay');
    },

    /**
     * 显示全局加载遮罩
     * @param {string} [text='加载中...'] - 加载提示文字
     */
    show(text = '加载中...') {
        if (!this.overlay) this.init();
        this.overlay.querySelector('span').textContent = text;
        this.overlay.classList.remove('hidden');
    },

    /**
     * 隐藏全局加载遮罩
     */
    hide() {
        if (!this.overlay) this.init();
        this.overlay.classList.add('hidden');
    },
};

// ==================== 表格排序组件 ====================
const TableSort = {
    /**
     * 初始化表格排序功能
     * @param {HTMLTableElement} table - 表格元素
     * @param {Function} [onSort] - 排序回调函数
     */
    init(table, onSort) {
        const headers = table.querySelectorAll('th[data-sort]');
        headers.forEach(th => {
            th.classList.add('sortable');
            th.addEventListener('click', () => {
                const field = th.dataset.sort;
                const currentDir = th.classList.contains('sort-asc') ? 'asc' :
                                   th.classList.contains('sort-desc') ? 'desc' : null;
                const newDir = currentDir === 'asc' ? 'desc' : 'asc';

                // 清除其他列的排序状态
                headers.forEach(h => {
                    h.classList.remove('sort-asc', 'sort-desc');
                });

                // 设置当前列排序状态
                th.classList.add(newDir === 'asc' ? 'sort-asc' : 'sort-desc');

                // 执行排序
                if (onSort) {
                    onSort(field, newDir);
                } else {
                    this._sortTable(table, field, newDir);
                }
            });
        });
    },

    /**
     * 对表格数据进行排序
     * @param {HTMLTableElement} table - 表格元素
     * @param {string} field - 排序字段
     * @param {'asc'|'desc'} direction - 排序方向
     */
    _sortTable(table, field, direction) {
        const tbody = table.querySelector('tbody');
        const rows = Array.from(tbody.querySelectorAll('tr'));

        // 获取字段对应的列索引
        const headers = Array.from(table.querySelectorAll('th'));
        const colIndex = headers.findIndex(h => h.dataset.sort === field);
        if (colIndex === -1) return;

        rows.sort((a, b) => {
            const aText = a.cells[colIndex]?.textContent?.trim() || '';
            const bText = b.cells[colIndex]?.textContent?.trim() || '';

            // 尝试数字比较
            const aNum = parseFloat(aText);
            const bNum = parseFloat(bText);
            if (!isNaN(aNum) && !isNaN(bNum)) {
                return direction === 'asc' ? aNum - bNum : bNum - aNum;
            }

            // 字符串比较
            const result = aText.localeCompare(bText, 'zh-CN');
            return direction === 'asc' ? result : -result;
        });

        // 重新插入排序后的行
        rows.forEach(row => tbody.appendChild(row));
    },
};

// ==================== Markdown 渲染组件 ====================
const Markdown = {
    /**
     * 配置 marked.js
     */
    init() {
        if (typeof marked !== 'undefined') {
            marked.setOptions({
                highlight: function(code, lang) {
                    if (typeof hljs !== 'undefined' && lang && hljs.getLanguage(lang)) {
                        try {
                            return hljs.highlight(code, { language: lang }).value;
                        } catch (e) {
                            // 忽略高亮错误
                        }
                    }
                    if (typeof hljs !== 'undefined') {
                        try {
                            return hljs.highlightAuto(code).value;
                        } catch (e) {
                            // 忽略高亮错误
                        }
                    }
                    return code;
                },
                breaks: true,
                gfm: true,
            });
        }
    },

    /**
     * 渲染 Markdown 文本为 HTML
     * @param {string} text - Markdown 文本
     * @returns {string} HTML 字符串
     */
    render(text) {
        if (typeof marked !== 'undefined') {
            return marked.parse(text);
        }
        // 简单的回退处理
        return text
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/\n/g, '<br>');
    },
};

// ==================== 弹窗组件 ====================
const Modal = {
    /**
     * 打开弹窗
     * @param {string} modalId - 弹窗元素 ID
     */
    open(modalId) {
        const modal = document.getElementById(modalId);
        if (modal) {
            modal.classList.remove('hidden');
            // 点击背景关闭
            const backdrop = modal.querySelector('.modal-backdrop');
            if (backdrop) {
                backdrop.onclick = () => this.close(modalId);
            }
        }
    },

    /**
     * 关闭弹窗
     * @param {string} modalId - 弹窗元素 ID
     */
    close(modalId) {
        const modal = document.getElementById(modalId);
        if (modal) {
            modal.classList.add('hidden');
        }
    },
};

// ==================== 状态标签组件 ====================
const Badge = {
    /**
     * 根据状态值创建状态标签 HTML
     * @param {string} status - 状态值
     * @returns {string} HTML 字符串
     */
    fromStatus(status) {
        const statusMap = {
            // 索引任务状态
            'queued': { text: '排队中', class: 'badge-warning' },
            'pending': { text: '等待中', class: 'badge-warning' },
            'running': { text: '运行中', class: 'badge-info' },
            'succeeded': { text: '已完成', class: 'badge-success' },
            'completed': { text: '已完成', class: 'badge-success' },
            'failed': { text: '失败', class: 'badge-error' },
            'cancelled': { text: '已取消', class: 'badge-default' },
            // 知识库状态
            'empty': { text: '空', class: 'badge-default' },
            'indexing': { text: '索引中', class: 'badge-info' },
            'ready': { text: '就绪', class: 'badge-success' },
            'error': { text: '异常', class: 'badge-error' },
            // 通用状态
            'online': { text: '在线', class: 'badge-success' },
            'offline': { text: '离线', class: 'badge-error' },
            'healthy': { text: '健康', class: 'badge-success' },
            'unhealthy': { text: '异常', class: 'badge-error' },
            'degraded': { text: '降级', class: 'badge-warning' },
            'unknown': { text: '未知', class: 'badge-default' },
        };

        const config = statusMap[status] || { text: status, class: 'badge-default' };
        return `<span class="badge ${config.class}">${config.text}</span>`;
    },

    /**
     * 创建自定义标签
     * @param {string} text - 标签文字
     * @param {string} [type='default'] - 标签类型
     * @returns {string} HTML 字符串
     */
    create(text, type = 'default') {
        return `<span class="badge badge-${type}">${text}</span>`;
    },
};

// ==================== 工具函数 ====================
const Utils = {
    /**
     * 格式化时间戳
     * @param {string|number|Date} timestamp - 时间戳
     * @returns {string} 格式化后的时间字符串
     */
    formatTime(timestamp) {
        if (!timestamp) return '--';
        try {
            const date = new Date(timestamp);
            if (isNaN(date.getTime())) return timestamp;
            const now = new Date();
            const diff = now - date;

            // 小于 1 分钟
            if (diff < 60000) {
                return '刚刚';
            }
            // 小于 1 小时
            if (diff < 3600000) {
                return `${Math.floor(diff / 60000)} 分钟前`;
            }
            // 小于 24 小时
            if (diff < 86400000) {
                return `${Math.floor(diff / 3600000)} 小时前`;
            }
            // 超过 24 小时，显示日期时间
            const year = date.getFullYear();
            const month = String(date.getMonth() + 1).padStart(2, '0');
            const day = String(date.getDate()).padStart(2, '0');
            const hours = String(date.getHours()).padStart(2, '0');
            const minutes = String(date.getMinutes()).padStart(2, '0');
            const seconds = String(date.getSeconds()).padStart(2, '0');
            return `${year}-${month}-${day} ${hours}:${minutes}:${seconds}`;
        } catch (e) {
            return timestamp;
        }
    },

    /**
     * 格式化持续时间
     * @param {number} seconds - 秒数
     * @returns {string} 格式化后的时间字符串
     */
    formatDuration(seconds) {
        if (seconds == null || isNaN(seconds)) return '--';
        if (seconds < 1) return `${Math.round(seconds * 1000)}ms`;
        if (seconds < 60) return `${seconds.toFixed(1)}s`;
        const mins = Math.floor(seconds / 60);
        const secs = Math.round(seconds % 60);
        return `${mins}m ${secs}s`;
    },

    /**
     * 格式化数字（添加千分位）
     * @param {number} num - 数字
     * @returns {string} 格式化后的字符串
     */
    formatNumber(num) {
        if (num == null || isNaN(num)) return '--';
        return num.toLocaleString('zh-CN');
    },

    /**
     * 截断文本
     * @param {string} text - 原始文本
     * @param {number} [maxLength=50] - 最大长度
     * @returns {string} 截断后的文本
     */
    truncate(text, maxLength = 50) {
        if (!text) return '--';
        if (text.length <= maxLength) return text;
        return text.substring(0, maxLength) + '...';
    },

    /**
     * HTML 转义
     * @param {string} str - 原始字符串
     * @returns {string} 转义后的字符串
     */
    escapeHtml(str) {
        if (!str) return '';
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    },

    /**
     * 生成短 ID（从长 ID 中提取）
     * @param {string} id - 完整 ID
     * @returns {string} 短 ID
     */
    shortId(id) {
        if (!id) return '--';
        if (id.length <= 8) return id;
        return id.substring(0, 8);
    },

    /**
     * 防抖函数
     * @param {Function} fn - 要防抖的函数
     * @param {number} [delay=300] - 延迟时间（毫秒）
     * @returns {Function} 防抖后的函数
     */
    debounce(fn, delay = 300) {
        let timer = null;
        return function (...args) {
            if (timer) clearTimeout(timer);
            timer = setTimeout(() => fn.apply(this, args), delay);
        };
    },

    /**
     * 节流函数
     * @param {Function} fn - 要节流的函数
     * @param {number} [delay=1000] - 间隔时间（毫秒）
     * @returns {Function} 节流后的函数
     */
    throttle(fn, delay = 1000) {
        let lastCall = 0;
        return function (...args) {
            const now = Date.now();
            if (now - lastCall >= delay) {
                lastCall = now;
                fn.apply(this, args);
            }
        };
    },
};

// ==================== 状态指示器组件 ====================
const StatusIndicator = {
    /**
     * 更新状态指示器
     * @param {HTMLElement} element - 状态指示器容器元素
     * @param {'online'|'offline'|'warning'|'checking'} status - 状态
     * @param {string} [text] - 状态文本（可选，不提供则自动生成）
     */
    update(element, status, text) {
        if (!element) return;

        const dot = element.querySelector('.status-dot');
        const textEl = element.querySelector('.status-text');

        // 清除旧状态类
        element.classList.remove('online', 'offline', 'warning', 'error', 'success', 'checking');
        if (dot) {
            dot.classList.remove('online', 'offline', 'warning', 'error', 'success', 'checking');
        }

        // 设置新状态
        const statusTextMap = {
            online: text || '在线',
            offline: text || '离线',
            warning: text || '警告',
            error: text || '错误',
            success: text || '正常',
            checking: text || '检测中',
        };

        const dotStatus = status === 'success' ? 'success' : status;
        element.classList.add(status === 'success' ? 'online' : status);
        if (dot) dot.classList.add(dotStatus);
        if (textEl) textEl.textContent = statusTextMap[status] || text || status;
    },
};
