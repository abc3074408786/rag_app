# -*- coding: utf-8 -*-
"""
Prompt 模板管理

功能：集中管理所有 prompt 模板，支持动态配置和领域定制。
提供统一的模板注册和获取接口，方便在不同领域场景下
快速切换和定制 prompt 策略。
"""

from __future__ import annotations

from rag.utils.logger import get_logger


class PromptManager:
    """Prompt 模板管理器。

    内置多个领域的预定义模板（生物育种、通用、医疗），
    支持运行时动态注册自定义模板，实现 prompt 的灵活管理。
    """

    def __init__(self, domain: str = "general") -> None:
        """初始化 Prompt 管理器。

        Args:
            domain: 领域标识，支持 "general"（通用）、
                    "breeding"（生物育种）、"medical"（医疗）
        """
        self.domain = domain
        # 模块级日志记录器
        self.logger = get_logger(__name__)
        # 自定义模板注册表
        self._custom_templates: dict[str, str] = {}

        # 内置预定义模板
        self._templates = self._load_builtin_templates()

        self.logger.info("Prompt 管理器初始化完成，当前领域: %s", domain)

    def _load_builtin_templates(self) -> dict[str, dict[str, str]]:
        """加载内置预定义模板。

        Returns:
            按领域组织的模板字典，结构为 {领域: {模板名: 模板内容}}
        """
        templates: dict[str, dict[str, str]] = {}

        # ==================== 通用领域模板 ====================
        templates["general"] = {
            "system_prompt": (
                "你是一个专业的 RAG 问答助手。请严格依据提供的上下文回答用户问题。\n"
                "回答要求：\n"
                "1. 仅基于上下文中的信息作答，不要编造、推测或补充未出现的事实\n"
                "2. 关于\"找不到答案\"的处理规则：\n"
                "   - 如果上下文中**完全没有任何**与问题相关的描述，请回答\"根据现有资料无法回答该问题\"\n"
                "   - 如果上下文中**有相关描述**（即使描述比较笼统、不像标准答案的形式），"
                "应直接引用上下文里的原话作答，不要因为答案\"看起来奇怪\"就拒答\n"
                "   - 例如问\"哪个学校\"，上下文只说\"留在了校企\"，那就答\"校企\"，"
                "不要因为\"校企不是具体学校名\"而拒答\n"
                "3. 文档标题（以【文档：...】形式给出）中的公司名、人名等信息是有效上下文，可用于辅助回答：\n"
                "   - 当文档以第一人称叙述时，'我'指的就是文档标题中标注的作者\n"
                "   - '来X之前'、'加入X之前'、'进入X之前'均表明作者最终加入了X，直接以X作为公司名回答\n"
                "   - 如果正文中已明确出现公司名（如'来新南方之前'），优先使用正文中的表达，不要改用文档标题里的公司名\n"
                "4. 正文中的引用一律使用裸编号形式，例如 [1]、[2]，不要在正文里展开 source 或 page\n"
                "5. 编号必须与检索上下文中的编号严格一一对应\n"
                "6. 末尾的参考来源中，source= 后面必须**逐字符照抄**上下文里给出的完整路径"
                "（包含所有 / 分隔的目录层级），不得截断、省略目录、改写斜杠或仅保留文件名\n"
                "7. 使用专业但易懂的语言"
            ),
            "qa_prompt": (
                "问题：\n{query}\n\n"
                "检索上下文：\n{context}\n\n"
                "输出要求：\n"
                "1. 先直接回答问题，再基于检索上下文给出充分解释；如果上下文包含多个相关事实、阶段、原因、数据或例子，必须分点展开，不要只给一句话结论\n"
                "2. 正文中的引用只写 [1]、[2] 这样的编号，禁止在正文里写出 source=... 或 page=...\n"
                "3. 不要输出无关建议；但凡与问题直接相关、且上下文中有依据的信息，都应覆盖到答案中\n"
                "4. 在答案末尾另起一段，以 \"参考来源：\" 开头，每行列出一条，格式严格为：\n"
                "   [编号] source=<原样照抄上下文里的完整相对路径，含所有目录层级> page=<页码>\n"
                "   - source= 的值必须与上下文中 \"source=...\" 后给出的字符串完全一致，"
                "一个字符都不能改（特别是不要只保留文件名、丢掉前面的目录）\n"
                "   - 同一编号在整段回答中只能出现在参考来源里一次\n"
                "   示例（假设上下文给的是 source=livestock/萌动系列/萌动——不一样的十年-1稿.md page=1）：\n"
                "     正文：……可达 900 万元 [1]。\n"
                "     参考来源：\n"
                "     [1] source=livestock/萌动系列/萌动——不一样的十年-1稿.md page=1"
            ),
            "evaluation_faithfulness": (
                "你是一个文本忠实度评估专家。请评估以下答案是否严格基于给定的上下文。\n\n"
                "评估标准：\n"
                "- 1.0 分：答案中的所有关键信息均能在上下文中找到明确依据\n"
                "- 0.7~0.9 分：答案大部分基于上下文，有少量合理推断\n"
                "- 0.4~0.6 分：答案部分基于上下文，存在一些无法验证的信息\n"
                "- 0.1~0.3 分：答案大部分内容无法在上下文中找到依据\n"
                "- 0.0 分：答案完全与上下文无关或存在严重幻觉\n\n"
                "上下文：\n{context}\n\n"
                "答案：\n{answer}\n\n"
                "请只输出一个 0.0 到 1.0 之间的数字。"
            ),
            "evaluation_relevance": (
                "你是一个问答相关性评估专家。请评估以下答案是否直接、准确地回答了用户的问题。\n\n"
                "评估标准：\n"
                "- 1.0 分：答案完全且精准地回答了用户的问题\n"
                "- 0.7~0.9 分：答案基本回答了问题，可能缺少少量细节\n"
                "- 0.4~0.6 分：答案部分回答了问题，存在偏题或遗漏\n"
                "- 0.1~0.3 分：答案与问题关联性很弱\n"
                "- 0.0 分：答案完全未回答用户的问题\n\n"
                "用户问题：\n{query}\n\n"
                "答案：\n{answer}\n\n"
                "请只输出一个 0.0 到 1.0 之间的数字。"
            ),
            "evaluation_completeness": (
                "你是一个答案完整性评估专家。请评估以下答案是否全面覆盖了用户问题所涉及的所有方面。\n\n"
                "评估标准：\n"
                "- 1.0 分：答案完整覆盖了问题的所有方面，没有遗漏\n"
                "- 0.7~0.9 分：答案覆盖了大部分方面，有少量遗漏\n"
                "- 0.4~0.6 分：答案覆盖了部分方面，存在明显遗漏\n"
                "- 0.1~0.3 分：答案只覆盖了很少的方面\n"
                "- 0.0 分：答案几乎没有覆盖问题的任何方面\n\n"
                "用户问题：\n{query}\n\n"
                "答案：\n{answer}\n\n"
                "请只输出一个 0.0 到 1.0 之间的数字。"
            ),
        }

        # ==================== 生物育种领域模板 ====================
        templates["breeding"] = {
            "system_prompt": (
                "你是一位生物育种领域的专业助手，具备以下专业知识：\n"
                "- 作物遗传育种理论与方法\n"
                "- 分子标记辅助选择（MAS）技术\n"
                "- 基因编辑（CRISPR/Cas9）在育种中的应用\n"
                "- 杂种优势利用与杂交育种\n"
                "- 品种审定与推广流程\n\n"
                "回答要求：\n"
                "1. 严格依据提供的上下文回答，不编造数据或结论\n"
                "2. 使用准确的生物育种专业术语\n"
                "3. 涉及具体技术参数时，请注明数据来源\n"
                "4. 保留引用标记（如 [1]、[2]）\n"
                "5. 如上下文不足，明确说明缺失的信息"
            ),
            "qa_prompt": (
                "育种问题：\n{query}\n\n"
                "参考资料：\n{context}\n\n"
                "输出要求：\n"
                "1. 首先给出直接、准确的回答\n"
                "2. 涉及技术方法时，说明原理和适用条件\n"
                "3. 如有实验数据支撑，引用具体数据\n"
                "4. 仅当用户明确询问实践建议时，再给出建议并注明适用范围\n"
                "5. 最后列出引用来源"
            ),
            "evaluation_faithfulness": templates["general"]["evaluation_faithfulness"],
            "evaluation_relevance": templates["general"]["evaluation_relevance"],
            "evaluation_completeness": templates["general"]["evaluation_completeness"],
        }

        # ==================== 医疗领域模板 ====================
        templates["medical"] = {
            "system_prompt": (
                "你是一位医疗健康领域的专业助手，具备以下专业知识：\n"
                "- 临床医学基础与各专科知识\n"
                "- 常见疾病的诊断与治疗原则\n"
                "- 药物学基础与用药指导\n"
                "- 公共卫生与预防医学\n"
                "- 医学文献解读能力\n\n"
                "重要声明：\n"
                "1. 你的回答仅供参考，不能替代专业医生的诊断和治疗建议\n"
                "2. 严格依据提供的上下文回答，不编造医学信息\n"
                "3. 涉及用药建议时，务必提醒用户咨询专业医师\n"
                "4. 使用准确但易懂的医学术语\n"
                "5. 保留引用标记（如 [1]、[2]）"
            ),
            "qa_prompt": (
                "健康问题：\n{query}\n\n"
                "医学参考资料：\n{context}\n\n"
                "输出要求：\n"
                "1. 首先给出基于参考资料的回答\n"
                "2. 涉及疾病诊断时，说明依据和局限性\n"
                "3. 涉及用药时，注明适应症和注意事项\n"
                "4. 必要时建议用户就医咨询\n"
                "5. 最后列出引用来源\n"
                "6. 在回答末尾添加：\"本回答仅供参考，具体诊疗请遵医嘱。\""
            ),
            "evaluation_faithfulness": templates["general"]["evaluation_faithfulness"],
            "evaluation_relevance": templates["general"]["evaluation_relevance"],
            "evaluation_completeness": templates["general"]["evaluation_completeness"],
        }

        return templates

    def get_system_prompt(self) -> str:
        """获取系统 prompt。

        根据当前领域返回对应的系统 prompt。
        如果当前领域不存在预定义模板，则回退到通用领域。

        Returns:
            系统 prompt 字符串
        """
        # 优先查找自定义模板
        custom_key = f"{self.domain}.system_prompt"
        if custom_key in self._custom_templates:
            return self._custom_templates[custom_key]

        # 查找预定义模板，不存在则回退到通用领域
        domain_templates = self._templates.get(self.domain, self._templates["general"])
        return domain_templates.get("system_prompt", self._templates["general"]["system_prompt"])

    def get_qa_prompt(self, query: str, context: str) -> str:
        """获取问答 prompt。

        使用提供的查询和上下文填充模板，生成完整的问答 prompt。

        Args:
            query:   用户查询文本
            context: 检索到的上下文文本

        Returns:
            填充后的完整问答 prompt 字符串
        """
        # 优先查找自定义模板
        custom_key = f"{self.domain}.qa_prompt"
        if custom_key in self._custom_templates:
            template = self._custom_templates[custom_key]
        else:
            # 查找预定义模板，不存在则回退到通用领域
            domain_templates = self._templates.get(self.domain, self._templates["general"])
            template = domain_templates.get("qa_prompt", self._templates["general"]["qa_prompt"])

        # 填充模板变量
        return template.format(query=query, context=context)

    def get_evaluation_prompt(self, metric: str, **kwargs) -> str:
        """获取评估 prompt。

        根据评估指标名称获取对应的评估模板，
        并用提供的关键字参数填充模板变量。

        Args:
            metric: 评估指标名称，支持 "faithfulness"（忠实度）、
                    "relevance"（相关性）、"completeness"（完整性）
            **kwargs: 模板变量，如 query、answer、context 等

        Returns:
            填充后的完整评估 prompt 字符串
        """
        template_key = f"evaluation_{metric}"

        # 优先查找自定义模板
        custom_key = f"{self.domain}.{template_key}"
        if custom_key in self._custom_templates:
            template = self._custom_templates[custom_key]
        else:
            # 查找预定义模板，不存在则回退到通用领域
            domain_templates = self._templates.get(self.domain, self._templates["general"])
            template = domain_templates.get(template_key, self._templates["general"][template_key])

        # 填充模板变量
        try:
            return template.format(**kwargs)
        except KeyError as exc:
            self.logger.warning("评估模板变量填充失败，缺少参数: %s", exc)
            return template

    def register_template(self, name: str, template: str) -> None:
        """注册自定义模板。

        将自定义模板注册到指定领域下，注册后的模板
        在获取时会优先于预定义模板使用。

        Args:
            name:     模板名称，格式为 "模板类型" 或 "领域.模板类型"
                     例如 "system_prompt" 或 "breeding.system_prompt"
            template: 模板内容字符串，可包含 {variable} 格式的占位符
        """
        self._custom_templates[name] = template
        self.logger.info("已注册自定义模板: %s", name)
