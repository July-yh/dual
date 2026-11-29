from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, TEMPERATURE


class LLMClient:
    """OpenAI 兼容接口调用。API Key 从 .env 读取，禁止写死到代码。"""

    def __init__(self, api_key=None, base_url=None, model=None):
        self.api_key = api_key or LLM_API_KEY
        self.base_url = base_url or LLM_BASE_URL
        self.model = model or LLM_MODEL
        self.available = bool(self.api_key and self.base_url and self.model)
        self.client = None
        self.unavailable_reason = ""
        if self.available:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            except ImportError:
                self.available = False
                self.unavailable_reason = "未安装 openai 依赖"

    def generate(self, prompt, system_prompt=None):
        if not self.available:
            raise ValueError(
                f"LLM 当前不可用（{self.unavailable_reason or '未配置连接参数'}）。"
                "普通数据查询可继续使用；如需生成大模型报告，请根据 .env.example 配置本地或远程的 OpenAI 兼容接口。"
            )
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt or (
                        "你是严谨的交通安全风险分析助手。必须基于给定数据、模型结果、"
                        "SHAP解释和知识库进行分析，不得编造未提供事实。"
                    )
                },
                {"role": "user", "content": prompt},
            ],
            temperature=TEMPERATURE,
        )
        return completion.choices[0].message.content

    def chat(self, user_input, history=None):
        if not self.available:
            return (
                "当前未配置 LLM_API_KEY，因此无法进行自由大模型对话。"
                "但你仍可以输入“街道 日期区间”查询原始数据，例如：东华门街道 2020-11-01~2020-11-07。"
            )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是北京市城六区事故风险分析项目助手。用户可以与你自由交流，"
                    "也可以查询街道原始数据或要求生成事故风险报告。回答要简洁、专业。"
                ),
            }
        ]
        if history:
            messages.extend(history[-10:])
        messages.append({"role": "user", "content": user_input})
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=TEMPERATURE,
        )
        return completion.choices[0].message.content
