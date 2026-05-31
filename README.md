# 📚 《Prompt Engineering for Generative AI》学习仓库  
> 作者：James Phoenix & Mike Taylor  
> 学习状态：进行中 | 预计完成：2026年5月  
> 当前进度：第1、2，3，4章 ✅ 已完成核心知识点梳理 | 剩余6章  
> 个人基础：已系统学习《Hands-On Machine Learning with Scikit-Learn、Keras、TensorFlow》，具备完整机器学习、深度学习、神经网络与模型训练底层基础，为LLM与AI应用开发筑牢理论功底。  
>  
> 注：本书代码为旧版示例，第三方库 / 海外API更新迭代快、且存在网络与地区服务限制；学习以**原理、逻辑、架构思路**为主，不强行本地复现原版代码；后续实操项目统一替换为**国内大模型 + 开源向量库**落地。  
> **国内大模型替代方案**：可使用**智谱 AI（ChatZhipuAI）或通义千问 API**，通过 LangChain 无缝调用，无需 OpenAI API Key。

---  
  
## 🎯 学习目标  
- 掌握跨模型通用的5大提示词核心原则（第1章已完成初步掌握）  
- 熟练运用LangChain构建文本生成工作流，适配**国内外主流大模型**完成提示词工程落地  
- 掌握图像生成（Midjourney/Stable Diffusion）提示词工程，理解不同生成模型的提示设计差异  
- 理解RAG检索增强生成与AI智能体Agents实现逻辑，结合开源向量数据库优化上下文召回与生成效果  
- 沉淀可复用提示词模板库（文本/图像/代码场景），独立完成**可落地AI应用实战项目** 
- 依托已有机器学习/深度学习基础，打通「底层模型原理 → 提示工程 → LLM应用 → RAG → AI智能体」完整链路，具备AI应用工程师实习上岗能力  
  
---  
  
## 📊 全书学习进度追踪  
| 章节   | 标题                                                             | 学习状态  | 笔记链接                                                                   | 补充说明                                  | **备注**    |
| ---- | -------------------------------------------------------------- | ----- | ---------------------------------------------------------------------- | ------------------------------------- | --------- |
| 第1章  | The Five Principles of Prompting                               | ✅ 已完成 | [[Chapter1 The Five Principles of Prompting]]                          | 掌握五大通用提示原则，建立标准化Prompt设计思维            |           |
| 第2章  | Introduction to Large Language Models                          | ✅ 已完成 | [[Chapter2 Introduction to Large Language Models for Text Generation]] | 结合深度学习基础，吃透LLM、Transformer、词向量与主流模型生态 |           |
| 第3章  | Standard Practices for Text Generation with ChatGPT            | ✅ 已完成 | [[Chapter3 Standard Practices for Text Generation with ChatGPT]]        | 学习文本生成规范、结构化输出范式，通用适配各类大模型            |           |
| 第4章  | Advanced Techniques for Text Generation with LangChain         | ✅ 已完成 | [[Chapter4 Advanced Techniques for  Text Generation with LangChain]]   | 学习LangChain工作流编排，实现复杂任务拆解与链式调用        |           |
| 第5章  | Vector Databases with FAISS and Pinecone                       | ✅ 已完成 | [[Chapter5 Vector Databases with FAISS and Pinecone]]                  | 理解向量库与嵌入原理，实操替换为FAISS/Milvus等开源方案     |           |
| 第6章  | Autonomous Agents with Memory and Tools                        | ⚠️已放弃 | [[Chapter6 Autonomous Agents with Memory and Tools]]                   | 学习AI智能体规划、记忆机制、工具调用核心逻辑               | 本章技术过旧已放弃 |
| 第7章  | Introduction to Diffusion Models for Image Generation          | ⏳ 未开始 | [[Chapter7 Introduction to Diffusion Models for Image Generation]]     | 扩散模型基础原理，衔接后续AI绘画提示工程                 |           |
| 第8章  | Standard Practices for Image Generation with Midjourney        | ⏳ 未开始 | 待创建                                                                    | 掌握文生图提示结构、风格控制、构图与参数技巧                |           |
| 第9章  | Advanced Techniques for Image Generation with Stable Diffusion | ⏳ 未开始 | 待创建                                                                    | 进阶图生图、局部重绘、模型微调适配提示思路                 |           |
| 第10章 | Building AI-Powered Applications                               | ⏳ 未开始 | 待创建                                                                    | 整合全书知识，端到端搭建可落地AI应用项目                 |           |
  
---  
  
## 📂 核心资料索引  
- 📖 主教材：《Prompt Engineering for Generative AI》  
- 🔗 拓展资料：  
  - [[提示词模板合集]]（文本/图像/代码场景可复用工业级模板）  
  - [[实战项目记录]]（RAG、AI Agent 等落地项目，基于国内大模型与开源组件搭建）  
  - [[问题与答疑]]（学习过程中的疑问、知识点梳理与踩坑解决方案）  
  - [[大模型提示词官方指南补充]]（提炼通用提示规范，适配全模型复用）  
  - 海外官方资料仅作原理参考，实操优先采用国内开源技术栈  
  
---  
  
## 💡 学习心得与反思  
> 按时间记录关键感悟、踩坑经验与能力成长  
- 2026-05-01：**学完第1章**，建立工业级Prompt标准化设计思维，理解五大提示原则底层逻辑；纠正以往随意提问、方向模糊、无格式约束的问题，学会用角色、示例、格式约束提升输出稳定性。  
- **2025-05-02**：**学完第2章**，依托已有深度学习基础，快速理解Transformer架构、词向量、自回归生成与主流大模型演进脉络，打通从底层模型到应用层的认知链路。  
- **2025-05-09**: **学完第 3 章**，系统掌握列表 / 层级大纲生成、正则解析、JSON/YAML 结构化输出、文本分块、滑动窗口、Token 计数、情感分类、角色提示、元提示、幻觉规避等工业级提示工程标准技法，可直接用于日常 LLM 开发与 RAG 预处理。
- **2025-05-19**：**学完第4章**，掌握 LangChain 核心组件与 LCEL 链式编程思想，能够用文档加载器、文本分割器处理多源异构数据，通过任务分解与提示链构建复杂生成流程，熟练运用 itemgetter、RunnableParallel 串联子链，理解 Stuff / Refine / Map‑Reduce / Map‑ReRank 四种文档摘要策略，为生产级 RAG 与多步推理应用打下工程基础。
- **2025-05-22**：**学完第5章**，深入理解向量数据库与嵌入技术原理，掌握RAG核心流程（文档分块→向量化→索引→相似检索→上下文注入）；能够用FAISS实现本地向量存储与检索，用Pinecone完成托管向量数据库的建索引、批量upsert、元数据过滤与查询；学会自查询检索器（SelfQueryRetriever）自动从自然语言中提取元数据过滤条件，了解集成检索、父文档检索、时间加权检索等替代机制，明确向量搜索在控制成本、降低幻觉、突破上下文限制中的工程价值。
- 2025-05-09：掌握任务拆分、多轮思考、链式调用等核心思想，可迁移应用到LangChain、RAG与AI Agent项目开发中，为后续实战落地铺垫基础。  
  
---  
  
## 🏷️ 标签速查  
点击标签可快速筛选笔记：  
- `#prompt-engineering` 提示词工程核心  
- `#five-principles` 五大提示核心原则  
- `#LLM基础` 大语言模型理论与生态  
- `#LangChain` LLM工作流与应用编排  
- `#图像生成` Midjourney / Stable Diffusion 提示工程  
- `#RAG` 检索增强生成与向量应用  
- `#AI-Agent` 智能体规划、记忆与工具调用  
- `#AI应用工程师` 求职技术栈沉淀  
- `#机器学习基础` 已有深度学习理论打底  
  
---
