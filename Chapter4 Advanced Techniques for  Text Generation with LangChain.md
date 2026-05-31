[[Chapter3 Standard Practices for Text Generation with ChatGPT]]
# Chapter 4：Advanced Techniques for Text Generation ith LangChain

> Book：《Prompt Engineering for Generative AI》 
> Chapter goal: 
 The goal of Chapter 4 is to equip readers with advanced LangChain techniques for text generation, including data connection (document loaders, text splitters), task decomposition, prompt chaining, sequential chains, and document chain strategies (stuff, refine, map reduce, map re‑rank), enabling them to build complex, modular, and scalable LLM workflows.
 --- 

# Overview of the core of this chapter
 Summarize this chapter in one sentence： 
Chapter 4 introduces advanced LangChain techniques for text generation, covering data connection, text splitters, task decomposition, prompt chaining, sequential chains, and document chain strategies (stuff, refine, map reduce, map re‑rank) to build complex, modular LLM workflows.


---


## Introduction to LangChain

**Purpose**  
LangChain is an open‑source framework (Python/TypeScript) that simplifies building applications with LLMs. It addresses complex tasks such as:
- Handling long context (e.g., summarizing an entire book).
- Chaining sequential LLM inputs/outputs (e.g., creating a book story with characters, plot, world‑building).
- Performing complex reasoning (e.g., LLM agents for personal fitness goals).

**Two core enhancements**  
- **Data awareness** – seamless connection between language models and external data sources.  
- **Agency** – equipping models to interact with and influence their environment.
![[Figure 4-1. The major modules of the LangChain LLM framework.png]]
**Six major modules** (Figure 4‑1)  
- **Model I/O** – input/output operations with the model.  
- **Retrieval** – fetching relevant text for the LLM.  
- **Chains** (runnables) – sequences of LLM operations or function calls.  
- **Agents** – decide which tools to use based on high‑level directives.  
- **Memory** – persists state between chain runs.  
- **Callbacks** – run additional code on specific events (e.g., token generation).

**Benefit**  
LangChain abstracts away differences between model APIs (OpenAI, Anthropic, Vertex AI, BedrockChat), allowing you to experiment without rewriting prompts or code.

---

## Environment Setup

**Installation**  
- `pip install langchain langchain-openai`  
- or `conda install -c conda-forge langchain langchain-openai`  
- Full book dependencies from `requirements.txt` on GitHub.

**Virtual environment (recommended)**  
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**API key**  
- Set environment variable `OPENAI_API_KEY` or use `python-dotenv`.  
- For prototyping, pass key directly:  
  ```python
  from langchain_openai.chat_models import ChatOpenAI
  chat = ChatOpenAI(api_key="your_key")
  ```

---

## Chat Models

**Core concept**  
Chat models (e.g., GPT‑4) use messages instead of raw text. In LangChain, messages are:
- **SystemMessage** – instructions to guide the AI’s behaviour.
- **HumanMessage** – user input (question, command, etc.).
- **AIMessage** – the model’s response.

**Example (joke generator)**  

```python
from dotenv import load_dotenv  
import os  
from langchain_community.chat_models import ChatZhipuAI  
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  
  
load_dotenv()  
ZHIPUAI_API_KEY = os.getenv("ZHIPUAI_API_KEY")  
  
chat = ChatZhipuAI(  
    model="glm-4",  
    api_key=ZHIPUAI_API_KEY,    temperature=0.5  
)  
  
messages = [  
    SystemMessage(content='Act as a senior software engineer at a startup company'),  
    HumanMessage(content='Please can you provide a funny joke about software engineers?')  
]  
  
response = chat.invoke(input=messages)  
print(response.content)
```
 
**Key points**  
- Use `SystemMessage` for explicit directions – OpenAI models pay special attention to it.  
- Output is always an `AIMessage` (access content via `.content`).  
- Legacy call: `chat(message=messages)` but `.invoke()` is preferred.

---

Tags: `#langchain` `#chat-models` `#prompt-engineering` `#llm`


## Streaming Chat Models

- **What it is** – returning responses character by character (as seen in ChatGPT).  
- **How to use** – `chat.stream(messages)` yields chunks of the message sequentially.  
- **Example**:
  ```python
  for chunk in chat.stream(messages):
      print(chunk.content, end="", flush=True)
  ```
- **Benefits** – reduces perceived latency, improves interactivity (users see text as it generates).  
- **Challenge** – parsing outputs while they are still streaming can be complex.

---

## Creating Multiple LLM Generations

- **Use case** – generating multiple different responses (e.g., social media posts, variations).  
- **Method** – use `.batch()` with a **list of message lists**.  
  ```python
  synchronous_llm_result = chat.batch([messages, messages])
  ```
- **Output** – a list of `AIMessage` objects (each a different generation).  
- **Parallelism** – `batch()` can be configured with `RunnableConfig(max_concurrency=n)` to control concurrency.  
- **Async versions** – `.ainvoke()`, `.abatch()` for more efficient/asynchronous workflows.

---

## LangChain Prompt Templates

- **Problem with hardcoded strings** – not scalable, no validation, no reuse.  
- **What prompt templates do** – define a template string with placeholders, then fill them in.  
- **Advantages over f‑strings**:
  - Validate prompt inputs.
  - Compose multiple prompts together.
  - Inject k‑shot examples via custom selectors.
  - Save/load prompts from `.yml` or `.json`.
  - Create custom templates that run extra logic at creation time.

- **Simple f‑string alternative** (not recommended for production):
  ```python
  prompt = f"What is the best way to learn coding in {language}?"
  ```

---

## LangChain Expression Language (LCEL)

- **Core operator** – `|` (pipe) chains together components (runnables).  
- **Analogy** – Unix pipe: output of one component becomes input of the next.  
- **Example**:
  ```python
  chain = prompt | model
  ```
- **Order matters** – `prompt | model` works; `model | prompt` will error because model output is not compatible as prompt input.

- **Practical example** – business name generator:
  ```python
from langchain_ollama import ChatOllama  
from langchain_core.prompts import (SystemMessagePromptTemplate,ChatPromptTemplate)  
  
template = """  
You are a creative consultant brainstorming names for businesses.  
  
You must follow the following principles:  
{principles}  
  
Please generate a numerical list of five catchy names for a start-up in the  
{industry} industry that deals with {context}?  
  
Here is an example of the format:  
  
1. Name1  
2. Name2  
3. Name3  
4. Name4  
5. Name5  
"""  
  
model = ChatOllama(  
    model = 'deepseek-r1:1.5b',  
    temperature = 0.7  
)  
system_prompt = SystemMessagePromptTemplate.from_template(template)  
chat_prompt = ChatPromptTemplate.from_messages([system_prompt])  
  
chain = chat_prompt | model  
  
result = chain.invoke({  
    "industry": "medical",  
    "context":'''creating AI solutions by automatically summarizing patient records''',  
    "principles":'''1. Each name should be short and easy to remember. 2. Each name should be easy to pronounce. 3. Each name should be unique and not already taken by another company.'''  
})  
print(result.content)
  ```
- **Output** – e.g., numbered list of business names.

- **Key takeaway** – LCEL enables clean, modular, and composable prompt‑to‑model pipelines with automatic input/output passing.

---

Tags: `#langchain` `#streaming` `#batch` `#prompt-templates` `#lcel` `#prompt-engineering`


## Using PromptTemplate with Chat Models

- LangChain provides a **`PromptTemplate`** class that requires `input_variables` and a `template` string.
- This template can be wrapped inside a **`SystemMessagePromptTemplate`** to be used with chat models.
- Example: a translation prompt
  ```python
from langchain_core.prompts import PromptTemplate  
from langchain_core.prompts import SystemMessagePromptTemplate  
from langchain_ollama import ChatOllama  
  
prompt = PromptTemplate(  
    template='''You are a helpful assistant that translates {input_language} to {output_language}.''',  
    input_variables=['input_language','output_language'],  
)  
system_message_prompt = SystemMessagePromptTemplate(prompt=prompt)  
chat = ChatOllama(  
    model = 'deepseek-r1:1.5b',  
    temperature = 0.7  
)  
chat.invoke(system_message_prompt.format_messages(  
    input_language='English',  
    output_language = 'French'  
))
  ```
- The output is an `AIMessage` containing the translated system prompt.

---

## Output Parsers

**Purpose** – Automatically parse structured data from LLM string responses, avoiding manual regex.

### Types of Output Parsers
- **List parser** – returns comma‑separated list.
- **Datetime parser** – parses into datetime objects.
- **Enum parser** – maps strings to enum values.
- **Auto‑fixing parser** – wraps another parser; if it fails, calls an LLM to fix errors.
- **Pydantic (JSON) parser** – parses LLM output into JSON conforming to a Pydantic schema (most flexible).
- **Retry parser** – retries a failed parse.
- **Structured output parser** – returns multiple fields.
- **XML parser** – parses into XML format.

### Two Key Functions
- **`.get_format_instructions()`** – injects formatting instructions into the prompt.
- **`.parse(llm_output: str)`** – parses the LLM’s response into the desired structure.

### Example: Pydantic Parser with Business Names
```python
from langchain_core.prompts.chat import (  
    ChatPromptTemplate,  
    SystemMessagePromptTemplate,  
)  
from langchain_community.chat_models import ChatTongyi  
from langchain_core.output_parsers import PydanticOutputParser  
from pydantic.v1 import BaseModel, Field  
from typing import List  
from dotenv import load_dotenv  
import os  
  
load_dotenv()  
temperature = 0.0  
  
  
class BusinessName(BaseModel):  
    name: str = Field(description='The name of the business')  
    rating_score: float = Field(description='The rating score of the business. 0 is the worst, 10 is the best.')  
  
  
class BusinessNames(BaseModel):  
    names: List[BusinessName] = Field(description='A list of business names.')  
  
  
parser = PydanticOutputParser(pydantic_object=BusinessNames)  
  
principles = """  
- The name must be easy to remember.  
- Use the {industry} industry and Company context to create an effective name.  
- The name must be easy to pronounce.  
- You must only return the name without any other text or characters.  
- Avoid returning full stops, \n, or any other characters.  
- The maximum length of the name must be 10 characters.  
"""  
  
  
model = ChatTongyi(  
    model="qwen-turbo",  
    temperature=temperature  
)  
  
template = """Generate five business names for a new start-up company in the {industry} industry.  
You must follow the following principles: {principles}  
{format_instructions}  
"""  
  
system_message_prompt = SystemMessagePromptTemplate.from_template(template)  
chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt])  
  
# LCEL 链式调用  
prompt_and_model = chat_prompt | model  
  
result = prompt_and_model.invoke({  
    'principles': principles,  
    'industry': 'Data Science',  
    'format_instructions': parser.get_format_instructions(),  
})  
  
# 解析输出为结构化对象  
print(parser.parse(result.content))
```


- The chain now handles **prompt formatting → LLM call → parsing**.
- Output is a `BusinessNames` object (not raw string).

### Benefits
- No need for regex.
- Clean, Pythonic data validation.
- Enables flexible, generalizable APIs from LLM outputs.
- Works seamlessly with LCEL (`prompt | model | output_parser`).

### Caveats
- LLM outputs may not always follow the expected format → add error handling.
- JSON size and prompt reliability are limitations.

---

Tags: `#langchain` `#prompt-template` `#output-parsers` `#pydantic` `#lcel`



# LangChain Evals 

- **Purpose**: Measure prompt/response performance using evaluation metrics (evals). LangChain provides ready‑to‑use evaluators that can be logged to **LangSmith** (or alternatives like Weights & Biases) for debugging, monitoring, and testing.

- **Broader use**: Evals are useful for identifying positive/negative retrieval examples and building fine‑tuning datasets, not just prompt testing.

- **Test cases**: Most evals rely on input‑output pairs with known correct answers. Reference answers can be created manually or generated by a smarter model (e.g., GPT‑4).

### Example Workflow: Transaction Classification

1. Use GPT‑4 to classify financial transactions (ground truth).
2. Evaluate smaller models (GPT‑3.5‑turbo, Mistral 8x7b / “mistral‑small”) against this ground truth.
3. If a smaller model achieves sufficient accuracy, you can save cost, reduce latency, or self‑host (Mistral is open‑source) to avoid sending sensitive data externally.

### Code Highlights (LangChain + Mistral)

- Define Pydantic models for structured output (`EnrichedTransactionInformation`).
- Build a LangChain chain with `ChatMistralAI`, prompt templates, and a `PydanticOutputParser`.
- Use a custom function to remove backslashes (common Mistral issue).
- Loop over transactions, invoke the chain, and store results.
- Compute accuracy via **exact string matching** (example gave Mistral 77.5%).

### Advanced Evaluators

LangChain’s value lies in standardised, tested advanced evaluators that use LLMs (e.g., GPT‑4):

| Evaluator | Description |
|-----------|-------------|
| `labeled_pairwise_string` | Compares two outputs, returns a reason and score (0.5 for tie, etc.). Useful for comparing prompts/models. |
| String distance (Levenshtein) | Fuzzy matching – counts single‑character edits needed. |
| Embedding distance | Uses vector similarity (semantic closeness) instead of exact match. |

- **Pairwise comparisons** provide reasoning, helping debug why one approach is favoured.

### Evaluate Quality – Key Takeaway

Without proper evaluation metrics, it’s hard to know if changes improve or harm results. Automating evals with smart models (GPT‑4) enables faster iteration without expensive manual review.

---

Tags: `#langchain` `#evals` `#evaluation` `#pairwise-comparison` `#mistral` `#gpt-4`



# OpenAI Function Calling

**Overview**  
Function calling is an alternative to output parsers. It uses fine‑tuned OpenAI models that can detect when a function should be called and return a structured JSON response containing the function name and arguments.

**Common use cases**  
- **Sophisticated chatbots** – schedule meetings, manage calendars.  
- **Natural language → API calls** – e.g., “Turn on the hallway lights” → `control_device(device, action)`.  
- **Structured data extraction** – define functions like `extract_contextual_data` or `search_database`.

## How It Works

1. **Define a function** (e.g., `schedule_meeting`) that performs the real action (mock‑up shown).
2. **Create a JSON schema** describing the function (name, description, parameters with types and required fields).
3. **Send a conversation** (user message) plus the function schema to the model.
4. **Model responds** with a `tool_calls` object containing the function name and arguments.
5. **Parse** the response, call the actual function, and append the result back to the conversation.
6. **Second model call** generates a user‑friendly summary.

## Example Code Skeleton

```python
from openai import OpenAI
import json

# 1. Define the actual function
def schedule_meeting(date, time, attendees):
    return {"event_id": "1234", "status": "success", ...}

# 2. JSON schema for the model
functions = [{
    "type": "function",
    "function": {
        "name": "schedule_meeting",
        "description": "Schedule a meeting at a given date/time with attendees",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "format": "date"},
                "time": {"type": "string", "format": "time"},
                "attendees": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["date", "time", "attendees"]
        }
    }
}]

# 3. User message
messages = [{"role": "user", "content": "Schedule a meeting on 2023-11-01 at 14:00 with Alice and Bob"}]

# 4. API call with function schema
response = client.chat.completions.create(model="gpt-3.5-turbo-1106", messages=messages, tools=functions)
response_message = response.choices[0].message

# 5. Parse and execute function call
if response_message.tool_calls:
    tool_call = response_message.tool_calls[0]
    function_name = tool_call.function.name
    function_args = json.loads(tool_call.function.arguments)
    function_response = schedule_meeting(**function_args)

    # Append function result to conversation
    messages.append({
        "role": "function",
        "name": function_name,
        "content": json.dumps(function_response)
    })

# 6. Second call for a natural language summary
second_response = client.chat.completions.create(model="gpt-3.5-turbo-0613", messages=messages)
print(second_response.choices[0].message.content)
```

## Important Notes

- **Multiple functions** can be defined in the `functions` list.
- **Hallucinated parameters** are possible – mitigate by being very explicit in the system message.
- **Controlling function invocation** via `tool_choice`:
  - `"auto"` (default) – model decides.
  - `{"type": "function", "function": {"name": "my_function"}}` – force a specific function.
  - `"none"` – no function call.


## Key Takeaways

- Function calling provides a robust, structured way to connect natural language to executable actions.
- It is well‑suited for building agents, API integrations, and extracting structured data.

---

Tags: `#function-calling` `#openai` `#tools` `#parallel-calls` `#structured-output`



# Parallel Function Calling

- **Definition**: The ability for an LLM to detect and request **multiple function calls in a single response**, handling several intents from the same user message.

- **Use case example**: A user asks to schedule two separate meetings in one sentence:
  > “Schedule a meeting on 2023-11-01 at 14:00 with Alice and Bob. Then schedule another meeting on 2023-11-02 at 15:00 with Charlie and Dave.”


```python
import json  
from os import getenv  
from dotenv import load_dotenv  
from openai import OpenAI  
  
# 加载环境变量，读取千问API_KEY  
load_dotenv()  
  
# 初始化千问兼容客户端  
client = OpenAI(  
    api_key=getenv("DASHSCOPE_API_KEY"),  
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"  
)  
  
# 定义工具函数  
def schedule_meeting(time: str, attendees: list):  
    """在指定时间安排会议，指定参会人员"""  
    return {  
        "status": "success",  
        "meeting_time": time,  
        "attendees": attendees,  
        "msg": "会议已安排完成"  
    }  
  
# 函数映射表  
OPENAI_FUNCTIONS = {  
    "schedule_meeting": schedule_meeting  
}  
  
# 定义工具描述  
functions = [  
    {        "type": "function",  
        "function": {  
            "name": "schedule_meeting",  
            "description": "安排一场会议，传入会议时间和参会人员列表",  
            "parameters": {  
                "type": "object",  
                "properties": {  
                    "time": {  
                        "type": "string",  
                        "description": "会议时间，格式示例：2023-11-01 14:00"  
                    },  
                    "attendees": {  
                        "type": "array",  
                        "items": {"type": "string"},  
                        "description": "参会人员名字列表"  
                    }  
                },                "required": ["time", "attendees"]  
            }        }    }]  
  
messages = [  
    {        "role": "user",  
        "content": """在 2023-11-01 14:00 与 Alice 和 Bob 安排一场会议。  
         然后我想在 2023-11-02 15:00 与 Charlie 和 Dave 再安排一场会议。"""  
    }  
]  
  
# 将对话和函数模式发送给千问模型  
response = client.chat.completions.create(  
    model="qwen-turbo",  
    messages=messages,    tools=functions,)  
  
response = response.choices[0].message  
  
# 检查模型是否希望调用我们的函数（支持并行多个函数调用）  
if response.tool_calls:  
    for tool_call in response.tool_calls:  
        # 获取要调用的函数名称和参数  
        function_name = tool_call.function.name  
        function_args = json.loads(tool_call.function.arguments)        print("函数名称：", function_name)  
        print("函数参数：", function_args)  
  
        function = OPENAI_FUNCTIONS.get(function_name)        if not function:  
            raise Exception(f"未找到函数 {function_name}")  
  
        # 调用函数  
        function_response = function(**function_args)  
  
        messages.append(response.model_dump())        messages.append({            "role": "tool",  
            "tool_call_id": tool_call.id,  
            "name": function_name,  
            "content": json.dumps(function_response, ensure_ascii=False)  
        })  
# 让模型生成用户友好的响应  
second_response = client.chat.completions.create(  
    model="qwen-turbo",  
    messages=messages)  
  
print("\n最终整理后的回复：")  
print(second_response.choices[0].message.content)
```

- **Implementation** (compared to single call):
  - The `messages` list contains one user message with both requests.
  - The model returns a `tool_calls` list containing **two call objects** (one per meeting).
  - The code loops over `response.tool_calls`, extracts each function name and arguments, and executes them one by one.

- **Key code change**: Replace single `tool_call` handling with a `for tool_call in response.tool_calls:` loop.

- **Output**: The model executes both functions and produces a combined user‑friendly summary listing both scheduled meetings.

- **Benefit**: Demonstrates how LLMs can flexibly handle **complex, multi‑step requests** in a single turn, reducing the need for multiple user interactions.

---

Tags: `#function-calling` `#parallel-calls` `#openai` `#tools`



## Function Calling in LangChain

**Purpose**: Extract structured data from LLM responses without writing JSON schemas manually. LangChain integrates Pydantic models with OpenAI’s function calling.

```python
# 导入需要的包  
from pydantic.v1 import BaseModel, Field  
from typing import Optional  
from langchain_core.prompts import ChatPromptTemplate  
from langchain_core.output_parsers.openai_tools import PydanticToolsParser  
from langchain_core.utils.function_calling import convert_to_openai_tool  
from langchain_community.chat_models.tongyi import ChatTongyi  # 千问模型  
from dotenv import load_dotenv  
  
# 自动加载 .env 里的 DASHSCOPE_API_KEYload_dotenv()  
  
# ======================  
# 1. 定义要提取的结构化格式（文章信息）  
# ======================  
class Article(BaseModel):  
    """从文章中提取：核心观点、反面观点、作者"""  
    points: str = Field(..., description="文章的核心观点")  
    contrarian_points: Optional[str] = Field(        None, description="文章中提到的反面/对立观点"  
    )  
    author: Optional[str] = Field(None, description="文章作者")  
  
# ======================  
# 2. 提示词：告诉模型要做信息提取  
# ======================  
_EXTRACTION_TEMPLATE = """  
从下面的文章段落中提取实体信息和属性。  
如果某个属性不是必须的，且段落里没提到，就不要输出它。  
"""  
  
# 创建提示模板  
prompt = ChatPromptTemplate.from_messages([  
    ("system", _EXTRACTION_TEMPLATE),  
    ("user", "{input}")  
])  
  
# ======================  
# 3. 切换成千问模型  
# ======================  
model = ChatTongyi(  
    model="qwen-turbo",  
    temperature=0.0  
)  
  
# ======================  
# 4. 把 Pydantic 格式变成 AI 能看懂的工具  
# ======================  
pydantic_schemas = [Article]  
tools = [convert_to_openai_tool(p) for p in pydantic_schemas]  
  
# 让模型绑定这些提取工具  
model = model.bind_tools(tools=tools)  
  
# ======================  
# 5. 构建完整提取链  
# ======================  
chain = prompt | model | PydanticToolsParser(tools=pydantic_schemas)  
  
# ======================  
# 6. 运行提取  
# ======================  
result = chain.invoke({  
    "input": """In the recent article titled 'AI adoption in industry,'  
 key points addressed include the growing interest ... However, the author, Dr. Jane Smith, ..."""})  
  
# 输出结构化结果  
print("✅ 提取完成：")  
print(result)
```

**Key steps**:
1. Define a Pydantic model (e.g., `Article`) with fields and descriptions.
2. Convert Pydantic schemas to OpenAI tools using `convert_to_openai_tool`.
3. Bind tools to the LLM with `model.bind_tools(tools=...)`.
4. Create an LCEL chain: `prompt | model | PydanticToolsParser(tools=pydantic_schemas)`.
5. Invoke the chain with input text; the parser returns a list of parsed Pydantic objects.

**Example output**: `[Article(points="...", contrarian_points="...", author="Dr. Jane Smith")]`

**Key functions**:
- `convert_to_openai_tool(p)`
- `model.bind_tools(tools)`
- `PydanticToolsParser`

---

## Extracting Data with LangChain

**Purpose**: A more concise way to extract structured data using `create_extraction_chain_pydantic`.

**Usage**:
```python
from langchain.chains.openai_tools import create_extraction_chain_pydantic  
from langchain_core.pydantic_v1 import BaseModel,Field  
load_dotenv()  
# Make sure to use a recent model that supports tools:  
model = ChatTongyi(  
    model="qwen-turbo"  
)  
  
class Person(BaseModel):  
    """A person's name and age."""  
    name:str = Field(...,description="The person's name")  
    age:int = Field(...,description="The person's age")  
  
chain = create_extraction_chain_pydantic(Person,model)  
chain.invoke({'input':'''Bob is 25 years old. He lives in New York.  
He likes to play basketball. Sarah is 30 years old. She lives in San  
Francisco. She likes to play tennis.'''})
```

**Example**: Define `Person` with `name` and `age`. Input text containing two people → output list of two `Person` objects. The LLM automatically calls the extraction function multiple times (parallel extraction).

**Benefit**: Simpler than manually building the chain; handles parallel extraction.

---

## Query Planning

**Purpose**: Decompose complex user queries with interdependent steps into a directed acyclic graph (query graph) of sub‑queries with dependencies.

**Key classes**:
- `Query`: `id`, `question`, `dependencies` (list of `id`s).
- `QueryPlan`: contains `query_graph: List[Query]`.
```python
from langchain.output_parsers.pydantic import PydanticOutputParser  
from langchain_core.prompts.chat import (  
ChatPromptTemplate,  
SystemMessagePromptTemplate  
)  
from pydantic.v1 import BaseModel, Field  
from typing import List  
  
class Quary(BaseModel):  
    id:int    question:str    dependencies:List[int] = Field(        default_factory=list,        description="""A list of sub-queries that must be completed before  
        this task can be completed.        Use a sub query when anything is unknown and we might need to ask        many queries to get an answer.        Dependencies must only be other queries."""    )  
  
class QuaryPlan(BaseModel):  
    query_graph:List[Quary]
```

```python
load_dotenv()  
# Set up a chat model:  
model = ChatTongyi(  
    model="qwen-turbo"  
)  
# Set up a parser  
parser = PydanticOutputParser(pydantic_object=QuaryPlan)  
template = """Generate a query plan. This will be used for task execution.  
Answer the following query: {query}  
Return the following query graph format:  
{format_instructions}  
"""  
system_message_prompt = SystemMessagePromptTemplate.from_template(template)  
chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt])  
  
# Create the LCEL chain with the prompt, model, and parser:  
chain = chat_prompt | model | parser  
  
result = chain.invoke({  
    "query":'''I want to get the results from my database. Then I want to find out what the average age of my top 10 customers is. Once I have the average age, I want to send an email to John. Also I just generally want to send a welcome introduction email to Sarah, regardless of the other tasks.''',  
    "format_instructions":parser.get_format_instructions()  
})  
  
print(result.query_graph)
```

**Process**:
1. Define Pydantic models for the plan.
2. Create a prompt template instructing the LLM to generate a query plan.
3. Use `PydanticOutputParser` to parse the LLM’s response into `QueryPlan`.
4. Build LCEL chain: `prompt | model | parser`.

**Example query**: multiple tasks (get customers, calculate average age, send emails) with dependencies. Output: list of `Query` objects with proper `dependencies` (e.g., task 2 depends on task 1, task 3 depends on task 2, task 4 independent).

---

## Creating Few-Shot Prompt Templates

**Introduction**: Trade‑off between zero‑shot (no examples) and few‑shot (k‑shot) learning. Few‑shot improves output quality and determinism but consumes tokens. Even with larger context windows, providing a reasonable number of examples helps control costs.

**Two methods**:
- **Fixed examples** – always include the same set of examples.
- **Example selectors** – dynamically choose examples based on input length or other criteria.

---

## Fixed‑Length Few-Shot Examples (with Formatting the Examples)

**Goal**: Create a prompt that includes a fixed set of example question‑answer pairs to guide the model.

**Implementation**:
```python
from langchain_core.prompts import(  
FewShotChatMessagePromptTemplate,  
ChatPromptTemplate  
)  
  
examples = [  
    {    "question": "What is the capital of France?",  
    "answer": "Paris",  
    },    {        "question": "What is the capital of Spain?",  
        "answer": "Madrid",  
    }]
```

1. **Prepare examples** – list of dicts with `question` and `answer`.
2. **Create `example_prompt`** – `ChatPromptTemplate` from `(human, {question})` and `(ai, {answer})`.
3. **Build `FewShotChatMessagePromptTemplate`** – pass `example_prompt` and `examples`.
4. **Formatting** – calling `few_shot_prompt.format()` produces a string like:

```python
example_prompt = ChatPromptTemplate.from_messages(  
    [        ('human','{question}'),  
        ('ai','{answer}')  
    ])  
  
few_shot_prompt = FewShotChatMessagePromptTemplate(  
    example_prompt=example_prompt,    examples=examples)  
print(few_shot_prompt.format())
```

```python
from langchain_core.output_parsers import StrOutputParser  
  
final_prompt = ChatPromptTemplate.from_messages(  
    [("system",'''You are responsible for answering  
    questions about countries. Only return the country    name.'''),  
 few_shot_prompt,("human", "{question}"),]  
)  
  
model = ChatTongyi(  
    model="qwen-turbo"  
)  
  
# Creating the LCEL chain with the prompt, model, and a StrOutputParser():  
chain = final_prompt | model | StrOutputParser()  
  
result = chain.invoke({"question": "What is the capital of America?"})  
print(result)
```

   ```
   Human: What is the capital of France?
   AI: Paris
   Human: What is the capital of Spain?
   AI: Madrid
   ```
5. **Combine with system message and user input** – create `final_prompt` with system message, the few‑shot prompt, and a human placeholder.
6. **Chain and output** – `final_prompt | model | StrOutputParser()`.
   - `StrOutputParser` converts the AIMessage content to a string.

**Note**: The example output in the chapter (Washington, D.C. as answer for Argentina’s capital) is intentionally incorrect to illustrate that the LLM follows the pattern of returning only a city name, not necessarily the correct one.

---

Tags: `#langchain` `#function-calling` `#extraction` `#query-planning` `#few-shot` `#prompt-templates`



## Selecting Few‑Shot Examples by Length

**Purpose**: Dynamically adjust the number of few‑shot examples based on the length of the user’s input, preventing the prompt from exceeding the LLM’s context window.

**Key component**: `LengthBasedExampleSelector` from `langchain.prompts.example_selector`.

**How it works**:
- Provide a list of examples, an example prompt template, and a `max_length` (in tokens or characters).
- The selector includes as many examples as possible without exceeding `max_length`.
- Customise `get_text_length` to count tokens (e.g., using `tiktoken`) instead of characters.

**Example scenario**: Storytelling app – different users provide different numbers of character names. Too many characters might cause the generated story to exceed the token limit. Length‑based selection ensures the prompt stays within limits.

**Implementation snippet**:
```python
from langchain_core.prompts import FewShotPromptTemplate,PromptTemplate  
from langchain.prompts.example_selector import LengthBasedExampleSelector  
from langchain_core.messages import SystemMessage  
import os  
load_dotenv()  
examples = [  
 {"input": "Gollum", "output": "<Story involving Gollum>"},  
 {"input": "Gandalf", "output": "<Story involving Gandalf>"},  
 {"input": "Bilbo", "output": "<Story involving Bilbo>"},  
]  
  
story_prompt = PromptTemplate(  
    input_variables = ['input','output'],  
    template="Character:{input}\nStory:{output}",  
)  
def num_tokens_from_string(string:str)->int:  
    """Returns the number of tokens in a text string."""  
    return max(1,len(string)//4)  
  
example_selector = LengthBasedExampleSelector(  
    examples=examples,    example_prompt=story_prompt,    max_length = 1000,# 1000 tokens are to be included from examples  
    # get_text_length: Callable[[str], int] = lambda x: len(re.split("\n| ", x))    # You have modified the get_text_length function to work with the    # TikToken library based on token usage    get_text_length=num_tokens_from_string,  
)  
  
dynamic_prompt = FewShotPromptTemplate(  
    example_selector=example_selector,    example_prompt = story_prompt,    prefix ='''Generate a story for {character} using the  
    current Character/Story pairs from all of the characters    as context.''',  
    suffix="Character: {character}\nStory:",  
    input_variables=['character'],  
)  
  
# Provide a new character from Lord of the Rings:  
formatted_prompt = dynamic_prompt.format(character = 'Frodo')  
  
# Creating the chat model:  
chat = ChatTongyi(  
    model="qwen-turbo",  
    api_key = os.getenv("DASHSCOPE_API_KEY")  
)  
  
response = chat.invoke([SystemMessage(content = formatted_prompt)])
print(response.content)
```

**Benefit**: Prevents context window overflow while still providing relevant examples.

---

## Limitations with Few‑Shot Examples

**Two main limitations**:

1. **Overfitting to examples** – Pretrained models (e.g., GPT‑4) may prioritise the provided examples over the actual prompt, reducing output quality.
2. **Token limit trade‑off** – More examples → shorter response length, and vice versa.

**Mitigation strategies**:
- Rephrase the prompt or experiment with different wording (trial and error).
- Add explicit instructions to ignore examples after understanding the task, or use them only for formatting.
- Consider **fine‑tuning** the model if few‑shot learning consistently underperforms on complex tasks.

---

## Saving and Loading LLM Prompts

**Why store prompts as files**:
- Enhances shareability, storage, and versioning.
- Separates prompt logic from Python code.

**LangChain support**:
- Save/load prompts from **JSON** and **YAML**.
- Components (templates, examples, etc.) can be stored in separate files.

**Basic example**:
```python
from langchain_core.prompts import PromptTemplate, load_prompt

prompt = PromptTemplate(
    template="Translate this sentence from English to Spanish.\nSentence: {sentence}\nTranslation:",
    input_variables=["sentence"],
)
prompt.save("translation_prompt.json")
loaded = load_prompt("translation_prompt.json")
```

**Limitation**: Not all prompt template types are supported. Workaround: use `pickle` or plain `.txt` files for unsupported templates.

**Summary of the section**: You’ve learned two ways to create few‑shot prompt templates (fixed examples and example selectors), and how to save/load prompts for better reuse and version control.

---

Tags: `#langchain` `#few-shot` `#example-selector` `#token-limit` `#save-load-prompts`



## Data Connection

**Purpose**: Combine LLMs with your own data (unstructured or structured) to improve efficiency and decision‑making.

### Types of data
- **Unstructured** – Google Docs, Slack/Teams threads, web pages, internal docs, GitHub repos.
- **Structured** – SQL, NoSQL, graph databases.
![[Figure 4-2. A data connection to retrieval pipeline.png]]
### Pipeline for unstructured data (Figure 4‑2)
1. **Load** – ingest documents from various sources.
2. **Transform** – split, clean, or convert documents.
3. **Embed** – convert text into vector embeddings.
4. **Store** – save embeddings in a **vector database** (optimised for similarity search).
5. **Retrieve** – query relevant vectors for your prompt.

### LangChain components for data handling
- **Document loaders** – import from PDF, Word, CSV, web, etc.
- **Document transformers** – split, filter, or reformat documents.
- **Text embedding models** – produce vector representations.
- **Vector stores** – save and search embeddings.
- **Retrievers** – query the vector store.

> Other frameworks: LlamaIndex works with LangChain; LlamaHub provides additional document loaders.

---

## Document Loaders 

**Example scenario**: Build a data pipeline for NutriFusion Foods using:
- A PDF book (*Principles of Marketing*)
- Two `.docx` marketing reports (stored in Google Cloud Storage)
- Three `.csv` files (marketing performance 2021–2023)

```python
from langchain_community.document_loaders import Docx2txtLoader  
from langchain_community.document_loaders import PyPDFLoader  
from langchain_community.document_loaders.csv_loader import CSVLoader  
import glob  
from langchain.text_splitter import CharacterTextSplitter  
  
# To store the documents across all data sources:  
all_documents = []  
  
# Load the PDF:  
loader = PyPDFLoader('prompt-engineering-for-generative-ai-examples/content/chapter_4/data/principles_of_marketing_book.pdf')  
pages = loader.load_and_split()  
print(pages[0])  
  
# Add extra metadata to each page:  
for page in pages:  
    page.metadata['description'] = 'Principle of Marking Book'  
  
# Checking that the metadata has been added:  
for page in pages[0:2]:  
    print(page.metadata)  
# Saving the marketing book pages:  
all_documents.extend(pages)  
  
csv_files = glob.glob('data/*.csv')  
  
# Filter to only include the word Marketing in the file name:  
csv_files = [f for f in csv_files if 'Marking' in f]  
  
# For each .csv file:  
for csv_file in csv_files:  
    loader = CSVLoader(file_path=csv_file)    data = loader.load()    # Saving the data to the all_documents list:  
    all_documents.extend(data)  
  
text_splitter = CharacterTextSplitter.from_tiktoken_encoder(  
    chunk_size = 200,  
    chunk_overlap = 0  
)  
  
urls = [  
 '''https://storage.googleapis.com/oreilly-content/NutriFusion%20Foods%20Marketing%20Plan%202022.docx''',  
 '''https://storage.googleapis.com/oreilly-content/NutriFusion%20Foods%20Marketing%20Plan%202023.docx''',  
]  
  
docs = []  
for url in urls:  
    loader = Docx2txtLoader(url.replace('\n',''))  
    pages = loader.load()    chunks = text_splitter.split_documents(pages)    # Adding the metadata to each chunk:  
    for chunk in chunks:  
        chunk.metadata['source'] = "NutriFusion Foods Marketing Plan - 2022/2023"  
    docs.extend(chunks)  
  
# Saving the marketing book pages:  
all_documents.extend(docs)
```



**Implementation steps** (code snippet summary):
1. Import loaders: `PyPDFLoader`, `Docx2txtLoader`, `CSVLoader`, plus `glob`.
2. Create an empty list `all_documents` to hold all `Document` objects.
3. Load PDF with `PyPDFLoader` and `.load_and_split()` → list of pages.
4. Add custom metadata (e.g., `description`) to each page.
5. Append pages to `all_documents`.
6. Use `glob.glob("data/*.csv")` to find CSV files, filter by name, load each with `CSVLoader`, and extend the list.
7. (Optional) Use a `CharacterTextSplitter` (with token‑based chunking) to split large documents into 200‑token chunks.
8. Load the two marketing reports from public URLs (`.docx` and `.pdf`).

**Output example**: Shows a page’s content and metadata (source, page number, custom description).

**Key takeaway**: LangChain’s document loaders make it easy to ingest diverse data sources into a unified pipeline, enriching each document with metadata for better context.

---

Tags: `#langchain` `#data-connection` `#document-loaders` `#vector-database` `#embeddings`



## Text Splitters 

**Purpose**: Break large documents into smaller chunks to fit within an LLM’s context window while preserving semantic context.

**Challenges**:
- Special characters (hashtags, @, links) may split incorrectly.
- Complex formatting (tables, lists, multi‑level headings) can be lost.

**LangChain text splitters** support splitting by:
- Token count
- Recursive character splitting
- Character count
- Code structure
- Markdown headers

### Splitting by length and token size
- Use `CharacterTextSplitter.from_tiktoken_encoder()` with token‑based chunking.
- `chunk_size` and `chunk_overlap` control chunk size.
- Overlap increases number of chunks but preserves context between boundaries.

**Example**:
```python
text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=50, chunk_overlap=0, separator="\n"
)
texts = text_splitter.split_text(text)
```

### Splitting with `TokenTextSplitter`
- Direct token‑based splitter.
- Example: `TokenTextSplitter(chunk_size=500, chunk_overlap=50)` splits a 497‑page PDF into 776 smaller `Document` objects.

### Recursive Character Splitting
- Uses a list of delimiters (e.g., `["\n\n", "\n", " ", ""]`) to split recursively.
- Tries the first delimiter; if chunks are still too large, moves to the next.
- Preserves paragraphs, sentences, words.

**Implementation**:
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100, chunk_overlap=20, length_function=len
)
texts = text_splitter.split_text(text)
docs = text_splitter.create_documents(texts, metadata=[...])
# Split existing Document objects:
splitted_docs = text_splitter.split_documents(docs)
```

**Key takeaway**: Text splitters enable efficient data pipelines by controlling chunk size, adding metadata, and preserving context.

---

## Task Decomposition

**Definition**: Breaking complex problems into manageable sub‑problems.

**Benefits**:
- Reduces cognitive load.
- Allows problem isolation and single responsibility.
- Enables LLMs to handle tasks that cannot be solved with a single prompt.

**Examples**:
- **Complex problem solving** – e.g., legal case broken into context, laws, precedents, arguments.
- **Content generation** – outline → sections → final draft.
- **Large document summary** – summarise each section → combine.
- **Conversational agents** – user input, context, response generation, dialogue flow.
- **Tutoring systems** – assess knowledge, identify gaps, suggest materials, evaluate progress.
![[Figure 4-3. Task decomposition with LLMs.png]]
**Figure 4‑3** illustrates the decomposition workflow: complex task → sub‑tasks → apply LLM to each → combine outputs → complete task.

### Divide Labor

- **Principle**: Task decomposition is crucial for unlocking LLM potential.
- **Next step**: Learn to create and integrate multiple LLM chains to orchestrate complex workflows.

---

## Prompt Chaining

**Definition**: Combining multiple prompt inputs/outputs with tailored prompts to build an idea or solution when a single prompt is insufficient.

![[Figure 4-4. A sequential story creation process.png]]

**Example (film company)**:
- Decompose film creation into:
  - Character creation
  - Plot generation
  - Scenes/world building
- Chain these subtasks sequentially (Figure 4‑4).

---

Tags: `#langchain` `#text-splitters` `#task-decomposition` `#prompt-chaining` `#sequential-chains`



## Sequential Chain

**Concept**  
Decompose a complex task into multiple smaller chains (sub‑chains), then recompose them into a single sequential chain.

**Example (story creation)**  
- **`character_generation_chain`** – generates characters given a genre.  
- **`plot_generation_chain`** – creates a plot using the characters and genre.  
- **`scene_generation_chain`** – produces scenes from the characters, genre, and plot.

**Implementation steps**  
1. Create three prompt templates (`ChatPromptTemplate`) – one for each sub‑task.  
2. Build each sub‑chain using:  
   `prompt | model | StrOutputParser()`  
3. Combine them into a master chain using `RunnableParallel` and `itemgetter` to pass data between steps.  

**Key code pattern**  
```python
master_chain = (
    {"characters": character_generation_chain, "genre": RunnablePassthrough()}
    | RunnableParallel(
        characters=itemgetter("characters"),
        genre=itemgetter("genre"),
        plot=plot_generation_chain,
    )
    | RunnableParallel(
        characters=itemgetter("characters"),
        genre=itemgetter("genre"),
        plot=itemgetter("plot"),
        scenes=scene_generation_chain,
    )
)
story_result = master_chain.invoke({"genre": "Fantasy"})
```

**Benefits**  
- Modular, reusable, and easier to debug.  
- Allows using different models (e.g., smart model for ideation, cheap model for generation).  
- Enables fine‑tuned models per step.

---

## itemgetter and Dictionary Key Extraction 

**Purpose**  
Extract specific keys from a dictionary output of a previous step in an LCEL chain, so that downstream prompt templates receive the required variables.

**Key tools**  
- **`RunnablePassthrough`** – passes input data unchanged to the next step.  
- **`itemgetter`** (from `operator`) – extracts one or more keys from a dictionary.  
- **`RunnableLambda`** (or `lambda` functions) – allows custom transformations.  
- **`RunnableParallel`** – runs multiple branches in parallel and returns a dict with combined results.

**Example**  
```python
from operator import itemgetter
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

chain = RunnablePassthrough() | {
    "genre": itemgetter("genre"),
    "lower_case_genre": lambda x: x["genre"].lower()
}
chain.invoke({"genre": "Fantasy"})
# Output: {'genre': 'Fantasy', 'lower_case_genre': 'fantasy'}
```

**Alternative syntax with `RunnableParallel`**  
```python
chain = RunnablePassthrough() | RunnableParallel(
    genre=itemgetter("genre"),
    upper_case_genre=lambda x: x["genre"].upper(),
    lower_case_genre=itemgetter("genre"),
)
```

**Important rule**  
The first element in an LCEL chain **must be a runnable**, not a plain dictionary. Use `RunnablePassthrough` or a runnable chain as the starting point.

---

Tags: `#langchain` `#sequential-chain` `#itemgetter` `#lcel` `#runnablepassthrough`


## Structuring LCEL Chains

**Key rule**: The first element in an LCEL chain **must be a runnable** – not a plain dictionary.

**Incorrect** (will error):
```python
bad_first_input = {"film_required_age": 18}
bad_chain = bad_first_input | prompt
```

**Correct ways to start a chain**:
- `first_good_input = {"film_required_age": itemgetter("film_required_age")}`
- `second_good_input = RunnableLambda(lambda x: {"film_required_age": x["film_required_age"]})`
- `third_good_input = RunnablePassthrough()`
- `fourth_good_input = {"film_required_age": RunnablePassthrough()}`
- Or start with `RunnableParallel(...)`

**Trade‑off**: Sequential chains build knowledge incrementally but are slower – best suited for server‑side/batch tasks, not real‑time user interactions.

---

## Document Chains

**Purpose**: Handle large amounts of text that exceed a single LLM’s context window (e.g., summarising all character scripts from a story).

**Workflow** (code example):
1. Convert generated scenes into a Pandas DataFrame.
2. Concatenate all character scripts into one long string.
3. Split the text into chunks using `CharacterTextSplitter.from_tiktoken_encoder` (e.g., chunk_size=1500, overlap=200).
4. Load a summarisation chain with `load_summarize_chain(chain_type="map_reduce")`.
5. Invoke the chain on the document chunks.
6. Print the final summary.

---
![[Figure 4-5. Stuff documents chain.png]]


![[Figure 4-6. Refine documents chain.png]]

![[Figure 4-7. Map reduce documents chain.png]]

## Four Core Document Chain Strategies

| Chain Type      | Description                                                                                                     | Pros                                           | Cons                                                       |
| --------------- | --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | ---------------------------------------------------------- |
| **Stuff**       | Puts all documents into one prompt (Figure 4‑5).                                                                | Simple, ideal for small docs.                  | Can’t handle large/many inputs.                            |
| **Refine**      | Iteratively updates output: each document + current output → new LLM call → improved output (Figure 4‑6).       | More control, good for progressive extraction. | Loop makes it slower, not for real‑time.                   |
| **Map Reduce**  | Map step: process each document independently; Reduce step: combine results (Figure 4‑7). Optional compression. | Handles large datasets.                        | Careful management needed, loses document order.           |
| **Map Re‑rank** | Each document produces an answer + confidence score; returns the highest‑scoring answer.                        | Provides confidence for better selection.      | Ranking algorithm is complex; unreliable scoring can fail. |

**Switching chain type**:
```python
chain = load_summarize_chain(llm=model, chain_type="refine")
```

> Newer, more customisable approaches exist using LCEL, but `load_summarize_chain` is sufficient for most needs.

---

## Summary of Chapter 4

- **LangChain framework** – document loaders, text splitters, chains.
- **Data connection** – loading from PDF, CSV, cloud storage; enriching with metadata.
- **Text splitters** – `CharacterTextSplitter`, `TokenTextSplitter`, `RecursiveCharacterTextSplitter`.
- **Task decomposition** – breaking complex problems into smaller, manageable sub‑tasks.
- **Prompt chaining & sequential chains** – combining multiple prompts/models step by step; using `RunnablePassthrough`, `itemgetter`, `RunnableParallel`, `RunnableLambda`.
- **Document chains** – Stuff, Refine, Map Reduce, Map Re‑rank for summarisation and other long‑text tasks.
- **Next chapter preview**: Vector databases and integration with LangChain for accurate knowledge extraction.

---

Tags: `#langchain` `#lcel` `#document-chains` `#summarization` `#prompt-chaining` `#map-reduce` `#stuff` `#refine` `#map-rerank'

[[Chapter5 Vector Databases with FAISS and Pinecone]]


[[README]]