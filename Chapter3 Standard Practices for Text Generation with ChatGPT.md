[[Chapter2 Introduction to Large Language Models for Text Generation]]
# Chapter 3：Standard Practices for Text Generation with ChatGPT: 

> Book：《Prompt Engineering for Generative AI》 
> Chapter goal: The purpose of Chapter 3 is to equip readers with a practical toolkit of standard prompt engineering techniques—ranging from output formatting and text chunking to classification, self-evaluation, and meta-prompting—to generate reliable, structured, and high-quality text outputs with ChatGPT.
 
 --- 

# Overview of the core of this chapter
 Summarize this chapter in one sentence： 
Chapter 3 introduces practical prompt engineering standard practices: structured output (JSON/YAML/CSV), hierarchical list parsing with regex, text chunking & sliding window, tiktoken token counting, sentiment analysis, few-shot classification, majority voting, self-evaluation, least-to-most reasoning, role prompting, reference-based hallucination avoidance and meta-prompting.


---

# Generating Lists 

## Basic Prompt (Unoptimised)
- Input: `Generate a list of Disney characters.`
- Output: numbered list of 30 names, with some including movie titles in parentheses, plus preceding commentary.

**Problems:**
- Number of items left to GPT (uncontrolled).
- Inconsistent formatting (some entries have extra info, some don’t).
- Commentary before/after makes parsing harder.
- No filtering (e.g., male only, no movie names).

## Optimised Prompt (Few‑Shot)
- Explicit constraints:  
  - Bullet‑point list  
  - 5 male characters  
  - Only character names, no film names  
  - No commentary  
- Provided an example list.

**Output:**  
`* Woody`  
`* Buzz Lightyear`  
`* Stitch`  
`* Jack Sparrow`  
`* Prince Charming`

**Improvements:**
- Fixed list size (5 items).
- Only male characters.
- Correct bullet‑point format.
- No extra commentary.
- Consistent (no movie titles).

## Key Takeaway
- **Providing examples (few‑shot prompting)** and **constraining format** dramatically improves reliability and parsability of generated lists.


Tags: `#text-generation` `#lists` `#few-shot` `#prompt-engineering`

---

# Hierarchical List Generation 

## Purpose
Generate nested (hierarchical) lists, such as detailed article outlines, where headings have subheadings.

## Key Prompting Keywords
- **`Hierarchical`** – tells the model to produce a nested structure.
- **`Incredibly detailed`** (or `very long`, or specifying a minimum number of headings) – encourages a longer, more comprehensive output.

> **Note:** Asking for a fixed number of items does not guarantee the model will return exactly that many. Code should validate or flexibly handle varying list lengths.

## Example Output Structure

```
* Introduction
    a. Explanation of data engineering
    b. Importance of data engineering
* Efficient Data Management
    a. Definition of data management
    b. How data engineering helps
* Conclusion
    a. Importance in business
    b. Future impact
```

## Parsing with Regular Expressions (Python)

### Basic extraction (separate lists)
```python
import re

heading_pattern = r'^\* (.*)'
subheading_pattern = r'\s+[a-z]\. (.*)'

headings = re.findall(heading_pattern, openai_result)
subheadings = re.findall(subheading_pattern, openai_result)
```
- `heading_pattern`: matches lines starting with `*` and captures the heading text.
- `subheading_pattern`: matches lines with leading whitespace, a lower‑case letter, a dot, and captures the subheading text.

### Creating a dictionary (headings mapped to subheadings)
```python
section_regex = re.compile(r'^\* (.*)')
subsection_regex = re.compile(r'\s*([a-z]\..+)')

result_dict = {}
current_section = None

for line in openai_result.split('\n'):
    section_match = section_regex.match(line)
    subsection_match = subsection_regex.match(line)
    if section_match:
        current_section = section_match.group(1)
        result_dict[current_section] = []
    elif subsection_match and current_section:
        result_dict[current_section].append(subsection_match.group(1))
```
- This loops line by line, creating a dictionary where each heading key lists its subheading strings.

## When to Avoid Regex
- As complexity grows, regex becomes hard to maintain.
- Better alternatives: **JSON** or **YAML** formats, which are easier to parse programmatically.

## Generating JSON Instead
- Prompt the model to return JSON with an explicit structure and the instruction `Only return valid JSON`.
- Provide an example JSON template in the prompt (few‑shot).
- Example prompt for article outline on "The benefits of learning code" with JSON output.

## Key Takeaways
- Hierarchical lists are useful for outlines, nested data.
- Use descriptive keywords to control depth and detail.
- Regex can parse simple nested lists, but JSON is preferred for reliable, structured data extraction.

---

Tags: `#text-generation` `#hierarchical-lists` `#regex` `#json` `#prompt-engineering`


# When to Avoid Using Regular Expressions 

## Problem with Regex
- As LLM responses become more complex, relying solely on regular expressions makes control flow increasingly complicated.
- Parsing nested or variable structures with regex becomes hard to maintain and error‑prone.

## Better Alternatives
- Use structured data formats that are easier to parse programmatically:
  - **JSON** (`.json`)
  - **YAML** (`.yml`)

Tags: `#text-generation` `#json` `#regex` `#structured-output` `#prompt-engineering`


Here’s an English summary of the **Generating JSON** section from Chapter 3:

---

# Generating JSON

## Purpose
Obtain structured, machine‑readable output from LLMs using **JSON** – easier to parse than regex or raw text.

## Prompt Design
- Explicitly request JSON output.
- Provide an example JSON structure (few‑shot prompting).
- Use instructions to enforce validity.

### Example Prompt
```
Compose a very detailed article outline on "The benefits of learning code" with a JSON payload structure that highlights key points.

Only return valid JSON.

Here is an example of the JSON structure:
{
    "Introduction": [
        "a. Explanation of data engineering",
        "b. Importance of data engineering"
    ],
    "Conclusion": [
        "a. Importance in business",
        "b. Future impact"
    ]
}
```

### Expected Output (valid JSON, no extra text)
```json
{
    "Introduction": [
        "a. Overview of coding",
        "b. Importance in technology-driven world"
    ],
    "Conclusion": [
        "a. Recap of benefits",
        "b. Ongoing importance"
    ]
}
```

## Common Errors
- Model adds extra text (e.g., `Sure, here's the JSON:` or wraps JSON in triple backticks).
- Invalid JSON payload (e.g., missing values, unescaped characters) causing `json.loads()` to fail.

## Best Practices to Include in Prompts
```
You must follow the following principles:
* Only return valid JSON
* Never include backtick symbols such as: `
* The response will be parsed with json.loads(), therefore it must be valid JSON.
```

## Parsing with Python
```python
import json

# Assume openai_json_result contains the model's response
parsed_json_payload = json.loads(openai_json_result)
print(parsed_json_payload)
```

## Key Takeaways
- JSON is cleaner and less error‑prone than regex parsing.
- Provide explicit formatting rules (no backticks, no extra text) to avoid parsing failures.
- Always validate and handle potential malformed JSON gracefully (edge cases covered later in the chapter).

---

Tags: `#text-generation` `#json` `#structured-output` `#prompt-engineering`


# YAML

## Advantages over JSON

1. **No need to escape characters**  
   YAML uses indentation instead of braces, brackets, and commas → less risk of mismatched punctuation.

2. **Readability**  
   Simpler syntax, easier for humans to create, read, and edit, especially with nested structures.

3. **Comments**  
   YAML supports comments (JSON does not), allowing annotations directly in the file – helpful for team collaboration and revisiting prompts later.

## Example Prompt (Filtering YAML)

The user provides:
- A **schema** (list of items with quantity and unit).
- A **user query** (e.g., `"5 apple slices, and 2 dozen eggs."`).
- Instructions: return valid YAML filtered according to the schema. If no match, return `"\n No Items"`. No commentary.

### Input Schema (YAML format)
```yaml
- item: Apple Slices
  quantity: 5
  unit: pieces
- item: Milk
  quantity: 1
  unit: gallon
- item: Bread
  quantity: 2
  unit: loaves
- item: Eggs
  quantity: 1
  unit: dozen
```

### User Query
`"5 apple slices, and 2 dozen eggs."`

### Output (filtered YAML)
```yaml
- item: Apple Slices
  quantity: 5
  unit: pieces
- item: Eggs
  quantity: 2
  unit: dozen
```

## Capabilities Demonstrated
- LLM infers correct YAML format from the query.
- Two possible responses:
  - Valid YAML (full or filtered)
  - `No Items` if nothing matches after filtering.

## Filtering YAML Payloads
- The same prompt can be used to clean/filter a YAML payload against a desired schema.
- Example: a payload containing both valid and invalid items (e.g., “Bananas” not in schema) will be filtered appropriately.

## Key Takeaway
- YAML is a human‑friendly structured format well‑suited for prompts that require filtering, schema validation, or readable configuration.
- With clear instructions, LLMs can generate or filter YAML reliably.

---

Tags: `#text-generation` `#yaml` `#structured-output` `#prompt-engineering`


# Filtering YAML Payloads 

## Purpose
Use an LLM to filter a YAML payload against a predefined schema, removing invalid items and returning only the valid ones.

## How It Works
- Provide the LLM with:
  - A target schema (valid items, units, etc.).
  - A user query (YAML payload that may contain both valid and invalid items).
  - Instructions: filter the payload based on the schema; if no items remain, return `No Items`.
- The LLM acts as a **reasoning engine**, applying the filtering logic that would otherwise require Python/JavaScript code.

## Example

### Input (User Query)
```yaml
- item: Apple Slices
  quantity: 5
  unit: pieces
- item: Bananas
  quantity: 3
  unit: pieces
```

### Schema (implicit, from previous context)
Valid items: Apple Slices, Milk, Bread, Eggs (Bananas not allowed).

### Output (Filtered YAML)
```yaml
- item: Apple Slices
  quantity: 5
  unit: pieces
```

## Key Insights
- The LLM mimics what a human would do when manually cleaning data.
- Instead of writing conditional logic in code, you delegate **control flow decisions** to the LLM.

![[Figure 3-1. Using an LLM to determine the control flow of an application instead of code.png]]
- Figure 3‑1 illustrates the decision logic:
  - Check if query matches schema.
  - No match → `No Items`.
  - Partial match → return filtered YAML.
  - Full match → return all YAML.

## Benefits
- Reduces hard‑coded filtering code.
- Leverages LLM’s natural language understanding for flexible, schema‑based filtering.

---

Tags: `#yaml` `#filtering` `#structured-output` `#prompt-engineering` `#control-flow`



# Handling Invalid Payloads in YAML 

## Purpose
Gracefully handle YAML responses from LLMs that may be invalid, incomplete, or not matching a required schema.

## Strategy
1. **Define custom exceptions** for each possible error scenario.
2. **Parse the expected schema** (YAML string) into Python objects.
3. **Create a validation function** that checks the LLM’s response against the schema and raises appropriate exceptions.
4. **Test with mocked LLM responses** to ensure robustness.

## Custom Exceptions (examples)
```python
class InvalidResponse(Exception): pass
class InvalidItemType(Exception): pass
class InvalidItemKeys(Exception): pass
class InvalidItemName(Exception): pass
class InvalidItemQuantity(Exception): pass
class InvalidItemUnit(Exception): pass
```

## Validation Logic (`validate_response` function)
- Checks that the response is a **list**.
- Checks that each item is a **dictionary**.
- Checks that each dictionary contains the required keys (`item`, `quantity`, `unit`).
- Validates **value types** (e.g., `item` is string, `quantity` is int, `unit` is string).
- Validates **values** against the schema (item name exists, quantity ≤ max, unit in allowed set).

## Example Mock Responses & Testing
```python
fake_response_1 = """
- item: Apple Slices
  quantity: 5
  unit: pieces
- item: Eggs
  quantity: 2
  unit: dozen
"""

fake_response_2 = """
# Updated yaml list
- item: Apple Slices
  quantity: 5
  unit: pieces
"""

fake_response_3 = "Unmatched"
```
- `yaml.safe_load()` parses each response.
- `validate_response()` called on parsed output.
- Results: response_1 and response_2 are valid; response_3 raises `InvalidResponse` (not a list).

## Key Takeaway
- Systematic validation with custom exceptions makes applications robust against unexpected or malformed YAML from LLMs.
- This approach mirrors defensive programming used with human‑curated data.

---

Tags: `#yaml` `#validation` `#error-handling` `#prompt-engineering`

# Diverse Format Generation with ChatGPT 

## Capabilities
- ChatGPT can generate many data formats beyond JSON and YAML, including:
  - Mermaid diagrams (flowcharts, charts)
  - CSV documents
  - Code, conversations, scripts

## Example: Mermaid Flowchart
**Prompt:**
```
Create a flowchart diagram in mermaid syntax showing a simple food ordering process that starts with "Choose food" and ends with "Pay for meal."
Include steps for "Add food to cart" and "Confirm cart."
```

**Output:**
```
graph TD
    ChooseFood[Choose Food] --> AddToCart[Add to Cart]
    AddToCart --> ConfirmCart[Confirm Cart]
    ConfirmCart --> PayForMeal[Pay for Meal]
```

**Result:** When rendered, this produces a clear flowchart (Figure 3‑2).
![[Figure 3-2. A streamlined flow diagram created using mermaid syntax via an LLM.png]]
## Key Takeaway
- ChatGPT can produce structured visualisation scripts (e.g., mermaid) that are easy to embed or render.

---

# Mock CSV Data 

## Purpose
- Generate sample CSV data for testing, prototyping, or demonstration.

## Example Prompt
```
Generate a sample CSV data for five students with the following fields:
name, age, grade.
```

## Example Output
```csv
name, age, grade
John, 16, A
Alex, 17, B
Ema, 16, A
Sophia, 16, B
Liam, 17, A
```

## Important Notes
- GPT models rely heavily on the **specified format** (e.g., “CSV” implies comma separators).
- Be explicit about the desired format to get optimal results.
- The generated CSV can be loaded directly into most tools that support CSV data.

## Key Takeaway
- LLMs can produce well‑formatted tabular data (CSV) for quick use without manual creation.

---

Tags: `#text-generation` `#csv` `#mermaid` `#diverse-formats` `#chatgpt`


# Explain It like I’m Five

- **Purpose**: Simplify complex or technical text so that a five‑year‑old could understand it.
- **How it works**: Use the phrase *“Explain it like I’m five”* (or *“Explain it like I’m 5”*) in your prompt.
- **Example**: A dense medical abstract about cancer treatments was converted into a simple, child‑friendly explanation.
- **Outcome**: The LLM produces a much more digestible version of the original text.

---

Tags: `#prompt-engineering` `#simplification` `#eli5`



# Universal Translation Through LLMs 

- LLMs can act as **universal translators** across human languages and even programming languages.
- **Example flow**:
  1. Start with simple poetic English text.
  2. Transform it into incredibly complex, hard‑to‑read English.
  3. Convert that complex text into **simple, easy‑to‑read Spanish**.
  4. Translate the Spanish back into English.
- **Result**: Some meaning is lost, but the core intent remains.
- **Key insight**: LLMs work very well for languages with ample internet resources, but poorly for low‑resource languages.
- **Same principle applies to code**: LLMs excel at established languages (Python, JavaScript) but struggle with newer languages or packages.
- **Broader trend**: Boundaries between text, image, and other modalities are blurring. LLMs + diffusion models enable seamless cross‑modal transformation.

---

Tags: `#llm` `#translation` `#multimodal` `#programming-languages`


# Ask for Context 

## Problem
- Without enough context, LLMs give vague, generic answers (e.g., “It depends…”).

## Solution – Two‑step approach

### Step 1: Ask the model what information it needs
**Prompt:**  
`Should I use MongoDB or PostgreSQL for my project? Provide a list of requirements that would help you make an informed decision.`

**Output:**  
A list of relevant factors (data structure, scalability, ACID compliance, querying, community, cost, etc.).

### Step 2: Provide the requested context and ask again
**Prompt includes:**  
- All the required context (structured as bullet points)  
- Optional: `If you need more context, please specify what would help you to make a better decision.`

**Output:**  
A specific, well‑reasoned recommendation (e.g., “PostgreSQL is more suitable because…”).

## Key phrase to enable context‑asking by default
> *“If you need more context, please specify what would help you to make a better decision.”*

![[Figure 3-3. The decision process of an LLM while asking for context.png]]
## Decision flow (Figure 3‑3)
1. User input  
2. Does the model have sufficient context?  
   - **Yes** → Generate informed response  
   - **No** → Ask for more context → User provides it → Loop back

## Advanced: Agent‑based systems (AutoGPT)
- Use **actor‑critic** self‑evaluation: check if current context is enough to complete the task.
- If not, refine the prompt before executing.

## Key takeaway
- Explicitly instructing the LLM to ask for missing context turns it into a **reasoning agent** that delivers much more valuable, accurate answers.

---

Tags: `#prompt-engineering` `#context` `#agents` `#decision-making`



# Text Style Unbundling 

- **Definition**: Extracting and isolating specific textual features (tone, length, vocabulary, structure) from a document to reuse them in new content.

- **Benefits**:
  - **Brand consistency** – unified voice across channels.
  - **Streamlined content creation** – clear guidelines for writers.
  - **Adaptability** – repurpose existing content while preserving core message.

- **Process**:
  1. Identify desired textual features.
  2. Create a meta prompt to extract those features.
  3. Use extracted features to guide new content generation.

- **Common features to extract**:
  - Tone of voice (formal, casual, humorous, authoritative, etc.)
  - Length (word count or general size)
  - Vocabulary and phrasing (jargon, colloquialisms, complexity)

---

Tags: `#prompt-engineering` `#style-transfer` `#text-unbundling`



# Identifying the Desired Textual Features

- **Goal**: Extract specific stylistic features from a source document to guide future content creation.
- **Common features to identify**:
  - **Tone of voice** – formal, casual, humorous, authoritative, etc.
  - **Length** – desired word count or general content size.
  - **Vocabulary and phrasing** – jargon, colloquialisms, complexity level.
- **Advanced approach**: Create a **meta prompt** that dynamically extracts these features from a given text and outputs them as a structured style writing guide.
- **Example**: An LLM can analyze a paragraph about AI and produce a reusable guide covering tone, length, vocabulary, structure, and content focus.

---

Tags: `#prompt-engineering` `#style-unbundling` `#text-features`

# Generating New Content with the Extracted Features

- After extracting style features (tone, length, vocabulary, structure) from a source document, use them to guide new content generation.
- **Prompt example**:  
  *“Write a new blog post on [topic] using the same tone of voice, length, vocabulary, and structure as the previously analyzed text.”*
- Combine with **reference text** (ground truth documents) to produce credible, branded content that needs minimal editing.

---

Tags: `#prompt-engineering` `#style-unbundling` `#content-generation`


# Extracting Specific Textual Features with LLMs

- **Purpose**: Tailor prompts to guide LLMs in extracting specific features from text (e.g., entities, sentiment).
- **Example task**: Entity recognition.
- **Prompt**: “Analyze the following text to identify and list the entities mentioned.”
- **Output**: A clean list of entities (e.g., “Artificial Intelligence”, “Health care”, “Entertainment”, “Privacy”, “Values”).
- **Broader use**: Beyond copywriting – can extract any structured information (sentiment, key phrases, named entities) using well‑crafted instructions.

---

Tags: `#prompt-engineering` `#feature-extraction` `#entity-recognition`


# Summarization

- **Purpose**: Condense long texts into concise, digestible summaries while preserving key information.
- **Example**: A complex legal text was summarized into a clear, short paragraph (e.g., “binding agreement between Purchaser and Vendor for transfer of goods”).
- **Benefits**: Saves time, supports informed decisions, and improves team collaboration.
- **Handling long documents**: Chunk the document → summarize each chunk → combine chunk summaries into a final summary (see Figure 3‑4).

---

Tags: `#prompt-engineering` `#summarization` `#llm`


# Summarizing Given Context Window Limitations

- **Problem**: Some documents are too large to fit into an LLM’s context window in a single API request.
![[Figure 3-4. A summarization pipeline that uses text splitting and multiple summariza‐ tion steps.png]]
- **Solution – Chunk‑then‑summarize pipeline** (Figure 3‑4):
  1. Split the large document into smaller chunks.
  2. Summarize each chunk individually.
  3. Combine the chunk summaries into a final summary.

- **Customising summaries for different needs**:
  - **Summary A** – key insights (quick understanding).
  - **Summary B** – decision‑making information.
  - **Summary C** – collaboration & communication.

- **Tip**: You can focus the summary by instructing the model, e.g., *“Only summarize the advantages of digital marketing.”*

- **Outcome**: Efficient, targeted information retrieval that scales beyond a single prompt’s token limit.

---

Tags: `#prompt-engineering` `#summarization` `#chunking` `#context-window`


# Chunking Text

- **Definition**: Breaking large text into smaller, manageable units (chunks) based on sentences, paragraphs, topics, or length.

- **Benefits**:
  - **Fits context window** – prevents output truncation or request rejection.
  - **Reduces cost** – lower token usage and API expenses.
  - **Improves performance** – faster responses, efficient resource use.
  - **Increases flexibility** – tailor responses to specific tasks.

- **Scenarios**: Particularly useful when processing large documents; not always needed for short texts.

![[Figure 3-5. Topic extraction with an LLM after chunking text.png]]

---

Tags: `#prompt-engineering` `#chunking` `#context-window` `#cost-optimization`

# Scenarios for Chunking Text 

## When to chunk
- **Large documents** – exceed the LLM’s token limit.
- **Complex analysis** – requires breaking down for better understanding.
- **Multitopic documents** – handling each topic separately is beneficial.

## When not to chunk
- **Short documents** – well within token limits.
- **Simple analysis** – straightforward processing, no benefit from chunking.
- **Single‑topic documents** – chunking adds no value.

---

Tags: `#prompt-engineering` `#chunking` `#scenarios`


# Poor Chunking Example

- **Example**: A news paragraph split into individual words (e.g., `["The", "local", "council", ...]`).

- **Main issues**:
  - **Loss of context** – original meaning and word relationships disappear.
  - **Increased processing load** – more computational resources needed.

- **Consequences for LLM**:
  - Difficulty understanding main ideas/themes.
  - Struggles with accurate summarisation or translation.
  - Fails at tasks like sentiment analysis or text classification.

- **Improved chunking**: Split by whole sentences instead of words. This preserves meaning and allows the model to work with coherent units.

---

Tags: `#prompt-engineering` `#chunking` `#poor-chunking`


# Chunking Strategies

Six common strategies (Table 3‑1):

| Strategy | Advantage | Disadvantage |
|----------|-----------|---------------|
| **By sentence** | Preserves context, good for many tasks | Inefficient for very long texts |
| **By paragraph** | Handles longer content, cohesive units | Less granular, may miss subtle links |
| **By topic** | Identifies main themes, good for classification | Needs topic detection, may miss fine details |
| **By complexity** | Groups similar complexity levels, adaptive | Requires complexity measure, not universal |
| **By length** | Manages very long content, efficient | Loses context, may need extra preprocessing |
| **By tokens (tokenizer e.g., tiktoken)** | Accurate token counts, avoids token limits | Requires tokenization, more computation |

- Choose strategy based on your goal: preserve semantic context vs. naive length splitting.

---

Tags: `#prompt-engineering` `#chunking` `#strategies` `#nlp`


# Sentence Detection Using SpaCy 

- **Purpose**: Identify sentence boundaries (sentence boundary disambiguation) to preserve context for NLP tasks like summarization, translation, sentiment analysis.
- **Tool**: spaCy library (install with `pip install spacy` and download model `en_core_web_sm`).
- **Example code**:
  ```python
  import spacy
  nlp = spacy.load("en_core_web_sm")
  text = "This is a sentence. This is another sentence."
  doc = nlp(text)
  for sent in doc.sents:
      print(sent.text)
  ```
- **Output**: Each sentence printed on a new line.

---

Tags: `#nlp` `#sentence-detection` `#spacy` `#chunking`



# Building a Simple Chunking Algorithm in Python

- **Goal**: Understand chunking by implementing a basic algorithm from scratch.
- **Method**: Fixed‑length character chunking (200 characters per chunk).
- **Example code**:
  ```python
  with open("hubspot_blog_post.txt", "r") as f:
      text = f.read()
  chunks = [text[i:i+200] for i in range(0, len(text), 200)]
  for chunk in chunks:
      print(chunk)
  ```
- **Observed problem**: Simple length‑based chunking breaks sentences and even words.
- **Properties of good NLP chunking**:
  1. Preserves whole words, ideally whole sentences and contextual meaning.
  2. Handles sentences that span across pages (e.g., page 1 → page 2).
  3. Provides adequate token counts per chunk to fit within an LLM’s context window.

---

Tags: `#chunking` `#python` `#nlp` `#prompt-engineering`


# Sliding Window Chunking

- **Definition**: Divides text into overlapping chunks (windows) of fixed character length, sliding by a step size.
- **Parameters**:
  - **Window size** – number of characters per chunk.
  - **Step size** – how far the window moves each time.
- **Overlap**: Smaller step → more overlap → better context preservation.
- **Trade‑off**: Larger overlap improves accuracy and semantic context but increases token usage (and cost).
![[Figure 3-6. A sliding window, with a window size of 5 and a step size of 1.png]]
- **Example (Figure 3‑6)**: window=5, step=1 → high overlap.
![[Figure 3-7. A sliding window, with a window size of 4 and a step size of 2.png]]
- **Example (Figure 3‑7)**: window=4, step=2 → less overlap.
- **Python code (Example 3‑5)**:
  ```python
  def sliding_window(text, window_size, step_size):
      if window_size > len(text) or step_size < 1:
          return []
      return [text[i:i+window_size] for i in range(0, len(text)-window_size+1, step_size)]
  ```
- **Benefit over fixed chunking**: Retains more context via overlap; alternative to sentence detection.

---

Tags: `#chunking` `#sliding-window` `#prompt-engineering`


# Text Chunking Packages 

- **Key formula**: `max_context = input_tokens + output_tokens`
- **Popular tokenizers**: NLTK, spaCy, **tiktoken** (focus of the section)

---

Tags: `#chunking` `#tokenizers` `#tiktoken`



## Text Chunking with Tiktoken

- **Tiktoken** is a fast byte‑pair encoding (BPE) tokenizer designed for OpenAI models.
- **Advantages**:
  - **Accurate token breakdown** – essential for checking if text exceeds a model’s context length.
  - **Effective resource utilisation** – helps optimise API usage and balance cost.

---

## Encodings

- Encodings define how text is converted into tokens. Different OpenAI models use different encodings.

| Encoding name | OpenAI models |
|---------------|----------------|
| `c100k_base` | GPT‑4, GPT‑3.5‑turbo, text‑embedding‑ada‑002 |
| `p50k_base` | Codex models, text‑davinci‑002, text‑davinci‑003 |
| `r50k_base` (or `gpt2`) | GPT‑3 models like davinci |

---

Tags: `#tiktoken` `#tokenization` `#encodings` `#openai`


# Understanding the Tokenization of Strings

- **Token length varies**: A token can be a single character (`t`) or an entire word (`great`).
- **Spaces can be part of a token**: e.g., `" is"` instead of `"is"`. This preserves original formatting and captures linguistic patterns.
- **Adaptability**: Tokenisation handles complex scripts (tokens shorter than a character) and space‑less languages (tokens longer than a word).

---

Tags: `#tokenization` `#tiktoken` `#nlp`


# Estimating Token Usage for Chat API Calls

- ChatGPT models (e.g., GPT‑3.5‑turbo, GPT‑4) use tokens similarly to completion models, but the **message‑based structure** makes counting trickier.
- The `num_tokens_from_messages()` function (provided in the chapter) estimates token usage for a list of messages.
- It accounts for:
  - Model‑specific overhead (`tokens_per_message`, `tokens_per_name`).
  - Different encodings (default: `cl100k_base`).
  - Updates over time (warnings for generic `gpt-3.5-turbo` or `gpt-4`).
- **Message roles**: `system`, `user`, `assistant`.
- **Example payload** (Example 3‑6) shows a conversation with system instructions and user‑assistant examples, followed by a user query.
- The function helps developers stay within context limits and optimise API costs.

```python
def num_tokens_from_messages(messages,model = 'gpt-3.5-turbo-0613'):  
    '''return the number of tokens used by a list of message'''  
    try:  
        encoding = tiktoken.encoding_for_model('cl100k_base')  
    except KeyError:  
        print('Warning: model not found.Using cl100k_base encoding.')  
        encoding = tiktoken.get_encoding('cl100k_base')  
    if model in {  
        'gpt-3.5-turbo-0613',  
        'gpt-3.5-turbo-16k-0613',  
        'gpt-4-0314',  
        'gpt-4-32k-0314',  
        'gpt-4-0613',  
        'gpt-4-32k-0613'  
    }:  
        tokens_per_message = 3  
        tokens_per_name = 1  
    elif model== 'gpt-3.5-turbo-0301':  
        tokens_per_message = 4 # 每条消息遵循 <start>{role/name}\n{content}<end/>\n        tokens_per_name = -1# 如果有 name，则 role 被省略  
    elif 'gpt-3.5-turbo' in model:  
        print('''Warning:gpt-3.5-turbo may update over time.Returning num tokens assuming gpt-3.5-turbo-0613''')  
        return num_tokens_from_messages(messages,model= 'gpt-3.5-turbo-0613')  
    elif 'gpt-4' in  model:  
        print('''Warning:gpt-4 may update over time.Returning num tokens assuming gpt-4-0613''')  
        return num_tokens_from_messages(messages,model = 'gpt-4-0613')  
    else:  
        raise NotImplementedError(  
            f'''num_tokens_from_message() is not implemented for model {model}'''  
        )  
    num_tokens = 0  
    for message in messages:  
        num_tokens+=tokens_per_message  
        for key,value in message.items():  
            num_tokens+=len(encoding.encode(value))  
            if key == 'name':  
                num_tokens+=tokens_per_name  
    num_tokens+=3# 每条回复都以 <start>{assistant}<message/> 作为前缀  
    return num_tokens
```

```python
example_messages = [  
    {  
        "role": "system",  
        "content": '''You are a helpful, pattern-following assistant that  
translates corporate jargon into plain English.''',  
    },  
    {  
        "role": "system",  
        "name": "example_user",  
        "content": "New synergies will help drive top-line growth.",  
    },  
    {  
        "role": "system",  
        "name": "example_assistant",  
        "content": "Things working well together will increase revenue.",  
    },  
    {  
        "role": "system",  
        "name": "example_user",  
        "content": '''Let's circle back when we have more bandwidth to touch  
base on opportunities for increased leverage.''',  
    },  
    {  
        "role": "system",  
        "name": "example_assistant",  
        "content": '''Let's talk later when we're less busy about how to  
do better.''',  
    },  
    {  
        "role": "user",  
        "content": '''This late pivot means we don't have  
time to boil the ocean for the client deliverable.''',  
    },  
]  
  
for model in ['gpt-3.5-turbo-0301','gpt-4-0314']:  
    print(model)  
    #example token count from the function defined above  
    print(f'''{num_tokens_from_messages(example_messages,model=model)} prompt tokens counted by num_tokens_from_messages().''')
```

```result
gpt-3.5-turbo-0301
Warning: model not found.Using cl100k_base encoding.
132 prompt tokens counted by num_tokens_from_messages().
gpt-4-0314
Warning: model not found.Using cl100k_base encoding.
134 prompt tokens counted by num_tokens_from_messages().
```

---

Tags: `#tokenization` `#chat-api` `#tiktoken` `#cost-optimization`


# Sentiment Analysis

- **Definition**: NLP technique to identify, extract, and understand emotions/opinions (positive, negative, neutral) in text.  
  Useful for brand monitoring, market trends, consumer insights.

- **Initial prompt problems** (example: “I love design but battery disappointing”):
  - **Lack of clarity** – no defined output format.
  - **Insufficient examples** – no examples of positive/negative/neutral.
  - **No guidance on mixed sentiments** – how to handle both positive and negative.

- **Improved prompt**:
  - Provides clear examples for each sentiment (positive, negative, neutral).
  - Specifies output format: return **single word** (`positive`, `negative`, or `neutral`).
  - Handles mixed sentiment by returning `neutral`.

- **Output**: `neutral`

- **Why better**:
  - Clear instructions.
  - Examples guide LLM.
  - Concise, machine‑friendly output.

---

Tags: `#prompt-engineering` `#sentiment-analysis` `#nlp` `#classification`


## Techniques for Improving Sentiment Analysis

- **Special characters removal** – Remove emojis, hashtags, punctuation that can skew classification.
- **Lowercase conversion** – Make text uniform (e.g., “Happy” vs “happy”).
- **Spelling correction** – Fix misspellings to reduce misclassification.
- **Domain‑specific content** – Embed industry‑specific terms in the prompt to help the LLM understand jargon and context.

---

## Limitations and Challenges in Sentiment Analysis

- **Sarcasm and irony** – LLMs struggle to detect subtle cues; may misclassify.
- **Context‑specific sentiment** – Domain jargon or cultural expressions require careful guidance or examples.

---

## Least to Most

- **Definition** – A prompt‑chaining technique that generates increasingly detailed information on a topic.
- **How it works** – Each new prompt builds on the previous answer, diving deeper step by step.
- **Application** – Can be used for code generation (e.g., Flask Hello World app).

---

## Planning the Architecture

- **Context** – Flask is a lightweight Python web framework.
- **Task** – Ask LLM to outline the architecture of a simple “Hello World” Flask app.
- **Output outline** (generated by LLM):
  1. Import Flask module.
  2. Create an instance of the Flask application.
  3. Define a route and a view function.
  4. Implement the view function (return “Hello World”).
  5. Run the application (start the development server).

---

Tags: `#sentiment-analysis` `#least-to-most` `#flask` `#prompt-engineering`



## Coding Individual Functions

- **Goal**: Generate a code snippet for a specific function (e.g., a Flask route).
- **Prompt**: “Provide a code snippet for a simple ‘Hello World’ route in Flask.”
- **Output**: A complete Flask route with `@app.route('/')` and `hello_world()` returning `'Hello, World!'`.
- **Explanation** included: imports, app instance, decorator, function, and `app.run()`.

---

## Adding Tests

- **Extension**: Ask the LLM to generate a test case for the previously created function.
- **Prompt**: “Provide an example of a test case for the ‘Hello World’ route in a Flask application.”
- **Output**: A `unittest`‑based test class with `setUp` (test client) and `test_hello_world_route` (checks status code 200 and response data).

---

## Benefits of the Least to Most Technique

- **Progressive exploration** – Complex problems broken into smaller steps → more detailed, accurate info.
- **Flexibility** – Pivot, explore alternatives, or dive deeper as needed.
- **Improved comprehension** – Information delivered in digestible chunks.
- **Collaborative learning** – Iterative refinement between user and LLM.

---

## Challenges with the Least to Most Technique

- **Overreliance on previously generated knowledge** – Long tasks may lose initial context due to limited context window.
- **Dependence on prior prompts** – Each step’s quality depends on the previous output; errors can propagate.
- **Evaluation needed** – Always assess the quality of each intermediate response.

---

## Role Prompting

- **Definition**: Assign a specific role or character to the AI (e.g., “tech reviewer” for MongoDB).
- **Example prompt**: “I want you to act as a tech reviewer. … My first request is: MongoDB.”
- **Output**: In‑depth review covering features, pros, cons, comparisons, conclusion.

### Benefits
- Focused, contextually appropriate, tailored responses.
- Enhances creativity (unique perspectives).

### Challenges
- Risk of bias or stereotyping based on assigned role.
- Maintaining consistency over long interactions (model may drift off‑topic).

### When to Use Role Prompting
- Elicit specific expertise.
- Tailor response style (formal, casual, humorous).
- Encourage creative responses.
- Explore diverse perspectives.
- Enhance user engagement.

- **Best practice for OpenAI**: Add the role in the **System Message** for chat models.

---

## GPT Prompting Tactics

- **Transition paragraph** introducing additional tactics:
  - Managing hallucinations with reference text.
  - Providing critical thinking time.
  - Task decomposition.
- These tactics are recommended by OpenAI and each applies one or more of the five prompting principles from Chapter 1.

*(Note: The detailed tactics (e.g., “Avoiding Hallucinations with Reference”) are covered in subsequent pages, but the heading “GPT Prompting Tactics” marks the start of this section.)*

---

Tags: `#least-to-most` `#role-prompting` `#gpt-tactics` `#prompt-engineering`



# Avoiding Hallucinations with Reference

## Core Idea
- Instruct the model to answer **only using provided reference text**.
- Reduces hallucinations by grounding responses in authoritative information.

## Two Main Techniques

### 1. Answer‑or‑refusal approach
- Provide reference text (e.g., articles within triple quotes).
- Model must follow rules:
  - If answer is in the reference → answer from it.
  - If not found → return `"I could not find an answer"`.
- Example prompt includes positive/negative example responses.
- **Benefit**: Clear, safe, and predictable output; avoids made‑up answers.

### 2. Answer with citations
- Model must answer **using only the document** and **cite the exact passage(s)**.
- Citation format: `[“citation”: “...”]`
- If insufficient information → `"Insufficient information."`
- **Extra benefit**: Citations can be automatically verified by matching against the source document.

## Prompt Design Principles (from Chapter 1)
- **Give direction** – tell the model how to find answers and what to do when no answer exists.
- **Specify format** – define the response structure (e.g., citation format, refusal phrase).

## Practical Considerations
- Works best when the reference text is **relevant and concise**.
- For long documents, dynamic retrieval (e.g., chunking + search) may be needed to fit context windows.

---

Tags: `#hallucinations` `#reference-text` `#citations` `#prompt-engineering`



# Give GPTs “Thinking Time” 

- **Core idea**: Instruct the model to reason step‑by‑step (e.g., “solve from first principles”) before giving a final answer.
- **Benefit**: Often leads to **more accurate responses**.
- **Example prompt**:  
  *“First, try to solve the problem on your own. Then, see if your answer matches the proposed solution. Don’t judge the given answer until you’ve tried solving it yourself.”*
- **Example task**: A word problem about apples – model breaks down the steps, then verifies its result against the proposed solution.
- **Advanced technique**: **Inner monologue** – ask the model to generate reasoning *without* showing it to the user (useful for tutoring, where revealing the solution prematurely would spoil the learning process).

---

Tags: `#thinking-time` `#chain-of-thought` `#inner-monologue` `#prompt-engineering`

# The Inner Monologue Tactic 

- **Purpose**: Hide the model’s reasoning process from the user while still allowing the model to think step‑by‑step. Useful for tutoring, where revealing the solution prematurely would spoil learning.

- **How it works**:
  - The model is instructed to structure its internal reasoning within **triple quotes** (`"""`) – these sections are meant to be removed before showing the final output to the user.
  - Only the final, user‑facing response (e.g., a hint) is presented without the delimiters.

- **Example steps** (given in the prompt):
  1. **Solve the problem** – model works out its own solution (inside `"""`).
  2. **Compare solutions** – model compares its answer with the user’s (inside `"""`).
  3. **Prepare a hint** – if the user is wrong, model creates a guiding hint (inside `"""`).
  4. **Deliver the hint** – model outputs the hint without triple quotes (e.g., under a `# Hint:` heading).

- **Example scenario**: Probability problem with drawing cards. Model calculates the correct probability (considering both orders), detects that the user’s solution missed one case, and provides a hint without giving the full answer.

- **Key benefit**: Enables **guided learning** – the AI thinks internally, but the user only receives a helpful nudge.

---

Tags: `#inner-monologue` `#thinking-time` `#tutoring` `#prompt-engineering`



## Self-Eval LLM Responses

- **Core idea**: Ask an LLM to critique its own previous output and suggest improvements.
- **Process**:
  1. First prompt: generate initial code (e.g., a “Hello World” function).
  2. Second prompt (using chat history): request improvements (e.g., add type hints, docstrings, default arguments).
- **Outcome**: LLM returns an enhanced version (e.g., `print_message(message: str = "Hello, World!") -> None`).
- **Iteration**: Can be repeated until no further refinements are offered.

---

## Classification with LLMs

- **Definition**: Predicting the class/category of a data point using an LLM.
- **Why LLMs excel**: Pre‑trained on vast data + reasoning ability → effective even with zero or few examples.

### Two main strategies

| Strategy | Description |
|----------|-------------|
| **Zero‑shot learning** | Classify without any prior examples – works surprisingly well. |
| **Few‑shot learning** | Provide a small number of examples → improves output format and accuracy. |

- **Business value**: Rapid prototyping, immediate insights, avoiding lengthy traditional ML pipelines.
- **Caveat**: Traditional ML may still outperform LLMs for some specific problems/training data.

---

Tags: `#self-eval` `#classification` `#zero-shot` `#few-shot` `#prompt-engineering`


# Building a Classification Model 

- **Goal**: Classify text sentiment into three categories: `Compliment`, `Complaint`, or `Neutral`.

- **Method**: Few‑shot learning – provide examples in the prompt.

### Example Prompt (excerpt)

```
Given the statement, classify it as either "Compliment", "Complaint", or "Neutral":
1. "The sun is shining." - Neutral
2. "Your support team is fantastic!" - Compliment
3. "I had a terrible experience with your software." - Complaint

Rules:
- Only return the single classification word.
- Perform classification on text within delimiters.

"""The user interface is intuitive."""
Classification:
```

### Output
`Compliment`

### Good Use Cases for LLM Classification

| Domain | Example categories |
|--------|--------------------|
| Customer reviews | Positive / Negative / Neutral (plus subthemes) |
| Email filtering | Inquiry / Complaint / Feedback / Spam |
| Social media | Praise / Critic / Query / Neutral |
| News articles | Politics / Technology / Environment / Entertainment |
| Résumé screening | Qualified / Overqualified / Underqualified (or by expertise area) |

### Important Warning
Exposing sensitive data (emails, résumés, etc.) risks it being used as future training data by OpenAI.

---

Tags: `#classification` `#few-shot` `#sentiment-analysis` `#prompt-engineering`


# Majority Vote for Classification 

- **Purpose**: Reduce variance and outliers in classification by calling the LLM multiple times and taking the most frequent answer.

- **How it works**:
  - Send the same classification prompt several times (e.g., 3 times).
  - Collect the responses.
  - Use a `most_frequent_classification()` function to pick the label that appears most often.

- **Trade‑offs**:
  - **Pros**: More robust against occasional weird interpretations.
  - **Cons**: Higher latency and increased cost (multiple API calls).

- **Example code snippet** (simplified):
  ```python
  responses = []
  for i in range(3):
      response = client.chat.completions.create(...)
      responses.append(response.choices[0].message.content.strip())

  def most_frequent_classification(responses):
      count_dict = {}
      for r in responses:
          count_dict[r] = count_dict.get(r, 0) + 1
      return max(count_dict, key=count_dict.get)
  ```

- **Typical use case**: Sentiment classification where a single inference might be ambiguous.

---

Tags: `#classification` `#majority-vote` `#ensemble` `#prompt-engineering`

# Criteria Evaluation

- **Problem**: Manual rating (e.g., thumbs‑up/down) is expensive, tedious, and requires qualified humans.
- **Alternative**: Use a **more sophisticated LLM** (e.g., GPT‑4) to evaluate outputs of smaller models (e.g., GPT‑3.5‑turbo).
- **Evidence**: Mixed – some studies claim LLMs are human‑level evaluators, others find inconsistencies. In practice, GPT‑4 gives consistent results across many tasks.
- **Example** (as shown in the chapter):
  - Generate 10 answers to “What is the meaning of life?” using GPT‑3.5‑turbo (alternating concise / verbose style).
  - Use GPT‑4 with a system prompt: `“You are assessing conciseness… Return 1 if concise, 0 if not.”`
  - GPT‑4 correctly rated concise answers as `1` and verbose as `0`.

- **Performance**: For simple ratings (e.g., conciseness) GPT‑4 achieves near 100% accuracy. For complex ratings, evaluate the evaluator (false positives / false negatives) using test cases.

- **Trade‑off**: LLM‑based evaluation is much cheaper and faster (minutes instead of days), but can suffer from latency/rate limits and cumulative cost. Where possible, use programmatic checks (e.g., response length) before calling an LLM.

---

Tags: `#evaluation` `#criteria-evaluation` `#llm-as-judge` `#gpt-4` `#prompt-engineering`


# Meta Prompting – Summary

- **Definition**: Creating prompts that generate other prompts – a prompt for a prompt. The generated prompts are then used to produce content (text, images, video, etc.).
![[Figure 3-8. Utilizing an LLM to generate image prompts for MidJourney’s image creation in the process of crafting a children’s book.png]]
- **Example (children’s book)**:
  1. Use GPT-4 to write a children’s story.
  2. Instruct GPT-4 to generate **image prompts** for each scene.
  3. Feed those prompts into image models (Midjourney, Stable Diffusion) to create illustrations.

- **Key benefits**:
  - **Image generation from product descriptions** – derive visual prompts from text.
  - **Style/feature prompts** – create a style guide prompt from a few blog posts, capturing multiple features.
  - **Optimising prompts for specific goals** – given a prompt and a goal, ask the LLM to refine the prompt to better achieve that goal.

- **Practical meta‑prompt example** (copywriting):
  - Task: create a copywriting guide so ChatGPT can imitate a writer’s style.
  - Input: blog post text + instructions to extract style features.
  - Output: a detailed prompt listing features (clear language, subheadings, technical terminology, etc.).
  - **Enhancement**: provide URLs of additional blog posts → GPT-4 reads them and produces an **improved, more specific style guide** (e.g., adding step‑by‑step instructions, visual elements, common pitfalls, ethical considerations).

- **Broader impact**: Meta prompting enables dynamic, multi‑faceted prompts, expands application scope, and can be a game‑changer for working with LLMs.

---

Tags: `#meta-prompting` `#prompt-engineering` `#gpt-4` `#image-generation` `#style-guide`

# Chapter 3 Summary – Standard Practices for Text Generation with ChatGPT

- **Key lessons**:
  - Giving clear directions and examples is crucial for obtaining desired outputs.
  - Hands‑on experience with extracting structured data from hierarchical lists using regular expressions in Python.
  - Using nested data structures like **JSON** and **YAML** to produce robust, parsable outputs.

- **Prompt engineering techniques covered**:
  - **Explain it like I’m five** – simplifying complex text.
  - **Role prompting** – assigning a persona to guide style and content.
  - **Meta prompting** – generating prompts that generate other prompts (for text, images, etc.).

- **Next chapter preview**: Use **LangChain**, a popular LLM package, to build more advanced prompt engineering workflows.

---

Tags: `#summary` `#prompt-engineering` `#json` `#yaml` `#role-prompting` `#meta-prompting` `#langchain`


[[Chapter4 Advanced Techniques for  Text Generation with LangChain]]


[[README]]