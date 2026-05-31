  
# Chapter 1: The Five Principles of Prompting 
> Book：《Prompt Engineering for Generative AI》 
> Chapter goal: to master the core five principles prompts that are common across models.
> ---
## 1. Overview of the core of this chapter
 Summarize this chapter in one sentence.： 
>This chapter introduces five general cue principles that are independent of specific models, which can help us to write more stable and reusable AI instructions.
 ---
## 2. Disassembly of the Five Principles 
Here’s a concise English summary for your Obsidian note, based on the three images.

---

### Problem introduction:
#### Naive Prompt Issues
- Vague direction – no style, attributes, or constraints
- Unformatted output – inconsistent length, extra text, hard to parse
- Missing examples – no reference for “good” output
- Limited evaluation – no scalable way to judge quality
- No task division – single prompt does everything

#### How LLMs Work
- Predict next token (~¾ word) based on prompt + probability
- Temperature adds randomness
- Example: after “AnyFit”, “Athletic” (72.35%) more likely than “shoes” (0.88%)

#### Five Principles of Prompting
- Directly address the five issues above
- Optimize for: cost, quality, reliability

#### Key Takeaways
- Small prompt changes → big result differences
- Give examples, style, and output format
- Output can be input for another prompt
- Update examples over time to improve system

---

### 1.Principle 1: Give Direction 

### Core Idea
- Without clear direction, the AI (or even a human) struggles to produce useful output.
- Imagine what context a human would need, then include it in the prompt.

### Techniques for Giving Direction

### (1). Role‑playing / Persona
- Emulate a famous person (e.g., Steve Jobs → `iFitFoot`, Elon Musk → `ShoeX`).
- Dramatically changes results.

### (2). Prewarming / Internal Retrieval
- First ask the model for best practices on the task.
- Then ask it to apply its own advice in the same chat.
- Example: “Give me 5 tips for naming products” → then “Using this advice, give me names for a shoe…”

### (3). Insert External Rules
- Copy trusted external guidelines (e.g., Brandwatch’s 5 golden rules) directly into the prompt.
- Increases length/cost but improves quality.

### (4). Image Generation Direction
- Specify concrete details (e.g., “glass‑top table” vs. “campfire in the woods”).
- Use artist/styles (e.g., “by Van Gogh”) – may require stripping other directions to avoid conflicts.

## Caveats
- **Too little direction** is the more common problem.
- **Too much direction** can create conflicting requirements → model fails. Prioritize the most important element.

---

Tags: `#prompt-engineering` `#give-direction` `#five-principles`


### 2. Principle  2: Specify Format

---

#### Core Idea
- AI models are universal translators – they can convert between languages, data structures (JSON ↔ YAML), and natural language ↔ code.
- Specifying the output format upfront prevents parsing errors, especially in production software.

#### Text Generation Formats
- **JSON** is recommended – universal for APIs, easy to parse (e.g., with Python’s `json` library), and helps detect errors (broken JSON triggers a retry).
- **YAML** is another good choice – human‑readable but still parsable.
- How to enforce format:
  - Leave the JSON incomplete in the prompt (GPT‑4 completes it).
  - Add a system message: *“You are a helpful assistant that only responds in JSON.”*
  - Use model parameters (e.g., “grammars” in Llama models).

#### Example (JSON output for product names)
**Input** includes example JSON objects, then the model returns completed JSON like:
```json
{
  "Product description": "A pair of shoes that can fit any foot size.",
  "Product names": ["FlexFit Footwear", "OneSize Step", "Adapt-a-Shoe", "Universal Walker"]
}
```

#### Image Generation Formats
- Wide range: stock photo, illustration, oil painting, dashcam footage, ice sculpture, **Minecraft**, etc.
- Example: `business meeting ... in Minecraft` → Figure 1-7.

#### Conflicts Between Style (Principle 1) and Format (Principle 2)
- Overlap exists: *Give direction* = style (e.g., Van Gogh). *Specify format* = output type (e.g., stock photo).
- When they clash, **drop the less important element** to get a usable result.
- Also, if you provide a base image (e.g., stock photo) and request a different format, the result is a combination – often problematic. Too many unrelated layers reduce quality.

---

Tags: `#prompt-engineering` `#specify-format` `#five-principles`

### 3.Principle 3：Provide Examples

Here’s an English summary of the **Provide Examples** section for your Obsidian note:

---

#### Core Idea
- A prompt with **no examples** = zero‑shot. The model guesses based on internet average.
- Even **one example** (one‑shot) can dramatically improve accuracy (e.g., 10% → 50% in some tasks).
- Multiple examples = few‑shot learning (famous GPT‑3 paper: *Language Models are Few‑Shot Learners*).

#### Trade‑off: Reliability vs. Creativity
- **3–5 examples** is a sweet spot.
- More examples → more reliable & constrained output → less creative.
- Too many similar examples force the model to copy patterns rigidly (e.g., all animal names → outputs only animal‑related names).

#### Practical Advice
- Examples are especially useful when you are **not a domain expert** – easier than explaining what you like.
- Prompt length limits (Midjourney ~6k chars, free ChatGPT ~32k chars) force you to select **diverse, instructive examples**.
- **Evidence** (Hsieh et al., 2023) suggests **Give Direction** often works better than providing examples. Collecting good examples is not trivial, so try direction first.

#### Image Generation (img2img)
- Providing an example = a **base image** (called img2img in Stable Diffusion).
- Same prompt + different base image → radically different results.
- Caution: check license of the base image; avoid copyrighted images.

---

Tags: `#prompt-engineering` `#provide-examples` `#five-principles` `#few-shot`

### 4.Principle 4:Evaluate Quality


---


#### Core Idea
- Blind prompting (trial and error) is fine for one‑off tasks, but production systems need rigorous evaluation.
- Evaluation methods depend on the task. Standardised *evals* (e.g., OpenAI’s evals framework) exist, but subjective tasks are harder to measure.

#### Simple Manual Rating System
- Use a thumbs‑up / thumbs‑down (or 3/5/10‑point) system in a Jupyter Notebook.
- Steps:
  1. Run multiple prompt variants (e.g., zero‑shot vs few‑shot) several times (e.g., 5 runs each).
  2. Collect responses in a CSV.
  3. Shuffle responses to blind the rater (avoid bias).
  4. Display each response with 👍/👎 buttons; store feedback.
  5. Aggregate scores per variant to compare performance.
- Example output: variant A (zero‑shot) score 0.2, variant B (few‑shot) score 0.6.

#### Programmatic Evaluation Metrics
Beyond manual ratings, you can measure:

| Metric | Description |
|--------|-------------|
| **Cost** | Token usage & model expense |
| **Latency** | Time per request |
| **Calls** | Number of API calls per task |
| **Performance** | External feedback (physics engine, simulator) |
| **Classification** | Accuracy vs rule‑based or another model |
| **Reasoning** | Logical / math correctness against ground truth |
| **Hallucinations** | Frequency of invented terms not in context |
| **Safety** | Unsafe outputs flagged by filter |
| **Refusals** | Rate of incorrect refusal of reasonable requests |
| **Adversarial** | Robustness to prompt injection |
| **Similarity** | BLEU/ROGUE or vector distance to reference texts |

#### Image Generation Evaluation
- **Permutation prompting** – test combinations of formats and quantities (e.g., {stock photo, oil painting, illustration} × {4, 8} people).
- Arrange outputs in a grid to visually compare effects.
- Can also use image classifiers to rate safe content or success‑related features.

#### Key Takeaways
- Even small‑scale testing (≤10 runs) often reveals hidden issues before production.
- Iteration can shorten prompts, reducing cost and latency.
- Human rating is accurate but tedious; programmatic evals enable scaling.
- Feedback data can later be used for fine‑tuning (beats prompt engineering when thousands of examples are available).

---

Tags: `#prompt-engineering` `#evaluate-quality` `#five-principles` `#evals`

### Principle 5：Divide Labor

---
#### Core Idea
- Break complex tasks into smaller, chained AI calls (task decomposition).
- Provides visibility into where failures occur and improves reliability.
- Even a single prompt benefits from “Let’s think step by step” (chain‑of‑thought).

#### Techniques & Examples

##### 1. Self‑Evaluation (Two‑Step)
- First prompt: generate product names.
- Second prompt: rate each name (e.g., 0–10) based on clarity, memorability, USP.
- Model can judge its own output after seeing the full list (avoids blind generation).

##### 2. Multi‑Dimensional Scoring
- Split rating into separate criteria (clarity, memorability, USP communication).
- Combine scores programmatically or present to human for final decision.

##### 3. Chain‑of‑Thought Prompting
- Append `"Let's think step by step"` to improve reasoning and consistency.
- Produces an audit trail for debugging.

##### 4. Meta‑Prompting
- Use one AI model to generate prompts for another.
- Example: ChatGPT describes a product → that description becomes a prompt for DALL‑E / Midjourney to generate an image.

##### 5. Progressive Summarization
- Split long text into chunks → summarize each → summarize the summaries.

##### 6. AI Chaining & Agents
- LangChain: tool for chaining prompts and queries.
- ReAct (Reason + Act), BabyAGI, AgentGPT, AutoGen – agents that plan, observe, act, and evaluate.
- Still early, but promising for complex tasks.

#### Practical Example in the Chapter
1. Generate product names (one prompt).
2. Rate those names (second prompt).
3. Describe the best product in detail (third prompt).
4. Convert description into an image prompt for DALL‑E (fourth prompt).
5. Generate image (fifth model call).

#### Key Takeaways
- AI can do more when you split work into small, focused steps.
- Self‑evaluation catches bad outputs automatically.
- Chaining reduces the cognitive load on each call and improves overall quality.
- “Giving the model time to think” (chain‑of‑thought) works even in a single prompt.

---

Tags: `#prompt-engineering` `#divide-labor` `#five-principles` `#chain-of-thought` `#ai-chaining`

## Summary

---

#### What  Learned
- **Prompt engineering** = developing effective prompts to get desired results from AI models.
- Five key principles:
  1. **Give Direction** – clear style, persona, or context.
  2. **Specify Format** – define output structure (JSON, list, etc.).
  3. **Provide Examples** – use one‑shot or few‑shot to guide the model.
  4. **Evaluate Quality** – set up rating systems (manual or programmatic) to measure performance.
  5. **Divide Labor** – break complex tasks into smaller chained prompts.

#### Applications Shown
- Generating product names and images.
- Role‑playing (e.g., Steve Jobs) changes output dramatically.
- Output quality depends on direction, examples, and format.

#### Trade‑offs & Practical Considerations
- Quality vs. token usage, cost, latency.
- Evaluation methods (thumbs‑up, ground truth, automated metrics).
- Chain‑of‑thought (“let’s think step by step”) improves reasoning.

#### Looking Ahead
- Next chapter: text generation models (history, capabilities, limitations, OpenAI & alternatives).
- Image generation returns in Chapters 7–9.

---

Tags: `#prompt-engineering` `#five-principles` `#summary`



[[Chapter2 Introduction to Large Language Models for Text Generation]]

[[README]]