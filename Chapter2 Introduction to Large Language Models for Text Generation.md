[[Chapter1 The Five Principles of Prompting]]
# Chapter 2: Introduction to Large Language Models
> Book：《Prompt Engineering for Generative AI》 
> Chapter goal: Understand LLM basics, tokenization, transformer, and mainstream model ecosystem. 
 
 --- 

# Overview of the core of this chapter
 Summarize this chapter in one sentence.： 
>Chapter 2 provides an overview of how large language models for text generation work—from tokenization and transformer architectures to training techniques and model comparisons—while emphasizing their capabilities, trade-offs, and the importance of responsible use.



---

# 1. What Are Text Generation Models? 

## Definition
- Text generation models use advanced algorithms to understand text meaning and produce human‑like output.
- Examples: ChatGPT, code generation, real‑time chatbots.

## Key Concept: Tokens
- **Token** = fundamental linguistic unit (sentence, word, or subword).
- Rough conversion: **100 tokens ≈ 75 words**.
- Token count matters for model limits (context window size).

## Tokenization
- Breaking text into tokens – crucial preprocessing step for NLP.
- Common methods:
  - **Byte‑Pair Encoding (BPE)** – most common; efficient with large vocabularies.
  - WordPiece, SentencePiece.
- How BPE works:
  - Start with characters.
  - Merge frequently co‑occurring character pairs into single tokens.
  - Example: “apple” → `a, p, p, l, e` → eventually `appl` as one token.

## Why This Matters
- BPE helps models handle rare or unseen words.
- Makes LLMs adaptable and versatile.

---

Tags: `#llm` `#text-generation` `#tokenization` `#bpe`


## Vector Representations: The Numerical Essence of Language 

### Core Idea
- Words are not just symbols; they are converted into **numerical vectors** (word embeddings).
- Vector: a multi‑dimensional array of numbers: $( w \rightarrow v = [v_1, v_2, ..., v_n] )$
![[Figure 2-1. Semantic proximity of word vectors within a word embedding space.png]]
### How It Works
- During training, models learn patterns in language.
- Words with similar meanings are mapped **close to each other** in a high‑dimensional space (see Figure 2‑1).
- Example: *virtue* and *moral* are neighbours; *walked* and *walking* are neighbours.

### Why It Matters
- Captures **nuanced relationships** between words.
- Allows models to calculate **semantic distance**.
- Enables understanding of context, semantics, and the web of linguistic relationships.

### Visual
- Figure 2‑1 shows semantic proximity of word vectors in embedding space.

---

Tags: `#llm` `#word-embeddings` `#vectors` `#nlp`



## Transformer Architecture 

### Core Idea
- Transformers convert words into numerical vectors and understand their **structural (syntax)** and **semantic (meaning)** relationships.

### How It Works
- Each word becomes a vector.
- The transformer processes all vectors together, not in isolation.
- It uses mathematical operations to produce **new vectors with rich contextual information**:

$$ v_i' = \text{Transformer}(v_1, v_2, ..., v_m)$$

### Self‑Attention Mechanism
- Allows each word to “attend” to all other words in the sentence.
- Words “vote” on the importance of other words for understanding their own meaning.
- This captures **nuanced contextual meanings** and improves interpretation.

![[Figure 2-2. BERT uses an encoder for input data, while GPT has a decoder for output.png]]
### Encoder vs. Decoder (Figure 2‑2)
- **BERT** uses an **encoder** (focused on understanding input).
- **GPT** uses a **decoder** (focused on generating output).

### Key Takeaway
- Transformers consider the whole sentence, leading to contextually rich representations – a major advance over previous models.

---

Tags: `#llm` `#transformer` `#self-attention` `#bert` `#gpt`



## Probabilistic Text Generation 

### Core Idea
- After understanding context, the model generates new text by computing the **likelihood (probability)** of possible next words.

### Mathematical Formulation
- The model calculates:

$$ w_{\text{next}} = \operatorname*{arg\,max} P(w \mid w_1, w_2, \dots, w_m) $$

- It picks the word with the highest probability given the preceding sequence.
![[Figure 2-3. How text is generated using transformer models such as GPT-4.png]]
### Process (Figure 2‑3)
1. Start with input sequence.
2. Predict the most probable next word.
3. Append that word to the sequence.
4. Repeat – using the new, longer sequence as context.

### Outcome
- This iterative process produces **coherent, contextually relevant text**.
- The model essentially “decides” one word at a time, guided by learned probabilities.

### Key Takeaway
- Text generation is a **repeated probabilistic decision** based on the entire preceding context.

---

Tags: `#llm` `#text-generation` `#probability` `#autoregressive`




# Historical Underpinnings 

## Origins
- Transformers introduced in the paper *“Attention Is All You Need”* (Google Brain, 2017).
- Enabled major leaps in NLP, especially from the late 2010s onward.

## The Breakthrough: Attention Mechanism
- Previous models processed text sequentially → limited long‑range understanding.
- **Attention** allows any word to directly relate to any other word, regardless of position.
- No need for context to “travel” through the whole model → better comprehension and **higher efficiency**.

## Impact
- Improved detection of **long‑range dependencies**.
- Outputs become more contextually accurate, fluent, and coherent over long passages.

## Surprising Funding Source
- According to Andrew Ng, much early NLP research (including transformers) was **significantly funded by US military intelligence**.
- Their interest: machine translation, speech recognition (primarily for intelligence).
- This unintendedly accelerated developments beyond translation.

## Training Considerations
- LLMs require vast data (terabytes to petabytes) from internet, papers, books, niche datasets.
- **Risk**: training data contains inherent biases from sources.
- **Recommendation**: use human oversight for responsible, ethical AI.

---

Tags: `#llm` `#transformer` `#attention` `#history` `#bias`


# OpenAI’s Generative Pretrained Transformers 

## Mission
- OpenAI founded to ensure AGI benefits all of humanity.
- GPT series redefined LLM capabilities.

## GPT‑1
- First demonstration of transformer‑based language understanding and generation.
- Laid foundation for future models.

## GPT‑2
- Powerful capabilities → OpenAI hesitated to release due to misuse concerns.
- Ethical concerns at the time (now look modest compared to today’s models).
- Eventually released as **open‑source** → democratized NLP, allowed businesses/researchers to build on pretrained models.

## GPT‑3
- Shift to paid, closed‑source models.
- Major media attention – generated text often indistinguishable from human writing.
- Could write literature, code, etc. Showed seemingly boundless potential.

## GPT‑3.5‑turbo & ChatGPT
- Backed by Microsoft investment: $1B (2019) → later $13B for 49% stake in OpenAI’s for‑profit arm.
- Optimized version: better efficiency, lower cost.
- Made LLMs more accessible for broader use cases.

---

Tags: `#openai` `#gpt` `#llm` `#history`

Here’s an English summary of each sub‑section from **GPT‑3.5‑turbo and ChatGPT** through **Model Comparison**, based on the material you provided.



## GPT‑3.5‑turbo and ChatGPT

- OpenAI, backed by Microsoft (starting with $1B in 2019, later $13B for 49% of the for‑profit arm), released GPT‑3.5‑turbo – an optimised version of GPT‑3 with better efficiency and lower cost.
- To gather real‑world feedback for fine‑tuning, OpenAI created **ChatGPT**, a model fine‑tuned specifically for conversational contexts, enabling natural and meaningful dialogue.
![[Figure 2-4. The fine-tuning process for ChatGPT.png]]
- **Training process of ChatGPT (Figure 2‑4):**
  1. **Collect demonstration data** – human labelers provide examples of desired behaviour on a distribution of prompts.
  2. **Train a supervised policy** – use the demonstration data to fine‑tune GPT‑3.5 with supervised learning.
  3. **Collect comparison data and reinforcement learning** – human labelers rank model outputs; train a reward model; optimise the policy using Proximal Policy Optimization (PPO).
- This process aligns the model with human intent, making it more helpful, honest, and safe.
- By January 2023, ChatGPT reached 100 million active users – the fastest‑growing consumer application in internet history. It is now widely used for customer service, virtual assistance, etc.

---

## GPT‑4

- Released in 2024, GPT‑4 excels at understanding complex queries and generating contextually relevant, coherent text.
- Example: scored 298/400 on the bar exam (90th percentile).
- GPT‑3.5‑turbo is free in ChatGPT; GPT‑4 requires a monthly subscription.
- GPT‑4 uses a **mixture‑of‑experts** approach, producing more accurate and insightful results.
- On May 13, 2024, OpenAI introduced **GPT‑4o** – an advanced model processing text, audio, and vision inputs in real time within a single neural network; faster and more cost‑effective, especially for vision and audio understanding.

---

## Google’s Gemini

- After losing search market share to ChatGPT, Google launched **Bard** (March 21, 2023). Initially its response quality was lower than ChatGPT’s (Figure 2‑5 shows hallucinations about the James Webb Space Telescope).
- Over time, Google added code generation, visual AI, real‑time search, and voice to Bard.
- On March 14, 2023, Google released the **PaLM API** on Google Cloud Platform. (Amazon Web Services followed with Bedrock and Titan FMs in April 2023.)
- In February 2024, Google rebranded Bard to **Gemini** for v1.5, achieving results similar to GPT‑4.
- Google also released two smaller open‑source models based on the same architecture as Gemini – signalling that OpenAI is no longer the only obvious option for integrating state‑of‑the‑art LLMs.

---

## Meta’s Llama and Open Source

- Meta follows an **open‑source strategy**, releasing Llama, Llama 2, and Llama 3 sequentially to foster a collaborative AI ecosystem.
- Open‑source nature encourages rapid innovation – global developer community can identify and fix issues quickly, making models more robust and secure. Large enterprises can adopt them with confidence.
- This democratises access to cutting‑edge AI and enables decentralised innovation, potentially leading to breakthroughs that might not occur in closed environments.
- **Double‑edged sword:** openness also allows malicious actors to exploit the technology. OpenAI shares this concern – some control may be necessary to mitigate dangerous applications.
- Llama models are available in 7B, 8B, and 70B parameter versions on AWS, Google Cloud, Hugging Face, and other platforms.

---

## Leveraging Quantization and LoRA

- Key techniques for open‑source models:
  - **Quantization** – reduces numerical precision of parameters, shrinking model size without significant performance loss.
  - **LoRA (low‑rank approximations)** – optimises network architecture, making models efficient enough to run on consumer‑grade hardware.
- These make fine‑tuning feasible on resource‑constrained environments (individual developers, small businesses, start‑ups), not just high‑powered data centres.

---

## Mistral

- **Mistral 7B** (7.3 billion parameters) from French start‑up Mistral AI – efficient and capable.
- Uses **sliding window attention** (released under Apache open‑source license).
- Many AI engineers have fine‑tuned on top of it, e.g., Zephyr 7b beta.
- **Mixtral 8x7b** – a mixture‑of‑experts model (similar to GPT‑4) achieving results comparable to GPT‑3.5‑turbo.
- For up‑to‑date open‑source model comparisons, see the Chatbot Arena Leaderboard on Hugging Face.

---

## Anthropic: Claude

- **Claude 2** (July 11, 2023) distinguished by its **Constitutional AI** approach – training with a list of rules/values for safety and alignment.
- Notable features: expanded **100,000‑token context window** and file upload capability.
- Larger context window enables summarising long documents and sustaining deep conversations. (Advantage short‑lived – OpenAI released 128K version of GPT‑4 six months later, but competition pushes the field forward.)
- Next‑generation Claude includes:
  - **Opus** – first model to rival GPT‑4 in intelligence.
  - **Haiku** – smaller, lightning‑fast, priced at $0.25 per million tokens (half the cost of GPT‑3.5‑turbo at the time).

---

## GPT‑4 (vision)

- On September 23, 2023, OpenAI introduced **GPT‑4 with Vision** – allows users to instruct GPT‑4 to analyse images alongside text.
- ChatGPT interface updated to accept both images and text as inputs.
- Marks a major trend toward **multimodal models** that seamlessly process multiple data types within one context.

---

## Model Comparison

- At the time of writing, OpenAI dominates the LLM market; GPT‑4 is widely considered the leader.
- Closest competitor: Anthropic.
- Growing excitement around smaller open‑source models (Llama, Mistral), especially for fine‑tuning.
- As open‑source models become *good enough* at more tasks, AI workloads may shift toward local fine‑tuned models.
- Advances in performance and quantization (trading accuracy for size/compute cost) may one day allow running LLMs on mobile phones or other devices.
- To understand what each model is good at, run the same prompt across multiple models and compare responses.
- **Example:** GPT‑4 is much better at following instructions – in a Steve‑Jobs‑style product naming task, GPT‑4 returned correctly formatted `iFit, iShoe, iFlexible`; Claude 3 returned `iFit, iComfort, iSole`; Llama 3 70b returned the correct idea but with extra text (`iFit, iOneSize, iWalkFree`).

---

Tags: `#llm` `#openai` `#gpt` `#claude` `#gemini` `#llama` `#mistral` `#model-comparison`


Here’s an English summary of the **Summary** section at the end of Chapter 2, based on the final page you provided.

---

# Chapter 2 Summary 

## Key Takeaways

- LLMs continue to evolve and will become even more integral to daily life, changing how we interact with technology and each other.

- Understanding the **historical context and capabilities** of these models helps you better use tools for applications like prompt engineering and intelligent virtual agents.

- **Data privacy is crucial** – if a model may use your data for retraining or fine‑tuning, avoid inputting sensitive information.

- **Next chapter preview:** basic prompt engineering techniques for text LLMs, essential skills for getting the most out of powerful models like GPT‑4, and unlocking the true potential of generative AI.

---

Tags: `#llm` `#summary` `#data-privacy` `#next-chapter`



[[Chapter3 Standard Practices for Text Generation with ChatGPT]]


[[README]]