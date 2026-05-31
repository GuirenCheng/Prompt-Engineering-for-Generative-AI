[[Chapter5 Vector Databases with FAISS and Pinecone]]
# Chapter 6：**Autonomous Agents with Memory and Tools**

> Book：《Prompt Engineering for Generative AI》 
> Chapter goal: 
 
 --- 

# Overview of the core of this chapter
 Summarize this chapter in one sentence： 



---


## Introduction (Agents Overview)

- This chapter covers **chain‑of‑thought reasoning** and how LLMs can act as **agents** to solve complex problems by breaking them down into smaller components.
- Autonomous agents consist of:
  - **Inputs** – stimuli from the environment (text, sensor data, etc.)
  - **Goal or reward function** – defines success (e.g., reach a state or maximise cumulative reward)
  - **Available actions** – the set of permissible actions the agent can take

- Agents loop through: get action → execute → observe → repeat until finished.

---

## Chain-of-Thought (CoT) 

**Definition**  
CoT guides an LLM through a series of logical steps or intermediate reasoning to reach a conclusion. It forces the model to “think” before answering, breaking complex tasks into manageable parts.

**Key practices**  
- Ask the LLM to provide explanations for its decisions.
- Plan multiple steps before deciding on a final answer.
- Include the phrase **“step‑by‑step”** in the prompt to trigger CoT.

**Example** (ineffective vs effective)

| Prompt | Output |
|--------|--------|
| *Create a marketing plan for a new software product.* | Generic list (social media, email, discounts, influencers, webinars) – no reasoning, no product specifics. |
| *Create a detailed marketing plan for a new project management software (SMBs, $20k budget, digital channels, step‑by‑step).* | Detailed plan with market research, branding, email marketing, personalised onboarding – demonstrates CoT. |

**Key lesson**  
- Without CoT, the LLM gives shallow, generic answers.
- With CoT (and specific constraints like budget, audience, and the phrase “step‑by‑step”), the response becomes relevant, structured, and actionable.

**Principle applied**  
- **Give Direction** – use “step‑by‑step” to encourage reasoning; provide concrete details (budget, product type) to focus the output.

---

Tags: `#chain-of-thought` `#agents` `#reasoning` `#prompt-engineering`



# Agents – Summary

## Core Concept
An **agent** perceives its environment, takes actions, and makes decisions to achieve predefined goals. In generative AI, agents are built on LLMs and can execute functions, observe results, and iteratively decide the next action.

## Agent Loop (Pseudocode)
```
next_action = agent.get_action(...)
while next_action != AgentFinish:
    observation = run(next_action)
    next_action = agent.get_action(..., next_action, observation)
return next_action
```

## Three Principal Components of an Agent

| Component | Description |
|-----------|-------------|
| **Inputs** | Sensory data from the environment (text, images, audio, thermal signals, etc.). For LLMs, inputs are primarily text (but can be transcribed from other modalities). |
| **Goal or reward function** | Defines success. In goal‑based systems, the agent reaches a specific state. In reward‑based systems, it maximises cumulative rewards over time. |
| **Available actions** | The set of permissible actions (action space). Adding tools expands the action space. |

## Example: Self‑Driving Car
- **Inputs**: camera, LIDAR, ultrasonic sensors → data about vehicles, pedestrians, road conditions.
- **Goal/Reward**: safe navigation from A to B; positive reward for safe distance, speed limits; negative reward for hard braking or lane departure. Tesla uses “miles without intervention” as reward.
- **Actions**: accelerate, decelerate, turn, change lanes, etc.

## Adapting to LLMs
- **Inputs**: any information can be transformed into text (e.g., video transcriptions, musical notation, data structures).
- **Goal‑driven directives**: defined in the prompt. A well‑crafted prompt charts the LLM’s reasoning path, breaking the overarching objective into systematic steps.
- **Available actions**: extendable via **tools** (API calls, database queries, external systems). Tools can be written in any language.

## Additional Components for LLM Agents
- **Memory**: store state between agent steps (essential for chatbots to remember conversation history).
- **Agent planning/execution strategies**: combine high‑level planning with low‑step execution.
- **Retrieval**: fetch relevant information (vector similarity, SQL queries, etc.) to augment context.


Tags: `#agents` `#llm-agents` `#react` `#memory` `#tools`


[[Chapter7 Introduction to Diffusion Models for Image Generation]]

[[README]]