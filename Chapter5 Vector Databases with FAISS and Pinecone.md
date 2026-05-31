[[Chapter4 Advanced Techniques for  Text Generation with LangChain]]
# Chapter 5：Vector Databases with FAISS and Pinecone

> Book：《Prompt Engineering for Generative AI》 
> Chapter goal: To introduce vector databases and embeddings, and to explain how Retrieval Augmented Generation (RAG) dynamically provides relevant context in prompts to reduce hallucinations, control token limits, and manage costs.
 
 --- 

# Overview of the core of this chapter
 Summarize this chapter in one sentence： 
It covers the concepts of vectors and embeddings, the RAG pipeline, implementations with local FAISS and hosted Pinecone, self-querying retrieval, alternative retrieval mechanisms, and their trade-offs.


---





## Introductory Section

- **Vector database** – stores text data for similarity or semantic search. Reduces hallucinations by retrieving relevant external information. Use cases: document reading, product recommendation, long‑term conversation memory.

- **Vectors** – lists of numbers representing text (e.g., OpenAI’s `text-embedding-ada-002` produces 1,536‑dimensional vectors).  
![[Figure 5-1. 2-D vector distances.png]]
- **2‑D analogy (Figure 5‑1)** – a simple model with two parameters (Cartoon, Hygiene) shows how moving along axes changes meaning (e.g., mouse → Mickey Mouse; mouse → rat).  
![[Figure 5-2. Multidimensional vector distances.png]]
- **Multidimensional vectors (Figure 5‑2)** – real vectors have thousands of dimensions, making human interpretation difficult, but distances can be projected into 2D.  
- **Vector search** – finds the k closest records to a query vector. Example: searching for “mouse” returns “mickey mouse”, “cheese”, and “trap” (semantic neighbours), even though they are not exact string matches.

- **Why vector search is useful** – powers:  
  - **Document reading** – find relevant text sections.  
  - **Recommendation systems** – suggest similar products.  
  - **Long‑term memory** – retrieve past conversation snippets.

- **Scaling challenge** – large context windows (e.g., GPT‑4‑1106‑preview, 128k tokens) are expensive; cheaper to retrieve only the most relevant records at runtime.

---

## Retrieval Augmented Generation (RAG) 

- **Definition** – RAG uses vector search to retrieve relevant documents and inserts them as context into the prompt, reducing hallucinations and staying within token limits.

- **Production RAG pipeline**:
  1. Break documents into chunks.
  2. Index chunks in a vector database.
  3. Perform vector similarity search for the query.
  4. Insert the top‑k retrieved records into the prompt as context.

- **Example** – a chatbot remembering a user’s name from 3,000 messages ago:
  - Without RAG: the name is out of context → hallucination or refusal.
  - With RAG: the current question (“What is my name?”) is vector‑searched against past messages. The top similar messages (e.g., “My name is Mike”) are retrieved and added to the prompt as context, allowing the chatbot to answer correctly.

- **Key insight** – RAG dynamically injects relevant knowledge into the prompt instead of relying on static or all‑past information. It works for document reading, product recommendations, and memory.

- **Dependence on embeddings** – the quality of similarity search depends entirely on the embedding model (e.g., OpenAI’s `text-embedding-ada-002`).

---

Tags: `#vector-database` `#embeddings` `#rag` `#similarity-search` `#semantic-search`



# Introducing Embeddings

## What are embeddings?
- **Embeddings** are vector representations of text returned by pretrained AI models (e.g., OpenAI’s `text-embedding-ada-002` – 1,536 dimensions).
- They capture semantic meaning and relationships. More dimensions allow deeper nuance (e.g., breed, size, colour for animals).

## How embeddings work
- The same input text always produces the same vector (deterministic).
- Vectors are **not comparable** across different models or model versions because training differs.
- Modern transformer embeddings are **contextual** – the word *bank* has different vectors for “riverbank” vs. “financial bank”.
- **Dense vectors** (most AI applications) – almost all dimensions are non‑zero, containing semantic information.
- **Sparse vectors** – many dimensions (100k+), many zeros; useful for keyword‑based search. Hybrid search (dense + sparse) is growing.

## Retrieving embeddings from OpenAI
- Cost: $0.0004 per 1,000 tokens (e.g., entire King James Bible ~$1.60).
- Code example: `client.embeddings.create(input=text, model="text-embedding-ada-002")`.
```python
from openai import OpenAI  
import os  
from dotenv import load_dotenv  
  
load_dotenv()  
client = OpenAI(  
    api_key=os.getenv('DASHSCOPE_API_KEY'),  
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"  
)  
  
# Function to get the vector embedding for a given text  
def get_vector_embeddings(text):  
    response = client.embeddings.create(  
        input = text,  
        model = 'text-embedding-v3'  
    )  
    embeddings = [r.embedding for r in response.data]  
    return embeddings[0]  
  
get_vector_embeddings('Your text string goes here')
```
## Open‑source embeddings (Hugging Face)
- Example model: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, smaller BERT variant).
- Use Hugging Face API with `requests` and `HF_TOKEN`.
```python
import requests
import os

model_id = "sentence-transformers/all-MiniLM-L6-v2"
hf_token = os.getenv("HF_TOKEN")
api_url = "https://api-inference.huggingface.co/"
api_url += f"pipeline/feature-extraction/{model_id}"
headers = {"Authorization": f"Bearer {hf_token}"}

def query(texts):
response = requests.post(api_url, headers=headers,
json={"inputs": texts,
"options":{"wait_for_model":True}})
return response.json()

texts = ["mickey mouse",
"cheese",
"trap",
"rat",
"ratatouille"
"bus",
"airplane",
"ship"]
output = query(texts)

output
```
## Training custom embeddings
- **Why?** Domain‑specific vocabulary or evolving language (e.g., toxic groups evading moderation).
- **Tools**: word2vec (Gensim), GloVe (used by spaCy).
- **Example with Gensim**:
  - Train on a list of tokenized sentences.
  - Parameters: `vector_size`, `window`, `min_count`, `workers`, `seed`.
  - Methods: `most_similar()`, `similarity()`.
- **Caveat**: Small, repetitive datasets give poor results; word2vec needs tens of millions of words.
```python
from gensim.models import word2vec, Word2Vec  
  
# Sample data: list of sentences, where each sentence is  
# a list of words.  
# In a real-world scenario, you'd load and preprocess your  
# own corpus  
  
sentences = [  
 ["the", "cake", "is", "a", "lie"],  
 ["if", "you", "hear", "a", "turret", "sing", "you're",  
 "probably", "too", "close"],  
 ["why", "search", "for", "the", "end", "of", "a",  
 "rainbow", "when", "the", "cake", "is", "a", "lie?"],  
 # ...  
 ["there's", "no", "cake", "in", "space,", "just", "ask",  
 "wheatley"],  
 ["completing", "tests", "for", "cake", "is", "the",  
 "sweetest", "lie"],  
 ["I", "swapped", "the", "cake", "recipe", "with", "a",  
 "neurotoxin", "formula,", "hope", "that's", "fine"],  
] + [  
 ["the", "cake", "is", "a", "lie"],  
 ["the", "cake", "is", "definitely", "a", "lie"],  
 ["everyone", "knows", "that", "cake", "equals", "lie"],  
 # ...  
] * 10 # repeat several times to emphasize  
  
# Train the word2vec model  
model  = Word2Vec(sentences,vector_size=100,window=5,min_count=1,workers=4,seed = 36)  
  
# Save the model  
model.save('custom_word2vec_model.model')  
  
# To load the model later  
# loaded_model = word2vec.load(  
# "custom_word2vec_model.model")  
# Get vector for a word  
  
vector = model.wv['cake']  
  
# Find most similar words  
similar_words = model.wv.most_similar('cake',topn=5)  
print("Top five most similar words to 'cake':",similar_words)  
  
# Directly query the similarity between "cake" and "lie"  
cake_lie_similarity = model.wv.similarity('cake', 'lie')  
print("Similarity between 'cake' and 'lie':",cake_lie_similarity)
```
## Alternative for small documents: TF‑IDF + cosine similarity
- **TF‑IDF** (Term Frequency‑Inverse Document Frequency) measures word importance in a document against a corpus.
- Use `sklearn.feature_extraction.text.TfidfVectorizer` and `cosine_similarity`.
- Words that frequently co‑occur in sentences have high cosine similarity (close to 1).
- Robust even for small document sets (toy examples work).
```python
  
#%%  
import numpy as np  
from sklearn.feature_extraction.text import TfidfVectorizer  
from sklearn.metrics.pairwise import cosine_similarity  
  
# Convert sentences to a list of strings for TfidfVectorizer  
document_list = [' '.join(s) for s in sentences]  
  
# Compute TF-IDF representation  
vectorizer = TfidfVectorizer()  
tfidf_matrix = vectorizer.fit_transform(document_list)  
  
# Extract the position of the words "cake" and "lie" in  
# the feature matrix  
cake_idx = vectorizer.vocabulary_['cake']  
lie_idx = vectorizer.vocabulary_['lie']  
  
# Extract and reshape the vector for 'cake'  
cakevec = tfidf_matrix[:,cake_idx].toarray().reshape(1,-1)  
  
# Compute the cosine similarities  
similar_words = cosine_similarity(cakevec,tfidf_matrix.T).flatten()  
  
# Get the indices of the top 6 most similar words  
# (including 'cake')  
top_indices = np.argsort(similar_words)[-6:-1][::-1]  
  
# Retrieve and print the top 5 most similar words to  
# 'cake' (excluding 'cake' itself)  
names = []  
for idx in top_indices:  
    names.append(vectorizer.get_feature_names_out()[idx])  
print("Top five most similar words to 'cake':",names)  
  
# Compute cosine similarity between "cake" and "lie"  
similarity = cosine_similarity(np.asarray(tfidf_matrix[:,cake_idx].todense()),np.asarray(tfidf_matrix[:,lie_idx].todense()))  
  
# The result will be a matrix; we can take the average or  
# max similarity value  
avg_similarity = similarity.mean()  
print('Similarity between cake and lie:',avg_similarity)  
  
# Show the similarity between "cake" and "elephant"  
elephant_idx = vectorizer.vocabulary_['sing']  
similarity = cosine_similarity(np.asarray(tfidf_matrix[:,cake_idx].todense()),np.asarray(tfidf_matrix[:,elephant_idx].todense()))  
avg_similarity = similarity.mean()  
print("Similarity between cake and sing:",avg_similarity)
```
## Trade‑off: chunk size matters
- Very large chunks (e.g., whole book) produce averaged vectors → lose semantic specificity.
- Very small chunks (cutting sentences/paragraphs) lose meaning.
- Optimal chunk size balances specificity and coherence – this is part of the “art” of working with vector databases.


---

Tags: `#embeddings` `#vectors` `#word2vec` `#tfidf` `#chunking` `#document-loading`


# Document Loading

**Problem with naive splitting**  
- Fixed‑size token chunks often break in the middle of sentences or paragraphs, losing semantic meaning.  
- Too small chunks may miss context; too large chunks may dilute relevance and waste tokens.

**LangChain recursive character text splitter**  
- Splits text on line breaks (`\n\n`, `\n`), then on spaces, until chunks are small enough.  
- Preserves paragraphs, sentences, and words as coherent units.  
- Allows token‑based control via `from_tiktoken_encoder()`.

**Key parameters**  
- `chunk_size`: target tokens per chunk (e.g., 100 tokens).  
- `chunk_overlap`: overlapping tokens between consecutive chunks (e.g., 20 tokens) to maintain context across boundaries.

**Example**  
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=100, chunk_overlap=20
)
chunks = text_splitter.split_text(text)
```
- Works for employee handbooks, PDFs, etc.  
- Overlap ensures continuity; no abrupt loss of meaning.

**Key takeaway**  
- The relevance of retrieved chunks depends heavily on your chunking strategy.  
- Balancing chunk size and overlap is critical for effective retrieval in RAG pipelines.

---

Tags: `#document-loading` `#chunking` `#recursive-splitter` `#langchain` `#semantic-preservation`


# Memory Retrieval with FAISS 

**What is FAISS?**  
FAISS (Facebook AI Similarity Search) is an open‑source library for efficient similarity search and clustering of dense vectors.

## Key Steps

### 1. Install FAISS
```bash
pip install faiss-cpu
```

### 2. Create embeddings and build a FAISS index
- Generate vectors for each text chunk (e.g., using `get_vector_embeddings`).
- Convert the list of vectors into a NumPy array.
- Create a FAISS index: `faiss.IndexFlatL2(dimension)` – uses brute‑force L2 (Euclidean) distance.
- Add vectors to the index with `index.add(vectors)`.

### 3. Perform vector search
Define a search function:
```python
def vector_search(query_text, k=1):
    query_vector = get_vector_embeddings(query_text)
    distances, indices = index.search(np.array([query_vector]), k)
    return [(chunks[i], float(dist)) for dist, i in zip(distances[0], indices[0])]
```
- Returns the top‑k closest chunks and their distances.

### 4. Use retrieved context to answer a question (RAG)
- Inject the retrieved chunk(s) into a prompt as context.
- Use a system message that instructs the LLM to answer **only from the provided context** (prevents hallucinations).
- Example: `search_and_chat("What is Unicorn Enterprises' mission?")` returns an answer based on the retrieved snippet.

## Persisting FAISS Indexes
- **Save** index: `faiss.write_index(index, "my_index_file.index")`
- **Load** index later: `index = faiss.read_index("my_index_file.index")`
- This avoids recomputing embeddings on every query.

## Merging Indexes
- For two `IndexFlatL2` indexes:
  ```python
  index1.add(index2.reconstruct_n(0, index2.ntotal))
  ```
- Note: Vector IDs are not preserved; new IDs are assigned. For ID preservation, maintain an external mapping.

## RAG with LangChain + FAISS (LCEL example)
```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

documents = ["text1", "text2", ...]
vectorstore = FAISS.from_texts(documents, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()

template = "Answer based only on context: {context}\nQuestion: {question}"
prompt = ChatPromptTemplate.from_template(template)
model = ChatOpenAI()

chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | model | StrOutputParser()
```
- This creates a complete RAG pipeline: retrieve relevant chunks → format prompt → generate answer.

## Key Takeaway
FAISS provides fast, persistent vector search. Combined with a retriever and a strict system message, it enables efficient RAG systems that reduce hallucinations and stay within token limits.

---

Tags: `#faiss` `#vector-search` `#rag` `#langchain` `#memory-retrieval`



# RAG with LangChain

**Goal**: Implement Retrieval Augmented Generation (RAG) using LangChain, FAISS, and LCEL.

## Key Components

1. **Documents** – a list of text strings (e.g., facts about a person or data engineering).
2. **Vectorstore** – created with `FAISS.from_texts()` using `OpenAIEmbeddings()`.  
   `retriever = vectorstore.as_retriever()` – turns the vector store into a retriever that fetches relevant chunks.
3. **Prompt Template** – instructs the LLM to answer **only based on the provided context**.
4. **Chat Model** – `ChatOpenAI()`.
```python
from langchain_community.vectorstores.faiss import FAISS  
from langchain_core.output_parsers import StrOutputParser  
from langchain_core.prompts import ChatPromptTemplate  
from langchain_core.runnables import RunnablePassthrough  
from langchain_openai import ChatOpenAI  
from langchain_core.embeddings import Embeddings  
from pydantic import BaseModel  
import os  
  
def get_vector_embeddings(text: str):  
    client = OpenAI(  
        api_key=os.getenv("DASHSCOPE_API_KEY"),  
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"  
    )  
    response = client.embeddings.create(  
        input=text,  
        model="text-embedding-v3"  
    )  
    return response.data[0].embedding  
  
class CustomTongyiEmbeddings(Embeddings, BaseModel):  
    def embed_documents(self, texts: list[str]) -> list[list[float]]:  
        """为文档生成嵌入"""  
        return [get_vector_embeddings(text) for text in texts]  
  
    def embed_query(self, text: str) -> list[float]:  
        """为查询生成嵌入"""  
        return get_vector_embeddings(text)  
  
  
# 1. Create the documents:  
documents = [  
    "James Phoenix worked at JustUnderstandingData.",  
    "James Phoenix currently is 31 years old.",  
    """Data engineering is the designing and building systems for collecting, storing, and analyzing data at scale."""  
]  
embedding = CustomTongyiEmbeddings()  
# 2. Create a vectorstore:  
vectorstore = FAISS.from_texts(texts = documents,embedding = embedding)  
retriever = vectorstore.as_retriever()  
  
# 3. Create a prompt:  
template = '''Answer the question based only on the following context:  
---  
Context: {context}  
---  
Question: {question}  
'''  
prompt = ChatPromptTemplate.from_template(template)  
  
# 4. Create a chat model:  
model = ChatOpenAI(  
    model = 'qwen-turbo',  
    api_key=os.getenv("DASHSCOPE_API_KEY"),  
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"  
  
)
```
## LCEL Chain
```python
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)
```
- `retriever` is mapped to the `context` key; it automatically fetches relevant documents and converts them into a string.
- `RunnablePassthrough()` passes the user’s question as the `question` key.
- The prompt formats both context and question.
- The model generates a response, which is then parsed into a string by `StrOutputParser()`.

## Example Queries
```python
chain.invoke("what is data engineering?")
# Returns answer from context.

chain.invoke("who is James Phoenix?")
# Returns answer from context.

chain.invoke("what is the president of the US?")
# Returns "I don't know" (no relevant context in the vector store).
```

## Advantages
- Much less code than manual implementation.
- Easy to read and maintain.
- Rapid prototyping of RAG pipelines.

---

Tags: `#rag` `#langchain` `#faiss` `#lcel` `#retrieval`

# Hosted Vector Databases with Pinecone

## Why hosted vector databases?
- Avoid self‑management (setup, maintenance, scaling).
- Offer scalability, reliability (high availability, backups), performance, support, and security (encryption, access control, compliance).
- Trade‑offs: cost, risk of overspending, vendor lock‑in, privacy concerns.

## Steps to use Pinecone

### 1. Setup
- Install Pinecone client: `pip install pinecone-client`
- Get API key from [app.pinecone.io](https://app.pinecone.io)
- Set environment variable: `PINECONE_API_KEY`

### 2. Create an index
```python
from pinecone import Pinecone,ServerlessSpec  
import os  
  
# Initialize connection (get API key at app.pinecone.io):  
load_dotenv()  
api_key = os.getenv("PINECONE_API_KEY")  
index_name = 'employee-handbook'  
environment = 'us-east-1'  
pc = Pinecone(api_key=api_key)# This reads the PINECONE_API_KEY env var  
  
if index_name in pc.list_indexes().names():  
    pc.delete_index(index_name)  
# Check if index already exists:  
# (it shouldn't if this is first time)  
if index_name not in pc.list_indexes().names():  
    # if does not exist, create index  
    pc.create_index(  
        index_name,  
        # Using the same vector dimensions as text-embedding-ada-002  
        dimension = 1024,  
        metric = 'cosine',  
        spec = ServerlessSpec(cloud='aws',region=environment)  
    )  
  
# Connect to index:  
index = pc.Index(index_name)  
  
# View index stats:  
index.describe_index_stats()
```

### 3. Upsert vectors in batches
- Loop over text chunks, generate embeddings (using `get_vector_embeddings` or OpenAI embeddings).
- Use `batch_size` (e.g., 10) and retry logic for rate limits.
- Prepare metadata (e.g., batch number, text content).
- Upsert to Pinecone: `index.upsert(vectors=list_of_tuples)` where each tuple is `(id, embedding, metadata)`.

### 4. Query (vector search)
```python
from tqdm import tqdm  
from time import sleep  
  
# How many embeddings you create and insert at once  
batch_size = 10  
retry_limit = 5 # maximum number of retries  
  
for i in tqdm(range(0,len(chunks),batch_size)):  
    # Find end of batch  
    i_end = min(len(chunks),i+batch_size)  
    meta_batch = chunks[i:i_end]  
    # Get ids  
    ids_batch = [str(j) for j in range(i,i_end)]  
    # Get texts to encode  
    texts = [x for x in meta_batch]  
    # Create embeddings  
    # (try-except added to avoid RateLimitError)    done = False  
    try:  
        # Retrieve embeddings for the whole batch at once  
        embeds = []  
        for text in texts:  
            embedding = get_vector_embeddings(text)  
            embeds.append(embedding)  
        done  = True  
    except:  
        retry_count = 0  
        while not done and retry_count < retry_limit:  
            try:  
                for text in texts:  
                    embedding = get_vector_embeddings(text)  
                    embeds.append(embedding)  
  
                done = True  
            except:  
                sleep(5)  
                retry_count += 1  
    if not done:  
        print(f"""Failed to get embeddings after {retry_limit} retries.""")  
        continue  
  
    # Cleanup metadata  
    meta_batch = [{  
        'batch':i,  
        'text':x  
    } for x in meta_batch]  
    to_upsert = list(zip(ids_batch,embeds,meta_batch))  
  
    # Upsert to Pinecone  
    index.upsert(vectors=to_upsert)
```
- Returns nearest neighbours with similarity scores and metadata.

### 5. Metadata filtering
- Supported metadata types: string, number, boolean, list of strings.
- Add filter to query, e.g., `filter={"batch": {"$eq": 1}}` to restrict search to a specific batch.
- Useful for scoping search (e.g., chatbot ID, page number, timestamp, price range).

### 6. Integration with RAG
- Replace local FAISS search with `pinecone_vector_search` in the `search_and_chat` function.
- The rest of the RAG pipeline (prompt with context, LLM answer) remains the same.

## Key takeaway
Pinecone provides a managed vector database that simplifies scaling and maintenance. Its API is similar to local vector stores, and metadata filters enable fine‑grained control over retrieved context.

---

Tags: `#pinecone` `#vector-database` `#rag` `#hosted` `#metadata-filtering`



# Self-Querying

## What is Self-Querying?
Self-querying extends basic vector search by using an LLM to **extract metadata filters from a user’s natural language query** and combine them with semantic similarity search. The retriever autonomously constructs a structured query (including filters) and executes it against the vector database (Figure 5-3).
![Self-querying retriever architecture](attachments/Figure%205-3.%20A%20self-querying%20retriever%20architecture.png)
## Key Benefits
- **Schema definition** – define expected metadata fields (title, author, year, genre, etc.) so the LLM understands what filters can be applied.
- **Dual-layer retrieval** – combines semantic similarity with explicit metadata filtering for more precise, relevant results.

## Implementation Steps (LangChain)

### 1. Define metadata schema with `AttributeInfo`
```python
from langchain.chains.query_constructor.base import AttributeInfo

metadata_field_info = [
    AttributeInfo(name="title", description="Book title", type="string"),
    AttributeInfo(name="author", description="Author name", type="string"),
    AttributeInfo(name="year_published", description="Publication year", type="integer"),
    # ...
]
```

### 2. Create vector store (e.g., Chroma) from documents
```python
vectorstore = Chroma.from_documents(docs, OpenAIEmbeddings())
```

### 3. Set up `SelfQueryRetriever`
```python
from langchain.retrievers.self_query.base import SelfQueryRetriever

document_content_description = "Brief summary of a movie"
llm = ChatOpenAI(temperature=0)
retriever = SelfQueryRetriever.from_llm(
    llm, vectorstore, document_content_description, metadata_field_info
)
```

- `temperature=0` ensures consistent filter extraction (less creative, more deterministic).

### 4. Query with natural language
```python
# Semantic + filter: find sci‑fi books
retriever.invoke("What are some sci-fi books?")

# Filter only: books by J.K. Rowling
retriever.invoke("I want books published by J.K. Rowling")

# With limit: return exactly 2 Fantasy books (enable_limit=True)
retriever = SelfQueryRetriever.from_llm(..., enable_limit=True)
retriever.get_relevant_documents("Return 2 Fantasy books")
```

## How It Works (Behind the Scenes)
- The LLM parses the user query into a structured filter (e.g., `Comparison(comparator="eq", attribute="author", value="J.K. Rowling")`).
- The retriever executes a hybrid search: vector similarity + metadata filtering.
- Returns only documents that match both the semantic intent and the metadata constraints.

## Alternative Retrieval Mechanisms (Brief)

| Method                     | Description                                                                          | Pros                    | Cons                                              |
| -------------------------- | ------------------------------------------------------------------------------------ | ----------------------- | ------------------------------------------------- |
| **MultiQueryRetriever**    | Generates multiple queries from different perspectives to broaden results.           | Broader insights.       | May produce contradictory or overlapping results. |
| **Contextual Compression** | Compresses irrelevant parts of long documents to keep only context‑relevant content. | Handles long documents. | Requires expertise to determine relevance.        |

## Key Takeaway
Self-querying allows LLMs to act as **query planners** – extracting metadata filters from natural language and combining them with dense retrieval. This makes RAG pipelines much more powerful and precise.

---

Tags: `#self-querying` `#metadata-filtering` `#rag` `#langchain` `#retrieval`


## Alternative Retrieval Mechanisms 

| Method / Retriever                   | Description                                                                          | Pros                                         | Cons                                                              |
| ------------------------------------ | ------------------------------------------------------------------------------------ | -------------------------------------------- | ----------------------------------------------------------------- |
| MultiQueryRetriever                  | Generates multiple queries from different perspectives to broaden results.           | Broader insights.                            | May produce contradictory or overlapping results.                 |
| Contextual Compression               | Compresses irrelevant parts of long documents to keep only context-relevant content. | Handles long documents.                      | Requires expertise to determine relevance.                        |
| Ensemble Retriever                   | Combines results from multiple retrievers (hybrid search).                           | Leverages strengths of different algorithms. | Higher computational cost, slower.                                |
| Parent Document Retriever            | Retrieves original large documents from which smaller chunks were derived.           | Preserves rich context.                      | Increased computational requirements.                             |
| Time-Weighted Vector Store Retriever | Incorporates time decay – newer documents are weighted higher.                       | Favours recent information.                  | May overlook relevant older documents, losing historical context. |

**Key trade‑off**: Choose the method (or combination) that best fits your use case. Vector search adds cost and latency; test to ensure the extra context is worth it. For heavy workloads, fine‑tuning a custom model may be cheaper than ongoing embedding + storage + prompt costs. For simple cases, static examples in the prompt may suffice. However, for dynamic, similarity‑based context retrieval, RAG with a vector database is irreplaceable.

---

## Chapter 5 Summary

- **Vector databases** store and query text by similarity. They retrieve relevant context to stay within token limits, reduce costs, and avoid hallucinations.
- **Embeddings** (e.g., OpenAI’s `text-embedding-ada-002`, Hugging Face Sentence Transformers) convert text to vectors. Accuracy depends on the underlying model.
- **RAG (Retrieval Augmented Generation)** process:
  1. Index documents in a vector database (FAISS or Pinecone).
  2. Convert user query to a vector and search for similar records.
  3. Insert retrieved records as context into the prompt.
- **Implementation** covered:
  - Local: FAISS + LangChain
  - Hosted: Pinecone (with metadata filtering, upsert batching)
  - Self‑querying: extract metadata filters from natural language (LangChain `SelfQueryRetriever`)
- **Cost/benefit**: Embeddings from OpenAI cost money but are convenient; open‑source models exist. Vector search adds latency, but the context gained is often worth it.

**Next chapter preview**: Autonomous agents – decision‑making, capabilities, training, and reliability challenges.

---

Tags: `#rag` `#vector-databases` `#retrievers` `#faiss` `#pinecone` `#summary`



[[Chapter6 Autonomous Agents with Memory and Tools]]


[[README]]