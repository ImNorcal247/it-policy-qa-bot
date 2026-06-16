# IT Policy Q&A Bot
### RAG-powered natural language search over enterprise IT policy documentation

A retrieval-augmented generation (RAG) system that lets anyone ask plain
English questions about IT policies and get accurate, source-attributed
answers in seconds — no more digging through PDFs or wikis.

---

## What It Does

Drop any number of `.txt` policy documents into the `docs` folder and the
bot automatically:

1. **Chunks** documents into overlapping segments for better retrieval accuracy
2. **Embeds** each chunk into a vector database (ChromaDB)
3. **Retrieves** the most relevant chunks for any question using semantic search
4. **Generates** a grounded answer using Claude — citing the source policy
5. **Gates confidence** — if no policy is relevant enough, it says so instead of guessing

---

## Example
Q: Can I use my personal laptop to VPN into the network?
A: According to the Remote Access Policy v3.0, yes — but your personal

device must have the MDM agent installed before VPN access is granted.

Once installed, use Corporate VPN via Cisco AnyConnect with MFA required.
[Sources: Remote Access Policy | Confidence: medium]

---

## Architecture
User Question

│

▼

ChromaDB Semantic Search (finds relevant policy chunks)

│

▼

Confidence Gate (filters out low-relevance matches)

│

▼

Claude generates answer using ONLY retrieved context

│

▼

Answer + Source Attribution + Confidence Score

This is the same architectural pattern used in enterprise tools like
Microsoft Copilot and Glean — built from scratch to understand exactly
how retrieval-augmented generation works under the hood.

---

## Built With

- Python 3.11+
- [Anthropic Claude API](https://www.anthropic.com) (claude-haiku)
- [ChromaDB](https://www.trychroma.com/) for vector storage and semantic search
- Custom chunking with overlap for context preservation
- Metadata tagging for source attribution

---

## Setup & Installation

### Step 1 — Install Python 3.11+

Download from **https://www.python.org/downloads/**

> ⚠️ Check **"Add python.exe to PATH"** during installation

### Step 2 — Get an Anthropic API Key

1. Create an account at **https://console.anthropic.com**
2. Go to **API Keys** → **Create Key**
3. Copy the key (starts with `sk-ant-`)

### Step 3 — Clone the Repository
git clone https://github.com/ImNorcal247/it-policy-qa-bot.git

cd it-policy-qa-bot

### Step 4 — Install Dependencies
pip install anthropic chromadb

### Step 5 — Set Your API Key

**Windows (PowerShell) — permanent:**
Close and reopen PowerShell after running this.

**Mac/Linux:**
export ANTHROPIC_API_KEY="your-key-here"
Add to `~/.bashrc` or `~/.zshrc` to make permanent.

### Step 6 — Add Your Policy Documents

Drop any `.txt` files into the `docs/` folder. Three sample policies
(password, incident response, remote access) are included to start.

### Step 7 — Run the Bot
python bot.py

The bot will run 4 demo questions automatically, then drop into
interactive mode where you can ask your own questions.

---

## Customization

### Adjusting Confidence Threshold

In `bot.py`, the `distance_threshold` parameter controls how strict the
confidence gating is. Lower values are stricter (fewer false positives,
more "I don't know" responses). Default is `1.4`.

```python
def query_policies(collection, question, n_results=3, distance_threshold=1.4):
```

### Adjusting Chunk Size

Larger chunks preserve more context but reduce retrieval precision.
Default is 500 words with 50-word overlap.

```python
def chunk_document(text, filename, chunk_size=500, overlap=50):
```

### Changing the Model

```python
model="claude-haiku-4-5-20251001",   # fast, cheap — good for most use cases
model="claude-sonnet-4-6",           # more capable — better for complex policy interactions
```

---

## About

Built as part of a structured 30-day AI Engineering learning plan,
applying enterprise IT operations experience to practical RAG system
design. Demonstrates document chunking strategy, vector search,
confidence-based escalation, and grounded LLM generation.

**Author:** Nick Waller — [LinkedIn](https://linkedin.com/in/nickpwaller)
