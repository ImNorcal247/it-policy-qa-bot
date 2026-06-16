import chromadb
import anthropic
import os
from pathlib import Path

# Initialize clients
chroma_client = chromadb.Client()
claude_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# ── Load documents from the docs folder ───────────────────────
def load_documents(docs_folder="docs"):
    documents = []
    filenames = []
    
    docs_path = Path(docs_folder)
    
    if not docs_path.exists():
        print(f"Error: '{docs_folder}' folder not found.")
        return [], []
    
    for file_path in docs_path.glob("*.txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            documents.append(content)
            filenames.append(file_path.name)
            print(f"  ✓ Loaded: {file_path.name}")
    
    return documents, filenames

# ── Chunk documents into smaller pieces ───────────────────────
def chunk_document(text, filename, chunk_size=500, overlap=50):
    chunks = []
    ids = []
    metadatas = []
    
    words = text.split()
    start = 0
    chunk_index = 0
    
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        ids.append(f"{filename}_chunk_{chunk_index}")
        metadatas.append({"source": filename, "chunk": chunk_index})
        start += chunk_size - overlap
        chunk_index += 1
    
    return chunks, ids, metadatas

# ── Build the knowledge base ───────────────────────────────────
def build_knowledge_base():
    print("\nLoading policy documents...")
    documents, filenames = load_documents()
    
    if not documents:
        print("No documents found in docs folder.")
        return None
    
    collection = chroma_client.create_collection(name="it_policies")
    
    all_chunks = []
    all_ids = []
    all_metadatas = []
    
    for doc, filename in zip(documents, filenames):
        chunks, ids, metadatas = chunk_document(doc, filename)
        all_chunks.extend(chunks)
        all_ids.extend(ids)
        all_metadatas.extend(metadatas)
    
    collection.add(
        documents=all_chunks,
        ids=all_ids,
        metadatas=all_metadatas
    )
    
    print(f"\n✓ Knowledge base built: {len(all_chunks)} chunks from {len(documents)} documents\n")
    return collection

# ── RAG query function ─────────────────────────────────────────
def query_policies(collection, question, n_results=3, distance_threshold=1.4):
    
    results = collection.query(
        query_texts=[question],
        n_results=n_results
    )
    
    retrieved_chunks = results["documents"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]
    
    # Confidence gating
    confident_chunks = [
        (chunk, meta) for chunk, dist, meta 
        in zip(retrieved_chunks, distances, metadatas)
        if dist < distance_threshold
    ]
    
    if not confident_chunks:
        return {
            "answer": "I couldn't find relevant policy information to answer that question. Please consult your IT policy documentation directly or contact the IT team.",
            "sources": [],
            "confidence": "low"
        }
    
    # Build context with source attribution
    context_parts = []
    sources = []
    for chunk, meta in confident_chunks:
        source = meta["source"].replace(".txt", "").replace("_", " ").title()
        context_parts.append(f"[From: {source}]\n{chunk}")
        if source not in sources:
            sources.append(source)
    
    context = "\n\n".join(context_parts)
    
    message = claude_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        system="""You are an IT policy assistant for a corporate organization.
Answer questions using ONLY the policy documentation provided below.
Be specific, cite the relevant policy where possible, and be concise.
If the documentation doesn't fully answer the question, say so clearly.

POLICY DOCUMENTATION:
""" + context,
        messages=[{"role": "user", "content": question}]
    )
    
    confidence = "high" if distances[0] < 1.0 else "medium"
    
    return {
        "answer": message.content[0].text,
        "sources": sources,
        "confidence": confidence
    }

# ── Main ───────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("IT Policy Q&A Bot")
    print("Powered by Claude + ChromaDB")
    print("=" * 60)
    
    collection = build_knowledge_base()
    if not collection:
        return
    
    # Demo questions
    demo_questions = [
        "How long before passwords expire?",
        "What do I do if I suspect a SEV1 incident?",
        "Can I use my personal laptop to VPN into the network?",
        "How many failed login attempts before an account locks?"
    ]
    
    print("── Demo Questions ──\n")
    for question in demo_questions:
        result = query_policies(collection, question)
        print(f"Q: {question}")
        print(f"A: {result['answer']}")
        print(f"   [Sources: {', '.join(result['sources'])} | Confidence: {result['confidence']}]")
        print("-" * 60)
    
    # Interactive mode
    print("\n── Ask Your Own Questions ──\n")
    while True:
        question = input("\nYour question (or 'quit'): ")
        if question.lower() == "quit":
            break
        result = query_policies(collection, question)
        print(f"\nAnswer: {result['answer']}")
        print(f"\n[Sources: {', '.join(result['sources'])} | Confidence: {result['confidence']}]")

if __name__ == "__main__":
    main()