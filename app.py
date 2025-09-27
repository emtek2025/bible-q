import os
import zipfile
import json
import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

# -------------------------------
# 📦 Unzip Bible if needed
# -------------------------------
ZIP_PATH = "Bible-kjv.zip"
UNZIP_DIR = "Bible-kjv"

if not os.path.exists(UNZIP_DIR):
    if os.path.exists(ZIP_PATH):
        st.info(f"📦 Extracting {ZIP_PATH}...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(UNZIP_DIR)
        st.success("✅ Extraction complete")
    else:
        st.error(f"{ZIP_PATH} not found. Please upload the zip file.")
        st.stop()

# -------------------------------
# 🔍 Detect subfolder if exists
# -------------------------------
subfolders = [f.path for f in os.scandir(UNZIP_DIR) if f.is_dir()]
if len(subfolders) == 1:
    UNZIP_DIR = subfolders[0]
    st.info(f"Detected subfolder inside zip, using path: {UNZIP_DIR}")

# -------------------------------
# 📘 Load Bible Data
# -------------------------------
@st.cache_data
def load_bible(path):
    bible = {}
    if not os.path.exists(path):
        st.error(f"Bible folder '{path}' does not exist.")
        st.stop()

    json_files = [f for f in os.listdir(path) if f.endswith(".json")]
    if not json_files:
        st.error("No JSON files found in Bible folder! Check your ZIP contents.")
        st.stop()

    for filename in json_files:
        file_path = os.path.join(path, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                book_name = data.get("book", filename.replace(".json", ""))
                bible[book_name] = data
            elif isinstance(data, list):
                book_name = filename.replace(".json", "")
                bible[book_name] = {"book": book_name, "chapters": data}
            else:
                st.warning(f"Unknown JSON structure in {filename}")

    if len(bible) == 0:
        st.error("No Bible books loaded! Check your JSON files.")
        st.stop()
    return bible

bible = load_bible(UNZIP_DIR)
st.sidebar.success(f"✅ Loaded {len(bible)} books")

# -------------------------------
# 🔎 Keyword Search
# -------------------------------
def keyword_search(query, bible, max_results=10):
    results = []
    for book_name, book_data in bible.items():
        chapters = book_data.get("chapters", [])
        for c_idx, chapter in enumerate(chapters, start=1):
            chapter_num = chapter.get("chapter", c_idx) if isinstance(chapter, dict) else c_idx
            verse_list = chapter.get("verses", []) if isinstance(chapter, dict) else chapter
            for v_idx, verse_obj in enumerate(verse_list, start=1):
                if isinstance(verse_obj, dict):
                    text = verse_obj.get("text", "").strip()
                    verse_num = verse_obj.get("verse", v_idx)
                else:
                    text = str(verse_obj).strip()
                    verse_num = v_idx
                if query.lower() in text.lower():
                    results.append(f"{book_name} {chapter_num}:{verse_num} — {text}")
                    if len(results) >= max_results:
                        return results
    return results

# -------------------------------
# 🧠 Semantic Search
# -------------------------------
@st.cache_resource
def build_semantic_index(bible):
    verses = []
    refs = []

    for book_name, book_data in bible.items():
        chapters = book_data.get("chapters", [])
        for c_idx, chapter in enumerate(chapters, start=1):
            chapter_num = chapter.get("chapter", c_idx) if isinstance(chapter, dict) else c_idx
            verse_list = chapter.get("verses", []) if isinstance(chapter, dict) else chapter
            for v_idx, verse_obj in enumerate(verse_list, start=1):
                if isinstance(verse_obj, dict):
                    text = verse_obj.get("text", "").strip()
                    verse_num = verse_obj.get("verse", v_idx)
                else:
                    text = str(verse_obj).strip()
                    verse_num = v_idx
                if text:
                    verses.append(text)
                    refs.append(f"{book_name} {chapter_num}:{verse_num}")

    if len(verses) == 0:
        st.error("No verses found. Check your Bible JSON files.")
        st.stop()

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(verses, convert_to_numpy=True, show_progress_bar=False)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return model, index, verses, refs

st.info("⏳ Building semantic index...")
model, index, verses, refs = build_semantic_index(bible)
st.success("✅ Semantic index ready")

def semantic_search(query, top_k=5):
    q_vec = model.encode([query], convert_to_numpy=True, show_progress_bar=False)
    D, I = index.search(q_vec, top_k)
    return [f"{refs[i]} — {verses[i]}" for i in I[0]]

# -------------------------------
# 🌐 Streamlit UI
# -------------------------------
st.title("📖 Bible Search (KJV)")
st.markdown("Search the Bible by **keyword** or **meaning** (semantic search).")

search_type = st.radio("🔎 Search type", ["Keyword", "Semantic"], horizontal=True)
query = st.text_input("Enter your search query", placeholder="e.g., love, forgiveness, God is merciful")
top_k = st.slider("Number of results", 1, 20, 5)

if st.button("Search"):
    if not query.strip():
        st.warning("⚠️ Please enter a search term.")
    else:
        if search_type == "Keyword":
            results = keyword_search(query, bible, max_results=top_k)
        else:
            results = semantic_search(query, top_k=top_k)

        if results:
            for line in results:
                st.write(line)
        else:
            st.info("❌ No results found. Try another word or phrase.")

# -------------------------------
# Sidebar Info
# -------------------------------
st.sidebar.title("ℹ️ About")
st.sidebar.markdown("""
This app lets you explore the **King James Bible**  
by searching with:
- 🔤 **Keyword** — exact word match  
- 🧠 **Semantic** — meaning-based match  

Built with ❤️ using **Streamlit** + **Sentence Transformers**.
""")
