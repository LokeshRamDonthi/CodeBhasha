# 🪔 CodeBhasha: Understand Any Code in Your Own Language

**Live demo: [codebhasha-lokeshram.streamlit.app](https://codebhasha-lokeshram.streamlit.app/)**

Most code, documentation and tutorials are in English. CodeBhasha explains what code does in **Telugu, Hindi, Tamil, Kannada, Malayalam, Bengali, Marathi or English**, so students can learn from real projects in the language they think in.

## Features
- **Line-by-line explanations:** pick any file from a GitHub repository, or paste your own code. CodeBhasha splits it into steps and shows the real lines next to a plain-language explanation of each.
- **"What happens when it runs":** a short, story-style walk-through of the program's flow, with a tiny example input.
- **Words to know:** technical terms like *function* or *API*, explained simply in your language.
- **Native script or English letters:** read Telugu as తెలుగు, or the way people type it on WhatsApp ("ee function data ni save chestundi").
- **Listen:** hear the explanation read aloud in your language.
- **Ask questions in any language:** an AI agent searches the code, opens files and answers in your language, citing the exact lines.
- **Project overview:** a summary, run steps, key files and a diagram of how the parts connect.
- **Beginner or intermediate:** choose how simple the explanations should be.

## How it works
```
GitHub repo / pasted code ──► filter code files ──► language-aware chunks ──► BGE embeddings ──► FAISS index
                                                                                                     │
 question in Telugu ──► LangGraph agent (Gemini) ◄── tools: search_code · read_file · list_files ◄───┘
                               │
                               └──► answer in Telugu, citing lines like app.py:12-30
```
1. **Ingestion:** the repository is downloaded as a zip and read in memory. Binary files and folders like `node_modules` are skipped.
2. **Chunking:** LangChain's language-aware splitters cut code along functions and classes, keeping line numbers.
3. **Retrieval (RAG):** chunks are embedded with `BAAI/bge-small-en-v1.5` (FastEmbed) and stored in a FAISS index.
4. **Agent:** a LangGraph graph lets Gemini decide when to search, which files to open and when to answer.
5. **Explainer:** Gemini receives the numbered code and returns structured steps. The app shows the **real lines from the file** next to each explanation, so the code is never invented, only the explanation is.
6. **Speech:** gTTS reads native-script explanations aloud.

## Design choices
- Code, function names and variable names always stay in English, exactly as written, so students learn the real vocabulary.
- Line numbers returned by the model are checked and clamped to the file, and invalid steps are dropped.
- Repository content is treated as untrusted: prompts tell the model never to follow instructions found in code, and all tools are read-only.

## Tech stack
Python, LangGraph, LangChain, Google Gemini API, FAISS, FastEmbed (BGE embeddings), gTTS, Streamlit, Mermaid.

## Run it locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
streamlit run streamlit_app.py
```

## Limits
- Explanations are AI-generated and can be wrong, so compare them with the code shown beside them.
- Quality varies by language; Hindi and Telugu tend to be smoother than smaller languages.
- Free demo limits: repositories up to 40 MB, and up to 250 lines explained at a time.

## Author
**Lokesh Ram**, B.Tech CSE (AI & ML), SRM Institute of Science and Technology
