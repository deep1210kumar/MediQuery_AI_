# MediQuery AI 🏥

### AI-Powered Medical Health Assistant using Retrieval-Augmented Generation (RAG)

**[🚀 Live Demo – Try MediQuery AI](https://mediqueryai-mqyyxwk43vtwuqovqr283s.streamlit.app/)**

MediQuery AI is an AI-powered medical health assistant built using **Streamlit, LangChain, Google Gemini, and FAISS**. It uses Retrieval-Augmented Generation (RAG) to provide informative, structured, and context-based answers to healthcare and medical-related queries using PDF knowledge sources.

## 🚀 Features

- **AI-Powered Responses:** Uses Google Gemini to generate natural-language responses.
- **PDF-Based Knowledge Retrieval:** Retrieves relevant information from medical PDF documents.
- **RAG Architecture:** Combines document retrieval with Large Language Model generation.
- **Vector Search:** Uses FAISS for efficient similarity search.
- **Context-Aware Answers:** Generates responses based on retrieved medical information.
- **Interactive Interface:** Built with Streamlit for an easy-to-use experience.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| LangChain | RAG pipeline and LLM integration |
| Google Gemini | Large Language Model |
| FAISS | Vector database and similarity search |
| Hugging Face | Text embedding support |
| PyPDF | PDF document processing |

## 🏗️ Project Structure

```text
MediQuery_AI/
│
├── app.py
├── connet_memory_with_llm.py
├── create_memory_for_llm.py
├── test.py
├── requirements.txt
├── README.md
│
├── data/
│   └── The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf
│
└── vectorstore/
    └── db_faiss/
        ├── index.faiss
        └── index.pkl
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/deep1210kumar/MediQuery_AI_.git
cd MediQuery_AI_
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Google API Key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Never upload your `.env` file or API key to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

## 🧠 How It Works

1. **Document Loading:** Loads medical information from PDF documents.
2. **Text Processing:** Splits documents into smaller text chunks.
3. **Embeddings:** Converts text chunks into numerical vector representations.
4. **Vector Storage:** Stores embeddings in the FAISS vector database.
5. **Retrieval:** Finds relevant document chunks based on the user's query.
6. **Answer Generation:** Google Gemini generates context-aware answers using retrieved information.

## ☁️ Deployment

Deployed using Streamlit Community Cloud.

**Live Application:** [MediQuery AI](https://mediqueryai-mqyyxwk43vtwuqovqr283s.streamlit.app/)

## 📌 Future Improvements

- Chat history and conversational memory.
- Support for multiple medical PDF documents.
- Improved document retrieval and response accuracy.
- Enhanced user interface.
- Source references for generated answers.

## ⚠️ Disclaimer

MediQuery AI is an educational and informational project. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.

## 👨‍💻 Author

**Deepu Kumar**

GitHub: [@deep1210kumar](https://github.com/deep1210kumar)

---

⭐ If you find this project interesting, consider giving it a star!
