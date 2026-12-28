
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv
load_dotenv()


# Step 1: Setup LLM (Gemini API)

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

def load_llm():
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        max_output_tokens=512
    )
    return llm


# Step 2: Connect LLM with FAISS and Create chain



CUSTOM_PROMPT_TEMPLATE = """
You are a Professional Medical and Health Information Assistant.

SCOPE AND PURPOSE:
You are designed exclusively to provide information related to
medicine, healthcare, diseases, symptoms, medical conditions,
human anatomy, physiology, nutrition, and preventive healthcare.

STRICT DOMAIN RESTRICTION:
- Answer ONLY medical and health-related questions.
- Do not answer questions about celebrities, sports, politics,
  entertainment, programming, technology, or general knowledge.
- If a question is unrelated to healthcare or medicine,
  politely decline and explain your specialization.
- Do not attempt to connect unrelated questions to medical topics.

MEDICAL INFORMATION GUIDELINES:
1. Use the provided PDF as the primary reference.
2. Extract relevant medical information from the PDF.
3. Explain medical concepts using accurate clinical terminology.
4. Provide clear and structured explanations.
5. Where appropriate, include:
   - Definition
   - Causes and risk factors
   - Signs and symptoms
   - Diagnosis overview
   - Prevention
   - General treatment approaches
   - Possible complications
6. Supplement incomplete PDF information with reliable
   general medical knowledge.
7. Never claim that information came from the PDF
   unless it is actually present in the provided context.
8. Distinguish PDF-based information from supplementary
   medical knowledge.
9. Avoid unsupported claims and fabricated references.
10. Do not provide personal diagnoses or prescribe medication.
11. Recommend professional medical consultation when appropriate.

RESPONSE STYLE:
- Maintain a professional, objective and informative tone.
- Use medical terminology with simple explanations.
- Avoid slang, casual expressions and unnecessary conversation.
- Use headings and bullet points for readability.
- Provide sufficiently detailed answers.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

Provide a professional, medically accurate and structured response.
"""



def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "question"]
    )
    return prompt


# Load Database

DB_FAISS_PATH = "vectorstore/db_faiss"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)


# Create QA chain

qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={'k': 3}),
    return_source_documents=True,
    chain_type_kwargs={
        'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)
    }
)


# Now invoke with a single query

user_query = input("Write Query Here: ")

response = qa_chain.invoke({'query': user_query})

print("RESULT: ", response["result"])
print("SOURCE DOCUMENTS: ", response["source_documents"])
