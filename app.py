
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate


# Load environment variables
load_dotenv()


# FAISS Database Path
DB_FAISS_PATH = "vectorstore/db_faiss"


# Load Existing Vector Database
@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2'
    )

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

    return db


# Custom Prompt Template
def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "question"]
    )
    return prompt


# Step 1: Setup Gemini LLM
def load_llm():
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in .env file!")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        max_output_tokens=512
    )

    return llm


# Main Streamlit Application
def main():

    st.title("MediQuery AI 🩺")

    # Initialize Chat History
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Display Previous Messages
    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    # User Input
    prompt = st.chat_input("Pass your prompt here")

    if prompt:

        st.chat_message('user').markdown(prompt)

        st.session_state.messages.append({
            'role': 'user',
            'content': prompt
        })

        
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






        try:

            # Load Vector Database
            vectorstore = get_vectorstore()

            if vectorstore is None:
                st.error("Failed to load the vector store")
                return

            # Create RAG QA Chain
            qa_chain = RetrievalQA.from_chain_type(
                llm=load_llm(),
                chain_type="stuff",
                retriever=vectorstore.as_retriever(
                    search_kwargs={'k': 3}
                ),
                return_source_documents=True,
                chain_type_kwargs={
                    'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)
                }
            )

            # Get Response
            with st.spinner("Generating answer..."):

                response = qa_chain.invoke({
                    'query': prompt
                })

            result = response["result"]
            source_documents = response["source_documents"]

            # Debug: Check retrieved content
            for i, doc in enumerate(source_documents, 1):
                 print(f"\nSOURCE {i} CONTENT:\n")
                 print(doc.page_content)
            # Display Answer
            result_to_show = result + "\n\n**Source Documents:**\n"

            for i, doc in enumerate(source_documents, 1):
                result_to_show += (
                    f"\n**Source {i}:**\n{doc.page_content}\n"
                )

            st.chat_message('assistant').markdown(result_to_show)

            # Save Assistant Response
            st.session_state.messages.append({
                'role': 'assistant',
                'content': result_to_show
            })

        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()






