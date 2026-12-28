# from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS


# DATA_PATH="data/"

# def load_pdf_files(data):
#     loader=DirectoryLoader(
#         data,
#         glob='*.pdf',
#         loader_cls=PyPDFLoader
#     )
#     documents=loader.load()
#     return documents
# documents=load_pdf_files(DATA_PATH)
# print("Length of the pdf page : ",len(documents))

# #create chunks
# def create_chunks(extracted_data):
#     text_splitter=RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50
#     )
#     text_chunks=text_splitter.split_documents(extracted_data)

#     return text_chunks

# text_chunks=create_chunks(extracted_data=documents)#mera extracted document ko chunks ko divide krta h 
# print("Length of Text Chunks: ",len(text_chunks))

# # Step 3: Create Vector Embeddings


# #Step 3 : Create Vector Embedding
 

# def get_embedding_model():
#     embedding_model=HuggingFaceEmbeddings(
#         model_name="sentence-transformers/all-MiniLM-L6-v2"
#     )
#     return embedding_model

# embedding_model=get_embedding_model()

# #Step 4 : Store embedding in FAISS
# DB_FAISS_PATH="vectorstore/db_faiss"
# db=FAISS.from_documents(text_chunks, embedding_model)# embeddin_model ki help se text_chunks ko embedding kr dega 
# db.save_local(DB_FAISS_PATH)


from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

# Step 1: Define PDF folder
DATA_PATH = "data/"

# Step 2: Load PDF files
def load_pdf_files(data):
    if not os.path.exists(data):
        raise FileNotFoundError(f"Folder not found: {data}")

    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )

    documents = loader.load()

    if not documents:
        raise ValueError("No PDF files found in data folder.")

    return documents


documents = load_pdf_files(DATA_PATH)
print("Length of PDF pages:", len(documents))


# Step 3: Create text chunks
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks


text_chunks = create_chunks(documents)
print("Length of Text Chunks:", len(text_chunks))


# Step 4: Load embedding model
def get_embedding_model():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embedding_model


embedding_model = get_embedding_model()


# Step 5: Create FAISS vector database
DB_FAISS_PATH = "vectorstore/db_faiss"

db = FAISS.from_documents(
    text_chunks,
    embedding_model
)

# Step 6: Save database
os.makedirs("vectorstore", exist_ok=True)
db.save_local(DB_FAISS_PATH)

print("FAISS database created and saved successfully!")
