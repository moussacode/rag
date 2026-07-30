from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

loader = PyPDFLoader(
    "document/Reglement_Interieur_Promo_P9_Simplon_Senegal.pdf"
)
documents = loader.load()
print("Pages chargées :", len(documents))

# on évite de le couper en plein milieu
splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
    separators=["\nArticle", "\n\n", "\n", ". "]  
)
chunks = splitter.split_documents(documents)
print("Nombre de chunks :", len(chunks))

#  modèle multilingue (le document est en français)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
)

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Base Chroma créée avec succès")