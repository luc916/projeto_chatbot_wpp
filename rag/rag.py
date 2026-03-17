import os
import shutil # Importado para gerenciar a exclusão da pasta
from decouple import config

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, CSVLoader
from langchain_openai import OpenAIEmbeddings

print("--- INICIANDO SCRIPT DE CARGA RAG (OPENAI) ---")

# 1. Configurando a API Key
print("1. Configurando a chave da OpenAI...")
api_key = config('OPENAI_API_KEY', default=None)
if not api_key:
    print("!!! ERRO CRÍTICO: Chave OPENAI_API_KEY não encontrada. Verifique seu arquivo .env !!!")
    exit()
os.environ['OPENAI_API_KEY'] = api_key
print("-> Chave da OpenAI configurada com sucesso.")

if __name__ == '__main__':
    # 2. ATUALIZAÇÃO: Carregando os três arquivos
    print("\n2. Carregando documentos de todas as fontes...")
    # Os caminhos dos arquivos devem corresponder à sua estrutura de pastas
    pdf_path = '/app/rag/data/base_de_conhecimento.pdf'
    servicos_csv_path = '/app/rag/data/tabela_precos.csv'
    produtos_csv_path = '/app/rag/data/PRODUTOS_ORGANIZADOS.csv'

    try:
        # Carregando o PDF de regras
        pdf_loader = PyPDFLoader(pdf_path)
        pdf_docs = pdf_loader.load()
        print(f"-> Carregados {len(pdf_docs)} documentos do PDF de políticas.")

        # Carregando o CSV de serviços e preços
        servicos_loader = CSVLoader(servicos_csv_path)
        servicos_docs = servicos_loader.load()
        print(f"-> Carregados {len(servicos_docs)} documentos do CSV de serviços.")
        
        # Carregando o CSV de produtos físicos
        produtos_loader = CSVLoader(produtos_csv_path)
        produtos_docs = produtos_loader.load()
        print(f"-> Carregados {len(produtos_docs)} documentos do CSV de produtos.")

    except Exception as e:
        print(f"!!! ERRO CRÍTICO ao carregar arquivos: {e} !!!")
        exit()

    # Juntando todos os documentos em uma única lista
    all_docs = pdf_docs + servicos_docs + produtos_docs
    print(f"-> Total de documentos para processar: {len(all_docs)}")

    # 3. Dividindo os documentos (sem alteração)
    print("\n3. Dividindo documentos em chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = text_splitter.split_documents(all_docs)
    print(f"-> Documentos divididos em {len(chunks)} chunks.")

    # 4. Configurando o ChromaDB e o embedding
    print("\n4. Configurando o ChromaDB e o modelo de embedding da OpenAI...")
    persist_directory = '/app/chroma_data'
    embedding = OpenAIEmbeddings()


    vector_store = Chroma(
        embedding_function=embedding,
        persist_directory=persist_directory,
    )
    vector_store.add_documents(
        documents=chunks,
    )


    print("-> Banco de dados vetorial criado e salvo com sucesso!")
    print("\n--- SCRIPT FINALIZADO COM SUCESSO! ---")