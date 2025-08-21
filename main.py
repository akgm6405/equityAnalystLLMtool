import os
import streamlit as st
import pickle
import time
from langchain import OpenAI
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import UnstructuredURLLoader
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()  # Load environment variables

# Debug: Print API key to ensure it's loaded (remove this in production)


st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url.strip())

urls = [url for url in urls if url]
process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store_openai.pkl"

main_placeholder = st.empty()
llm = OpenAI(temperature=0.9, max_tokens=500)

if process_url_clicked:
    if not urls:
        st.sidebar.error("Please provide at least one valid URL.")
    else:
        # Load data
        loader = UnstructuredURLLoader(urls=urls, continue_on_failure=True)
        main_placeholder.text("Data Loading...Started...✅✅✅")
        try:
            data = loader.load()
            if not data:
                raise ValueError("No data could be loaded from the provided URLs.")
        except Exception as e:
            main_placeholder.error(f"Error loading data: {e}")
            data = []

        if data:
            # Split data
            text_splitter = RecursiveCharacterTextSplitter(
                separators=['\n\n', '\n', '.', ','],
                chunk_size=1000
            )
            main_placeholder.text("Text Splitter...Started...✅✅✅")
            try:
                docs = text_splitter.split_documents(data)
                if not docs:
                    raise ValueError("No documents were created from the loaded data.")
            except Exception as e:
                main_placeholder.error(f"Error splitting documents: {e}")
                docs = []

            if docs:
                # Create embeddings and FAISS index
                try:
                    embeddings = OpenAIEmbeddings()
                    vectorstore_openai = FAISS.from_documents(docs, embeddings)
                    main_placeholder.text("Embedding Vector Started Building...✅✅✅")
                    time.sleep(2)

                    # Save the FAISS index to a pickle file
                    with open(file_path, "wb") as f:
                        pickle.dump(vectorstore_openai, f)
                except Exception as e:
                    main_placeholder.error(f"Error creating embeddings: {e}")

# Handle queries
query = main_placeholder.text_input("Question: ")
if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)
            try:
                chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorstore.as_retriever())
                result = chain({"question": query}, return_only_outputs=True)
                st.header("Answer")
                st.write(result["answer"])

                sources = result.get("sources", "")
                if sources:
                    st.subheader("Sources:")
                    for source in sources.split("\n"):
                        st.write(source)
            except Exception as e:
                st.error(f"Error processing query: {e}")
    else:
        st.error("Vectorstore file not found. Please process URLs first.")
