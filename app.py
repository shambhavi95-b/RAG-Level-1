import streamlit as st
from rag import create_vector_database, get_retriever


st.title("📚 Level 1 RAG - PDF Question Answering")

pdf_path = "data/sample.pdf"


if st.button("Create Vector Database"):

    with st.spinner("Processing PDF..."):

        create_vector_database(pdf_path)

    st.success("Vector database created successfully!")


question = st.text_input("Ask a question about the PDF")


if question:

    try:

        retriever = get_retriever()

        documents = retriever.invoke(question)

        st.subheader("Retrieved Documents")

        for i, doc in enumerate(documents):

            st.write(f"### Chunk {i + 1}")
            st.write(doc.page_content)

    except Exception as e:

        st.error(
            "Please create the vector database first."
        )