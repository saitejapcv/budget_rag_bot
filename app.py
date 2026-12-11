import os
from dotenv import load_dotenv
import streamlit as st
from langchain_astradb import AstraDBVectorStore
from langchain_classic.indexes.vectorstore import VectorStoreIndexWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

from langchain_core.prompts import PromptTemplate

strict_prompt = PromptTemplate.from_template(
    "Use ONLY the following pieces of context to answer the question at the end. "
    "If the answer is not in the context, say 'I cannot find that in the provided document.'\n\n"
    "{context}\n\nQuestion: {question}\nHelpful Answer:"
)

st.set_page_config(page_title="BudgetBot")
st.header("BudgetBot - Union Budget Q&A")


# Cache resources so models and DB connections load only once
@st.cache_resource
def init_rag():
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)

    vectorstore = AstraDBVectorStore(
        embedding=embeddings,
        collection_name="pdf_embeddings",
        api_endpoint=os.environ["ASTRA_DB_API_ENDPOINT"],
        token=os.environ["ASTRA_DB_APPLICATION_TOKEN"],
    )
    vector_index = VectorStoreIndexWrapper(vectorstore=vectorstore)
    return llm, vectorstore, vector_index


llm, vectorstore, vector_index = init_rag()

# Already done embedding
# with pdfplumber.open("budget_speech.pdf") as pdf:
#     raw_text = "\n".join(
#         page.extract_text(x_tolerance=2) or "" for page in pdf.pages
#     )
# text_splitter = CharacterTextSplitter(
#     separator='\n',
#     chunk_size=800,
#     chunk_overlap=200,
#     length_function=len,
# )
# texts = text_splitter.split_text(raw_text)
#
# vectorstore.add_texts(texts)


def get_budget_response(query_text: str):
    answer = vector_index.query(query_text, llm=llm, chain_type_kwargs={"prompt": strict_prompt},).strip()
    relevant_docs = vectorstore.similarity_search_with_score(query_text, k=4)
    return answer, relevant_docs


user_input = st.text_input("Ask a question about the Union Budget:", key="input")
submit = st.button("Ask the question")

if submit:
    if user_input.strip():
        with st.spinner("Searching budget document..."):
            answer, relevant_docs = get_budget_response(user_input)

        st.subheader("Answer")
        st.write(answer)

        with st.expander("First Documents by Relevance"):
            for doc, score in relevant_docs:
                st.markdown(f"**[{score:.4f}]** `{doc.page_content[:120]}...`")
    else:
        st.warning("Please enter a question first.")
