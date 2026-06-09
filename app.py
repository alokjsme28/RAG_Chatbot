from src.data_ingestion import S3DataIngestion
from src.embed_store import S3_Embed_Store
from src.generator_llm import Generator
from dotenv import load_dotenv

load_dotenv()

#s3Data = S3DataIngestion()
#embedStore = S3_Embed_Store(path = r'D:\Alok\RAG\VectorStore', model_name='BAAI/bge-base-en-v1.5')
#s3_retriever = embedStore.run(ingestion = s3Data)
#res = s3_retriever.invoke('Attention is all you need')
#generator = Generator(retriever = s3_retriever)
#response = generator.invoke(question = "Attention is all you need")
#print(response['answer'])



#Streamlit app
import streamlit as st

s3_ingestion = S3DataIngestion()

# Page configuration
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize once
if "s3_ingestion" not in st.session_state:
    st.session_state.s3_ingestion = S3DataIngestion()

s3_ingestion = st.session_state.s3_ingestion


# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Upload to S3"):
        if uploaded_files:

            for file in uploaded_files:
                s3_key = f"{file.name}"

                s3_uri = s3_ingestion.upload_file(
                    file_obj=file,
                    s3_key=s3_key
                )

                st.success(f"Uploaded: {s3_uri}")

            # refresh file list after upload
            st.session_state.files = s3_ingestion.list_s3_pdfs()

            st.rerun()

        else:
            st.warning("Please select files first")



    st.subheader("📂 Files in S3")

    files = st.session_state.get(
        "files",
        s3_ingestion.list_s3_pdfs()
    )

    if files:
        for f in files:
            st.write(f"📄 {f['key']}")
    else:
        st.info("No files found in S3")
    temp = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7
    )

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Main Header
st.title("🤖 RAG AI Assistant")
st.caption("Ask me anything")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Type your message..."):

    # Display user message
    st.chat_message("user").markdown(prompt)

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    embedStore = S3_Embed_Store(path = r'D:\Alok\RAG\VectorStore', model_name='BAAI/bge-base-en-v1.5')
    s3_retriever = embedStore.run(ingestion = s3_ingestion)
    generator = Generator(retriever = s3_retriever, temperature=temp)

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):
            response = generator.invoke(prompt)

            st.markdown(response['answer'])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )