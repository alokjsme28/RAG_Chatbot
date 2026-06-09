# Generator Class to generate response from the LLM
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.retrievers import MultiQueryRetriever

class Generator:
  def __init__(self, retriever, model_name:str = "meta-llama/Llama-3.1-8B-Instruct", temperature:float=0.2):
    self.model_name = model_name
    self.parser = StrOutputParser()
    self.llm = self._init_llm(temperature)
    self.retriever = MultiQueryRetriever.from_llm(retriever=retriever, llm=self.llm)
    self.prompt = self._build_prompt()
    self.chain = self._build_chain()

  def _init_llm(self,temperature:float):
    llm = HuggingFaceEndpoint(
    repo_id= self.model_name,
    task="text-generation",
    temperature=temperature
    )
    model = ChatHuggingFace(llm=llm)
    print('Model Initialized')
    return model

  def _build_prompt(self):
    temp_system_prompt = """
    You are a helpful assistant chatbot.
    Please answer from the context provided only if the context is
    relevant otherwise reply that no relevant documents found to answer your question.
    """
    prompt = ChatPromptTemplate.from_messages([
        ('system',temp_system_prompt),
        ('human',"Context : \n {context} \n Question : {question}")
    ])
    print(prompt)
    print('Prompt Built Successfully')
    return prompt

  def _build_chain(self):
    return self.prompt | self.llm | self.parser

  def invoke(self, question: str) -> dict:
    """Retrieve docs, run the chain, return answer + citations."""
    try:
      docs = self.retriever.invoke(question)

      if not docs:
          return {'answer': 'No relevant documents found.', 'citations': []}

      # Build labeled context
      context_parts = []
      for i, doc in enumerate(docs, 1):
          src = doc.metadata.get('s3_key') or doc.metadata.get('source', 'unknown')
          page = doc.metadata.get('page', 'N/A')
          context_parts.append(f"[Source {i}] (file: {src}, page: {page})\n{doc.page_content}")
      context = "\n\n".join(context_parts)

      # Generate
      answer = self.chain.invoke({'context': context, 'question': question})

      # Build citations list
      citations = [
          {
              'index': i,
              'source': doc.metadata.get('s3_key') or doc.metadata.get('source', 'unknown'),
              'page': doc.metadata.get('page', 'N/A'),
              'snippet': doc.page_content[:200] + ('...' if len(doc.page_content) > 200 else ''),
          }
          for i, doc in enumerate(docs, 1)
      ]
    except Exception as e:
      print(f"Some error occurred")
      raise
    return {'answer': answer, 'citations': citations}