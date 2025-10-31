import asyncio
import os
from functools import reduce
from typing import Any
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from pydantic import SecretStr
from task._constants import OPENAI_API_KEY
from task.user_client import UserClient
from colorama import Fore, Style

#TODO:
# Before implementation open the `vector_based_grounding.png` to see the flow of app

SYSTEM_PROMPT = """
You are a helpful assistant that provides comprehensive answers on user queries and user data.
Queries nature is finding matching users for a specific query.
User query will be complemented with other users data that is relevant to the query. 

INSTRUCTIONS:
1. Review all the search results from relevant user data and notes
2. Select the best matches to the user query 
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically and order them starting from the best match
5. If no users match, explain what was searched for and suggest alternatives
"""


USER_PROMPT = """
## RAG CONTEXT:
{context}


## USER QUERY:
{query}
"""


def format_user_document(user: dict[str, Any]) -> str:
    return flatten_item(user, "User")


def flatten_item(item: dict[str, Any], header: str, level: int = 1):
    lines = []
    indent = '\t' * level

    lines.append(f"{header}:\n")
    for key, value in item.items():
        if isinstance(value, dict):
            lines.append(f"{indent}{flatten_item(value, key, level=level + 1)}")
        elif isinstance(value, list):
            lines.append(f"{indent}{key}: {",".join(value)}\n")
        else:
            lines.append(f"{indent}{key}: {value}\n")

    return "".join(lines)


class UserRAG:
    def __init__(self, embeddings: OpenAIEmbeddings, llm_client: ChatOpenAI):
        self.embedding_index_path = "embeddings_index"
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.vectorstore: VectorStore | None = None

    async def __aenter__(self):
        print("🔎 Loading all users...")

        user_client = UserClient()
        all_users = user_client.get_all_users()

        documents = [Document(page_content=format_user_document(user)) for user in all_users]
        self.vectorstore = await self._create_vectorstore_with_batching(documents)

        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    @staticmethod
    def _merge(store_a: FAISS, store_b: FAISS):
        store_a.merge_from(store_b)
        return store_a

    # TODO [custom]: calculate token count
    async def _create_vectorstore_with_batching(self, documents: list[Document], batch_size: int = 100):
        if os.path.isdir(self.embedding_index_path):
            return FAISS.load_local(folder_path=self.embedding_index_path, embeddings=self.embeddings,
                                    allow_dangerous_deserialization=True)

        batched_documents = [documents[i:i + batch_size] for i in range(0, len(documents), batch_size)]
        tasks = [FAISS.afrom_documents(batch, self.embeddings) for batch in batched_documents]

        intermediate_storages = await asyncio.gather(*tasks)

        final_vectorstore = reduce(self._merge, intermediate_storages)
        final_vectorstore.save_local(folder_path=self.embedding_index_path)

        return final_vectorstore

    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        relevant_documents = self.vectorstore.similarity_search_with_relevance_scores(query, k, score_threshold=score)

        context_parts = []
        for document, relevance_score in relevant_documents:
            context_parts.append(document.page_content)
            print(f"Found document with score {relevance_score} and content:\n{document.page_content}")

        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        augmented_prompt = USER_PROMPT.format(context=context, query=query)
        print(f"Augmented Prompt:\n{augmented_prompt}")
        return augmented_prompt

    def generate_answer(self, augmented_prompt: str) -> str:
        return self.llm_client.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(augmented_prompt)]).content


async def main():
    embeddings = OpenAIEmbeddings(
        model='text-embedding-3-small',
        api_key=SecretStr(OPENAI_API_KEY),
        dimensions=384
    )

    llm_client = ChatOpenAI(
        model='gpt-4o',
        api_key=SecretStr(OPENAI_API_KEY)
    )

    async with UserRAG(embeddings, llm_client) as rag:
        print("Query samples:")
        print(" - I need user emails that filled with hiking and psychology")
        print(" - Who is John?")
        while True:
            user_question = input("User > ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break

            context = await rag.retrieve_context(user_question)
            if context:
                augmented_prompt = rag.augment_prompt(user_question, context)
                answer = rag.generate_answer(augmented_prompt)
                print(f"{Style.RESET_ALL}{Fore.CYAN}{Style.BRIGHT}Assistant > "
                      f"{Style.RESET_ALL}{Fore.GREEN}{Style.BRIGHT}{answer}"
                      f"{Style.RESET_ALL}")
            else:
                print(f"{Style.RESET_ALL}{Fore.CYAN}{Style.BRIGHT}Assistant > "
                      f"{Style.RESET_ALL}{Fore.GREEN}{Style.BRIGHT}Cannot find, please try to provide more details or "
                      f"make the query more specific"
                      f"{Style.RESET_ALL}")


asyncio.run(main())

# The problems with Vector based Grounding approach are:
#   - In current solution we fetched all users once, prepared Vector store (Embed takes money) but we didn't play
#     around the point that new users added and deleted every 5 minutes. (Actually, it can be fixed, we can create once
#     Vector store and with new request we will fetch all the users, compare new and deleted with version in Vector
#     store and delete the data about deleted users and add new users).
#   - Limit with top_k (we can set up to 100, but what if the real number of similarity search 100+?)
#   - With some requests works not so perfectly. (Here we can play and add extra chain with LLM that will refactor the
#     user question in a way that will help for Vector search, but it is also not okay in the point that we have
#     changed original user question).
#   - Need to play with balance between top_k and score_threshold
# Benefits are:
#   - Similarity search by context
#   - Any input can be used for search
#   - Costs reduce
