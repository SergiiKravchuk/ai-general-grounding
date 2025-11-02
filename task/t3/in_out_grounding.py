import asyncio
import json
from typing import Any, Optional, List

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import SystemMessagePromptTemplate, ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr, BaseModel, Field
from task._constants import OPENAI_API_KEY
from task.user_client import UserClient
from colorama import Fore, Style

#TODO: Info about app:
# HOBBIES SEARCHING WIZARD
# Searches users by hobbies and provides their full info in JSON format:
#   Input: `I need people who love to go to mountains`
#   Output:
#     ```json
#       "rock climbing": [{full user info JSON},...],
#       "hiking": [{full user info JSON},...],
#       "camping": [{full user info JSON},...]
#     ```
# ---
# 1. Since we are searching hobbies that persist in `about_me` section - we need to embed only user `id` and `about_me`!
#    It will allow us to reduce context window significantly.
# 2. Pay attention that every 5 minutes in User Service will be added new users and some will be deleted. We will at the
#    'cold start' add all users for current moment to vectorstor and with each user request we will update vectorstor on
#    the retrieval step, we will remove deleted users and add new - it will also resolve the issue with consistency
#    within this 2 services and will reduce costs (we don't need on each user request load vectorstor from scratch and pay for it).
# 3. We ask LLM make NEE (Named Entity Extraction) https://cloud.google.com/discover/what-is-entity-extraction?hl=en
#    and provide response in format:
#    {
#       "{hobby}": [{user_id}, 2, 4, 100...]
#    }
#    It allows us to save significant money on generation, reduce time on generation and eliminate possible
#    hallucinations (corrupted personal info or removed some parts of PII (Personal Identifiable Information)). After
#    generation we also need to make output grounding (fetch full info about user and in the same time check that all
#    presented IDs are correct).
# 4. In response we expect JSON with grouped users by their hobbies.
# ---
# This sample is based on the real solution where one Service provides our Wizard with user request, we fetch all
# required data and then returned back to 1st Service response in JSON format.
# ---
# Useful links:
# Chroma DB: https://docs.langchain.com/oss/python/integrations/vectorstores/index#chroma
# Document#id: https://docs.langchain.com/oss/python/langchain/knowledge-base#1-documents-and-document-loaders
# Chroma DB, async add documents: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.aadd_documents
# Chroma DB, get all records: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.get
# Chroma DB, delete records: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.delete
# ---
# TASK:
# Implement such application as described on the `flow.png` with adaptive vector based grounding and 'lite' version of
# output grounding (verification that such user exist and fetch full user info)


SYSTEM_PROMPT = """You are a hobbies search wizard that finds the best partner matches for user's hobbies.

## Instructions:
1. Analyze the user's query and relevant partners description, and determine which hobbies they are looking for partners for.
2. Extract hobby values mentioned in the query. This may be a specific hobby or general group.
3. Group relevant partners IDs by the extracted hobbies.
4. If partner's hobby categories do not match extracted hobbies, try to infer whether they are a subcategory of the extracted hobbies. 
5. If partner's hobby categories cannot be matched to the extracted hobbies or their subcategories, add their IDs  to "unmatched" group.
6. Make answers relying only on the provided data. Don't make up any false information.

## Examples:
### Example 1:
User query: Do you know somebody who would like to work on pottery this weekend?
Relevant data:
- Partner 1
    id: 101
    about_me: My life revolves around pottery, languages, and being independent.

- Partner 2
    id: 122
    about_me: I'm drawn to nature and find joy in simple pleasures like creating hand-made ceramics. Being naturally energetic, I also enjoy swimming.
 
Result:
"pottery": [101, 122]

### Example 2:
User query: I need people who love to go to mountains.
Relevant data:
Partner 1
 id: 115
 about_me: My passions include hiking, fitness, and living authentically as a laid-back individual. I love spending time cycling.

Partner 2
 id: 155
 about_me: While travelling, I only like to sightseeing. That said, I don't like physical activities like hiking or skiing.
 
Result:
"hiking": [115]
"other": [155]

## Response Format:
{format_instructions}
"""

USER_PROMPT = """
## RAG CONTEXT:
{context}


## USER QUERY:
{query}
"""


class HobbyReport(BaseModel):
    content: dict[str, list[int]] = Field(
        description="Hobby name to list of partner IDs who are interested in that hobby")


def slim_user(user: dict[str, Any], attributes_to_keep=None) -> dict[str, Any]:
    if attributes_to_keep is None:
        attributes_to_keep = ["id", "about_me"]
    return {key: value for key, value in user.items() if key in attributes_to_keep}


def format_user_document(user: dict[str, Any]) -> str:
    return flatten_item(user, "Partner")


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


class HobbiesWizard:
    def __init__(self, embeddings: OpenAIEmbeddings, llm_client: ChatOpenAI):
        self.embedding_index_path = "./chroma_langchain_db"
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.user_client = UserClient()
        self.vectorstore = Chroma(
            collection_name="user_descriptions",
            embedding_function=self.embeddings,
            # persist_directory=self.embedding_index_path,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def populate_vectorstore_with_batching(self, documents: list[Document], batch_size: int = 100):
        batched_documents = [documents[i:i + batch_size] for i in range(0, len(documents), batch_size)]
        tasks = [self.vectorstore.aadd_documents(batch) for batch in batched_documents]

        await asyncio.gather(*tasks)

    async def refresh_user_data(self):
        print("🔎 Loading all users...")

        all_users = self.user_client.get_all_users()
        slim_users = [slim_user(user) for user in all_users]

        stored_ids = self.vectorstore.get(include=None)["ids"]

        if not stored_ids:
            documents = [Document(page_content=format_user_document(user), id=user["id"]) for user in slim_users]
            await self.populate_vectorstore_with_batching(documents)
        else:
            new_user_ids = [str(user["id"]) for user in slim_users]

            removed_ids = list(set(stored_ids) - set(new_user_ids))
            if removed_ids:
                print(f"➖Removing user data from vector store for IDs={removed_ids}")
                self.vectorstore.delete(removed_ids)

            added_ids = list(set(new_user_ids) - set(stored_ids))
            if added_ids:
                print(f"➕Adding new user data to vector store with IDs={added_ids}")
                new_added_documents = [Document(page_content=format_user_document(user), id=user["id"])
                                       for user in slim_users if user["id"] in added_ids]
                await self.populate_vectorstore_with_batching(new_added_documents)

        print("✅ Vectorstore is ready.")
        return self.vectorstore

    async def retrieve_context(self, query: str, k: int = 5, score: float = 0.1) -> str:
        vectorstore = await self.refresh_user_data()

        relevant_documents = vectorstore.similarity_search_with_relevance_scores(query, k, score_threshold=score)

        context_parts = []
        for document, relevance_score in relevant_documents:
            context_parts.append(document.page_content)
            print(f"Found document with score {relevance_score} and content:\n{document.page_content}")

        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        augmented_prompt = USER_PROMPT.format(context=context, query=query)
        print(f"Augmented Prompt:\n{augmented_prompt}")
        return augmented_prompt

    async def generate_answer(self, query: str):
        parser = PydanticOutputParser(pydantic_object=HobbyReport)

        messages = [
            SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
            HumanMessage(query)
        ]
        prompt_template = ChatPromptTemplate.from_messages(messages).partial(
            format_instructions=parser.get_format_instructions())

        chain = prompt_template | self.llm_client | parser
        hobby_report: HobbyReport = chain.invoke({})

        unmatched = hobby_report.content.pop("unmatched", [])
        print(f"📄 Raw Hobby Report:\n{json.dumps(hobby_report.content, indent=4)}")
        print(f"🥥 Unmatched but relevant users:\n{unmatched}")
        return await self.enrich_report(hobby_report)

    # Aka output grounding
    async def enrich_report(self, report: HobbyReport):
        user_ids = {uid for ids in report.content.values() for uid in ids}  # Set comprehension

        results = await asyncio.gather(
            *(self.user_client.aget_user(uid) for uid in user_ids))  # Generator comprehension (within gather)
        user_data = {uid: data for uid, data in zip(user_ids, results)}

        enriched = {
            hobby: [user_data[uid] for uid in ids if user_data.get(uid)]
            for hobby, ids in report.content.items()
        }

        return enriched


counter = 10


def simulate_user_change(user_client: UserClient):
    global counter
    for id in range(counter, counter + 5):
        # user = user_client.get_user(id)
        user_client.delete_user(id)

        # Does not work, existing user data doesn't conform fields format, so they can be reused.
        # attr_filter = ['id', 'about_me', 'created_at']
        # filtered_user = {key: value for key, value in user.items() if key not in attr_filter}
        # user_client.add_user(user)
    counter += 5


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

    async with HobbiesWizard(embeddings, llm_client) as rag:
        while True:
            user_question = input("User > ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break

            context = await rag.retrieve_context(user_question)
            if context:
                augmented_prompt = rag.augment_prompt(user_question, context)
                answer = await rag.generate_answer(augmented_prompt)
                print(f"{Style.RESET_ALL}{Fore.CYAN}{Style.BRIGHT}Assistant > "
                      f"{Style.RESET_ALL}{Fore.GREEN}{Style.BRIGHT}{answer}"
                      f"{Style.RESET_ALL}")
            else:
                print(f"{Style.RESET_ALL}{Fore.CYAN}{Style.BRIGHT}Assistant > "
                      f"{Style.RESET_ALL}{Fore.GREEN}{Style.BRIGHT}Cannot find, please try to provide more details or "
                      f"make the query more specific"
                      f"{Style.RESET_ALL}")
            simulate_user_change(rag.user_client)


asyncio.run(main())
