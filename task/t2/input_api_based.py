from enum import StrEnum
from typing import Any

from colorama import Style, Fore
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import SystemMessagePromptTemplate, ChatPromptTemplate
from langchain_openai import ChatOpenAI
from openai import BaseModel
from pydantic import SecretStr, Field
from task._constants import OPENAI_API_KEY
from task.user_client import UserClient

#TODO:
# Before implementation open the `api_based_grounding.png` to see the flow of app

QUERY_ANALYSIS_PROMPT = """You are a query analysis system that extracts search parameters from user questions about users.

## Available Search Fields:
- **name**: User's first name (e.g., "John", "Mary")
- **surname**: User's last name (e.g., "Smith", "Johnson") 
- **email**: User's email address (e.g., "john@example.com")

## Instructions:
1. Analyze the user's question and identify what they're looking for
2. Extract specific search values mentioned in the query
3. Map them to the appropriate search fields
4. If multiple search criteria are mentioned, include all of them
5. Only extract explicit values - don't infer or assume values not mentioned

## Examples:
- "Who is John?" → name: "John"
- "Find users with surname Smith" → surname: "Smith" 
- "Look for john@example.com" → email: "john@example.com"
- "Find John Smith" → name: "John", surname: "Smith"
- "I need user emails that filled with hiking" → No clear search parameters (return empty list)

## Response Format:
{format_instructions}
"""

SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about user information.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
- Be conversational and helpful in your responses.
- When presenting user information, format it clearly and include relevant details.
"""

USER_PROMPT = """## RAG CONTEXT:
{context}

## USER QUESTION: 
{query}"""

llm_client = ChatOpenAI(
    model='gpt-4o',
    api_key=SecretStr(OPENAI_API_KEY)
)
user_client = UserClient()


class SearchField(StrEnum):
    NAME = "name"
    SURNAME = "surname"
    EMAIL = "email"


class SearchRequest(BaseModel):
    search_field: SearchField = Field(description="A field by which to search user data")
    search_value: str = Field(description="A value of the field by which to search user data")

class SearchRequests(BaseModel):
    search_request_parameters: list[SearchRequest] = Field(
        description="A set of request parameters for searching user data",
        default_factory=list)

def retrieve_context(user_question: str) -> list[dict[str, Any]]:
    """Extract search parameters from user query and retrieve matching users."""
    parser = PydanticOutputParser(pydantic_object=SearchRequests)

    messages = [
        SystemMessagePromptTemplate.from_template(QUERY_ANALYSIS_PROMPT),
        HumanMessage(user_question)
    ]
    prompt_template = ChatPromptTemplate.from_messages(messages).partial(format_instructions=parser.get_format_instructions())

    chain = prompt_template | llm_client | parser
    search_requests: SearchRequests = chain.invoke({})

    if search_requests and search_requests.search_request_parameters:
        request_dict = {parameter.search_field.value: parameter.search_value for parameter in
                       search_requests.search_request_parameters}

        print(f"Receive requests to search to search user data for:\n {request_dict}")

        return user_client.search_users(**request_dict)
    else:
        print("No specific search parameters found!")
        return []


def flatten_context(context: list[dict[str, Any]], header: str, level: int = 1) -> str:
    lines = []
    indent = '\t' * level

    for index, data in enumerate(context):
        lines.append(f"{header} {index + 1}:\n")
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append(f"{indent}{flatten_context([value], key, level=level + 1)}")
            elif isinstance(value, list):
                lines.append(f"{indent}{key}: {",".join(value)}\n")
            else:
                lines.append(f"{indent}{key}: {value}\n")

    return "".join(lines)


def augment_prompt(user_question: str, context: list[dict[str, Any]]) -> str:
    """Combine user query with retrieved context into a formatted prompt."""
    flat_context = flatten_context(context, header="User")
    augmented_prompt = USER_PROMPT.format(context=flat_context, query=user_question)

    print(f"Augmented Prompt:\n{augmented_prompt}")
    return augmented_prompt


def generate_answer(augmented_prompt: str) -> str:
    """Generate final answer using the augmented prompt."""
    return llm_client.invoke([
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(augmented_prompt)
    ]).content


def main():
    print("Query samples:")
    print(" - I need user emails that filled with hiking and psychology")
    print(" - Who is John?")
    print(" - Find users with surname Adams")
    print(" - Do we have smbd with name John that love painting?")

    while True:
        user_question = input("User > ").strip()
        if user_question.lower() in ['quit', 'exit']:
            break

        context = retrieve_context(user_question)

        if context:
            augmented_prompt = augment_prompt(user_question, context)
            answer = generate_answer(augmented_prompt)
            print(f"{Style.RESET_ALL}{Fore.CYAN}{Style.BRIGHT}Assistant > "
                  f"{Style.RESET_ALL}{Fore.GREEN}{Style.BRIGHT}{answer}"
                  f"{Style.RESET_ALL}")
        else:
            print(f"{Style.RESET_ALL}{Fore.CYAN}{Style.BRIGHT}Assistant > "
                  f"{Style.RESET_ALL}{Fore.GREEN}{Style.BRIGHT}Cannot find, please try to provide more details or "
                  f"make the query more specific"
                  f"{Style.RESET_ALL}")


if __name__ == "__main__":
    main()


# The problems with API based Grounding approach are:
#   - We need a Pre-Step to figure out what field should be used for search (Takes time)
#   - Values for search should be correct (✅ John -> ❌ Jonh)
#   - Is not so flexible
# Benefits are:
#   - We fetch actual data (new users added and deleted every 5 minutes)
#   - Costs reduce