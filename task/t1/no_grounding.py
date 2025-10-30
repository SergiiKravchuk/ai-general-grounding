import asyncio
from typing import Any, List, Coroutine
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from colorama import Fore, Style

from task._constants import OPENAI_API_KEY
from task.user_client import UserClient

#TODO:
# Before implementation open the `flow_diagram.png` to see the flow of app

BATCH_SYSTEM_PROMPT = """You are a user search assistant. Your task is to find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand what attributes/characteristics are being searched for
2. Examine each user in the context and determine if they match the search criteria
3. For matching users, extract and return their complete information
4. Be inclusive - if a user partially matches or could potentially match, include them

OUTPUT FORMAT:
- If you find matching users: Return their full details exactly as provided, maintaining the original format
- If no users match: Respond with exactly "NO_MATCHES_FOUND"
- If uncertain about a match: Include the user with a note about why they might match"""

FINAL_SYSTEM_PROMPT = """You are a helpful assistant that provides comprehensive answers based on user search results.

INSTRUCTIONS:
1. Review all the search results from different user batches
2. Combine and deduplicate any matching users found across batches
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically
5. If no users match, explain what was searched for and suggest alternatives"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


class TokenTracker:
    def __init__(self):
        self.total_tokens = 0
        self.batch_tokens = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self):
        return {
            'total_tokens': self.total_tokens,
            'batch_count': len(self.batch_tokens),
            'batch_tokens': self.batch_tokens
        }


chat_client = ChatOpenAI(model='gpt-4o-mini', api_key=SecretStr(OPENAI_API_KEY))
token_tracker = TokenTracker()


def join_context(context: list[dict[str, Any]], header: str, level: int = 1) -> str:
    lines = []
    indent = '\t' * level

    for index, data in enumerate(context):
        lines.append(f"{header} {index + 1}:\n")
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append(f"{indent}{join_context([value], key, level=level + 1)}")
            elif isinstance(value, list):
                lines.append(f"{indent}{key}: {",".join(value)}\n")
            else:
                lines.append(f"{indent}{key}: {value}\n")

    return "".join(lines)


async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")

    response = await chat_client.ainvoke(input=[SystemMessage(system_prompt), HumanMessage(user_message)])

    total_tokens = response.response_metadata.get("token_usage", {}).get("total_tokens", 0)
    token_tracker.add_tokens(tokens=total_tokens)
    print(f"DEBUG: Got intermediate response (tokens={total_tokens}): {response.content}")

    return response.content


async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_client = UserClient()
    batch_size = 100

    # user_question = input("> ").strip()
    user_question = "Do we have someone with name John that loves traveling?"
    if user_question:
        print("\n--- Searching user database ---")
        available_users = user_client.get_all_users()
        batched_users = [available_users[i:i + batch_size] for i in range(0, len(available_users), batch_size)]

        tasks: list[Coroutine[Any, Any, str]] = []
        for batch in batched_users:
            context = join_context(batch, "User")
            message = USER_PROMPT.format(context=context, query=user_question)
            tasks.append(generate_response(BATCH_SYSTEM_PROMPT, message))

        all_responses = await asyncio.gather(*tasks)

        responses = [response for response in all_responses if response != 'NO_MATCHES_FOUND']

        if responses:
            result_request_context = "\n\n".join(responses)
            result_request_message = USER_PROMPT.format(context=result_request_context, query=user_question)
            final_response = await generate_response(FINAL_SYSTEM_PROMPT, result_request_message)
            print(f"{Style.RESET_ALL}{Fore.CYAN}{Style.BRIGHT}Assistant > "
                  f"{Style.RESET_ALL}{Fore.GREEN}{Style.BRIGHT}{final_response}")

        else:
            print(f"{Style.RESET_ALL}{Fore.CYAN}{Style.BRIGHT}Assistant > "
                  f"{Style.RESET_ALL}{Fore.GREEN}{Style.BRIGHT}No users found matching")

        print("=" * 100)
        print(token_tracker.get_summary())

if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation