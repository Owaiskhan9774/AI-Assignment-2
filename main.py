import os
import chainlit as cl

from dotenv import load_dotenv
from agents import (
    Agent,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    RunConfig,
    Runner
)

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model
)

agent = Agent(
    name="Assistant",
    instructions="You are a helpful AI assistant.",
    model=model
)


@cl.on_chat_start
async def start():
    cl.user_session.set("chat_history", [])


@cl.on_message
async def main(message: cl.Message):

    chat_history = cl.user_session.get("chat_history")

    result = await Runner.run(
        agent,
        input=chat_history + [
            {
                "role": "user",
                "content": message.content
            }
        ],
        run_config=config
    )

    cl.user_session.set(
        "chat_history",
        result.to_input_list()
    )

    await cl.Message(
        content=result.final_output
    ).send()