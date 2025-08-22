
import os
from dotenv import load_dotenv
from agents import Agent, RunConfig, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
import chainlit as cl


load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise ValueError("api key not found")

@cl.on_chat_start
async def start():
    external_client = AsyncOpenAI(
        api_key=gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    model = OpenAIChatCompletionsModel(
        model="gemini-2.0-flash",
        openai_client=external_client
    )

    config = RunConfig(
        model=model,
        model_provider=external_client,
        tracing_disabled=True
    )

    cl.user_session.set("chat history", [])
    cl.user_session.set("config", config)

    agent = Agent(
        name="Professional Assistant",
        instructions="You are a professional and smart assistant gives answers to all queries",
    )

    cl.user_session.set("agent", agent)
    await cl.Message(content="Welcome to Mahad Khan AI").send()

@cl.on_message
async def message(message: cl.Message):
    response = cl.Message(content="Thinking..")
    await response.send()
    history = cl.user_session.get("chat history") or []
    history.append({"role": "user", "content": message.content})

    agent = cl.user_session.get("agent")
    config = cl.user_session.get("config")

    
    result = Runner.run_sync(
        agent,
        input=history,
        run_config=config
    )


    await cl.Message(content=result.final_output).send()

  
    history.append({"role": "assistant", "content": result.final_output})
    cl.user_session.set("chat history", history)