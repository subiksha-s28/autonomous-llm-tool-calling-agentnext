
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()


# Input validation using Pydantic
class CalculationInput(BaseModel):
    operation: str = Field(description="add, subtract, multiply or divide")
    a: float = Field(description="First number")
    b: float = Field(description="Second number")


# Python calculation tool
@tool(args_schema=CalculationInput)
def calculate(operation: str, a: float, b: float) -> str:
    """Perform accurate mathematical calculations."""

    if operation == "add":
        result = a + b
    elif operation == "subtract":
        result = a - b
    elif operation == "multiply":
        result = a * b
    elif operation == "divide":
        if b == 0:
            return "Error: Cannot divide by zero"
        result = a / b
    else:
        return "Unsupported operation"

    return str(result)


# Connect OpenAI model with tools
def main():
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        print("Please configure your OpenAI API key.")
        return

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=api_key
    )

    agent = llm.bind_tools([calculate])

    question = input("Enter your question: ")

    messages = [HumanMessage(content=question)]

    response = agent.invoke(messages)
    messages.append(response)

    for tool_call in response.tool_calls:
        result = calculate.invoke(tool_call["args"])

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

    if response.tool_calls:
        final_response = llm.invoke(messages)
        print("Agent:", final_response.content)
    else:
        print("Agent:", response.content)


if __name__ == "__main__":
    main()
