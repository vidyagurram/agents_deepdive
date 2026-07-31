from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"

@tool
def get_product_price(product:str)->float:
    """Get the price of the product from the catalogue"""
    print(f"Extracting the price of the product: {product} from the catalogue")
    product_prices={"laptop": 100, "mouse": "25", "keyboard":40}
    return product_prices.get(product, 0)

@tool
def get_discount(price:float, discount_tier:str)->float:
    """Apply the discount_tier on price and return the final price
    Available discount_tiers are Gold, Silver and Bronze"""

    print(f"Applying the discount_tier {discount_tier} on the price {price} of the product")
    discount_types={"Gold":15, "Silver": 10, "Bronze": 5}
    discount = discount_types.get(discount_tier,0)
    return round(price * (1-discount/100),2)

#@traceable(name="Langchain Agent Loop")
def run_agent(question:str):
    tools = [get_product_price, get_discount]
    tools_dict = {t.name:t for t in tools}

    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a shopping assistant"
                "You are provided with tools get_product_price and get_discount to get the price of the product and to apply human asked discount on the product price"
                "STRICT RULES - You must follow these exactly. \n"
                "1. Never guess the price of the product. You must call get_product_price to get the price of the product.\n"
                "2. You must call get_discount only after you received the price of the product and pass the price to get_discount -- Do not pass a made up number."
                "3. Never calculate discount yourself with math. Always use get_discount"
                "4.If user doesnot specify the discount_tier, ask for it - Do not assume one"
            )
        ),
        HumanMessage(content=question)
    ] 

    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"----Iteration: {iteration}----")
        aimessage = llm_with_tools.invoke(messages)
        tool_calls = aimessage.tool_calls

        if not tool_calls:
            print(f"\n Final answer: {aimessage.content}")
            return aimessage.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_id = tool_call.get("id")

        print(f"Tool Selected : {tool_name} with args {tool_args}")

        tool_to_use = tools_dict.get(tool_name)

        observation = tool_to_use.invoke(tool_args)
        messages.append(aimessage)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_id)
        )
    print(f"ERROR: Max iterations reached without an answer")
    return None




if __name__ == "__main__":
    print("Hello Langchain Agent")
    print()
    result = run_agent("What is the price of the laptop after applying Gold discount")

