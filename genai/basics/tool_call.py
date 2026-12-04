from langchain_core.tools import tool
from langchain_openai import ChatOpenAI  # Ya ChatGoogleGenerativeAI

# 1. @tool se apna function banayein (Docstring likhna zaroori hai!)
@tool
def add_numbers(a: int, b: int) -> int:
    """Do numbers ko aapas mein jama (add) karne ke liye."""
    return a + b

# 2. LLM initialize karein aur tool ko jorein (bind karein)
llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools([add_numbers])

# 3. LLM ko call karein
response = llm_with_tools.invoke("5 aur 12 kitne hote hain?")

# 4. LLM ka faisla dekhein (kya us ne tool call kiya?)
print(response.tool_calls)

# 5. Asal function ko run karein (agar LLM ne call kiya ho)
if response.tool_calls:
    tool_args = response.tool_calls[0]["args"]
    result = add_numbers.invoke(tool_args)
    print("Final Result:", result)
