import os
import sys
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from tools_basic import (
    open_calculator,
    get_current_datetime,
    open_notepad_and_write,
    find_files,
    create_text_file,
    get_system_info,
)

llm = ChatOllama(model="llama3.2:3b", temperature=0)

SYSTEM_PROMPT = """You are an intelligent desktop assistant with tool execution capability.
Available tools:
1. open_calculator(expression)
2. get_current_datetime()
3. open_notepad_and_write(text)
4. find_files(directory, extension)
5. create_text_file(filepath, content)
6. get_system_info()

When asked a question, select the appropriate tool and reply with:
TOOL: <tool_name>
ARGS: <argument_value>
If no tool is needed, answer directly.
"""


def execute_tool(tool_name: str, args: str) -> str:
    tool_name = tool_name.split("(")[0].strip()
    args = args.strip().strip('"').strip("'")
    if tool_name == "open_calculator":
        return open_calculator(args)
    elif tool_name == "get_current_datetime":
        return get_current_datetime()
    elif tool_name == "open_notepad_and_write":
        return open_notepad_and_write(args)
    elif tool_name == "find_files":
        parts = [p.strip().strip('"').strip("'") for p in args.split(",")]
        directory = parts[0] if parts and parts[0] else r"C:\Users\Sandu\Desktop"
        ext = parts[1] if len(parts) > 1 and parts[1] else ".pdf"
        if not ext.startswith("."):
            ext = "." + ext
        return find_files(directory, ext)
    elif tool_name == "create_text_file":
        parts = [p.strip().strip('"').strip("'") for p in args.split(",", 1)]
        target = parts[0] if parts and parts[0] else r"C:\Users\Sandu\Desktop\test.txt"
        cnt = parts[1] if len(parts) > 1 else "Hello World"
        if os.path.isdir(target) or target.endswith(("\\", "/")):
            target = os.path.join(target, "test.txt")
        return create_text_file(target, cnt)
    elif tool_name == "get_system_info":
        return get_system_info()
    return "Unknown tool"


def run_agent(query: str) -> None:
    print(f"\nUser: {query}")
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=query)]
    response = llm.invoke(messages).content

    if "TOOL:" in response:
        lines = response.split("\n")
        tool = ""
        arg = ""
        for line in lines:
            if line.startswith("TOOL:"):
                tool = line.replace("TOOL:", "").strip()
            elif line.startswith("ARGS:"):
                arg = line.replace("ARGS:", "").strip()
        print(f"[TOOL SELECTED] {tool}")
        print(f"[TOOL ARGUMENTS] {arg}")
        result = execute_tool(tool, arg)
        print(f"[TOOL RESULT] {result}")
        print(f"Agent: Completed execution using {tool}.")
    else:
        print(f"Agent: {response}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        while True:
            q = input("\nEnter query (or 'exit'): ")
            if q.lower() == "exit":
                break
            run_agent(q)
    else:
        run_agent("perform 7*4")
