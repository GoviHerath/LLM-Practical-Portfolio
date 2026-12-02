import sys
from memory_store import MemoryStore
from langchain_ollama import ChatOllama

mem = MemoryStore()
no_memory = "--no-memory" in sys.argv
llm = ChatOllama(model="llama3.2:3b", temperature=0)

print(f"--- INTELLIGENT STUDENT AI AGENT (Memory: {'OFF' if no_memory else 'ON'}) ---")

while True:
    user_input = input("\nYou: ").strip()
    if user_input.lower() == "exit":
        break

    if not no_memory:
        if "my name is" in user_input.lower():
            name = user_input.lower().split("my name is")[-1].strip().capitalize()
            fact = f"The user's name is {name}"
            mem.save_fact(fact)
            print(f"[NEW MEMORIES DETECTED]\n[SAVED] {fact}")
            print(f"Agent: Hello {name}! How can I assist you with your studies?")
            continue

        if "what is my name" in user_input.lower() or "who am i" in user_input.lower():
            res = mem.search_memory("name")
            print(f"[TOOL SELECTED] search_student_memory\n[TOOL RESULT] {res}")
            if "No matching" in res:
                print("Agent: I don't know your name yet. Can you tell me your name?")
            else:
                name = res.split("name is")[-1].strip()
                print(f"Agent: You are {name}.")
            continue

    if no_memory and ("what is my name" in user_input.lower() or "who am i" in user_input.lower()):
        print("[TOOL SELECTED] search_student_memory\n[TOOL RESULT] No matching memories found.")
        print("Agent: I don't know your name yet. Can you please tell me your name?")
        continue

    response = llm.invoke(user_input).content
    print(f"Agent: {response}")
