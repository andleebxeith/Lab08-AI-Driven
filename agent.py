import os
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)


# ==================================================
# TASK 1: LLM CONNECTION AND SYSTEM PROMPT
# ==================================================

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("Gemini API key not found in .env")

# Initialize Gemini
llm = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    max_retries=3,
    timeout=60
)

BASE_DIR = Path(__file__).resolve().parent

GOAL = "Write a 5-sentence research brief on: Benefits of Unit Testing"

SYSTEM_PROMPT = """
ROLE:
You are a Research Brief Agent that researches topics
and creates concise, informative research briefs.

GOAL:
Write a clear 5-sentence research brief on the given topic
using information collected through available tools.

RULES:
1. Break the research goal into smaller subtasks.
2. Use available tools to collect relevant notes.
3. Use reliable and relevant information.
4. Do not invent facts or unsupported claims.
5. Keep the research concise and focused.
6. Follow the required output format.

OUTPUT FORMAT:
A Markdown research brief containing exactly 5 sentences.
Include a suitable heading and clear language.
"""


def get_text(response):
    """Convert Gemini response content into a string."""

    content = response.content

    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )

    return str(content)


# ==================================================
# TASK 2: TASK DECOMPOSITION AND JSON VALIDATION
# ==================================================

def decompose(goal, force_bad_json=False):

    prompt = f"""
Break the following research goal into 3 to 5
clear and actionable subtasks.

Return ONLY valid JSON.
Do not use Markdown code fences.

Required format:
[
    {{"id": 1, "description": "First subtask"}},
    {{"id": 2, "description": "Second subtask"}},
    {{"id": 3, "description": "Third subtask"}}
]

Research goal: {goal}
"""

    if force_bad_json:
        prompt += "\nReturn invalid JSON intentionally for testing."

    for attempt in range(2):

        try:
            response = llm.invoke(prompt)
            raw = get_text(response)

            raw = re.sub(r"```(?:json)?", "", raw).strip()
            raw = raw.replace("```", "").strip()

            plan = json.loads(raw)

            if not isinstance(plan, list):
                raise ValueError("Plan must be a list.")

            if not 3 <= len(plan) <= 5:
                raise ValueError(
                    "Plan must contain 3 to 5 subtasks."
                )

            for item in plan:

                if not isinstance(item, dict):
                    raise ValueError(
                        "Each subtask must be an object."
                    )

                if not isinstance(item.get("id"), int):
                    raise ValueError(
                        "Each subtask must have an integer ID."
                    )

                if not isinstance(item.get("description"), str):
                    raise ValueError(
                        "Description must be a string."
                    )

                if not item["description"].strip():
                    raise ValueError(
                        "Description cannot be empty."
                    )

            return plan

        except (json.JSONDecodeError, ValueError, TypeError) as e:

            print(f"Attempt {attempt + 1} failed: {e}")

            if attempt == 0:

                print("Retrying with a stricter JSON prompt...")

                prompt = f"""
Return ONLY a valid JSON array.
Include exactly 3 objects.
Each object must have an integer id and a non-empty description.

Example:
[
    {{"id": 1, "description": "Research the topic"}},
    {{"id": 2, "description": "Identify key benefits"}},
    {{"id": 3, "description": "Summarize findings"}}
]

Goal: {goal}
"""

    raise ValueError(
        "Could not generate a valid plan after retrying."
    )


# ==================================================
# TASK 3: CREATE AND BIND THREE TOOLS
# ==================================================

@tool
def search_notes(query: str) -> str:
    """Search predefined research notes for information about a topic."""

    notes = {
        "unit testing": [
            "Unit testing checks individual components of software.",
            "It helps developers detect bugs early.",
            "Unit tests make code easier to maintain.",
            "Automated unit tests support safe code changes.",
            "Unit testing helps isolate errors in individual functions."
        ]
    }

    matching_notes = []

    for topic, topic_notes in notes.items():

        if topic in query.lower() or query.lower() in topic:
            matching_notes.extend(topic_notes)

    if not matching_notes:
        return "No matching research notes were found."

    return "\n".join(matching_notes)


@tool
def read_file(path: str) -> str:
    """Read a file located inside the lab08 project folder."""

    file_path = (BASE_DIR / path).resolve()

    if not file_path.is_relative_to(BASE_DIR):
        return "Error: Access outside lab08 is not allowed."

    if not file_path.is_file():
        return "Error: File does not exist."

    try:
        return file_path.read_text(encoding="utf-8")

    except OSError as e:
        return f"Error: File reading failed: {e}"


@tool
def write_file(path: str, text: str) -> str:
    """Write text to a file inside the lab08 project folder only."""

    file_path = (BASE_DIR / path).resolve()

    if not file_path.is_relative_to(BASE_DIR):
        return "Error: Writing outside lab08 is not allowed."

    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)

        file_path.write_text(
            text,
            encoding="utf-8"
        )

        return f"Successfully saved file: {path}"

    except OSError as e:
        return f"Error: File writing failed: {e}"


# Register tools
tools = {
    "search_notes": search_notes,
    "read_file": read_file,
    "write_file": write_file
}

# Bind tools to Gemini
llm_tools = llm.bind_tools(list(tools.values()))


# ==================================================
# TASK 3: TOOL EXECUTION
# ==================================================

def run_tool_demo(subtask):

    print("\nSending subtask to Gemini...")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),

        HumanMessage(
            content=f"""
Complete this research subtask:

{subtask}

Choose the most appropriate tool from the available tools.
Use search_notes to find relevant research information.
Do not answer without attempting a tool call.
"""
        )
    ]

    response = llm_tools.invoke(messages)

    print("\nSelected tool calls:", response.tool_calls)

    if not response.tool_calls:

        print("Gemini did not select a tool.")
        print("Response:", get_text(response))
        return

    messages.append(response)

    for call in response.tool_calls:

        tool_name = call["name"]
        tool_args = call["args"]

        print(f"\nTool selected by Gemini: {tool_name}")
        print("Arguments:", tool_args)

        if tool_name not in tools:
            result = "Error: Unknown tool selected."

        else:
            try:
                result = tools[tool_name].invoke(tool_args)

            except Exception as e:
                result = f"Error: Tool execution failed: {e}"

        print("\nTool Result:")
        print(result)

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=call["id"]
            )
        )

    final_response = llm_tools.invoke(messages)

    print("\nFinal Answer:")
    print(get_text(final_response))


# ==================================================
# TASK 4: SHORT-TERM AND LONG-TERM MEMORY
# ==================================================

MEMORY_FILE = BASE_DIR / "memory.json"

short_term_memory = []
short_term_summary = ""

MAX_MEMORY_MESSAGES = 3


def load_long_term_memory():

    if MEMORY_FILE.exists():

        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as file:
                memory = json.load(file)

            if (
                isinstance(memory, dict)
                and isinstance(memory.get("facts"), list)
            ):
                return memory

            print("Invalid memory structure. Starting fresh.")

        except (json.JSONDecodeError, OSError):
            print("Memory file could not be read. Starting fresh.")

    return {"facts": []}


def save_long_term_memory(memory):

    with open(MEMORY_FILE, "w", encoding="utf-8") as file:
        json.dump(memory, file, indent=4)


def save_fact(fact):

    memory = load_long_term_memory()

    if fact not in memory["facts"]:
        memory["facts"].append(fact)

    save_long_term_memory(memory)

    print("\nLong-term memory saved:", fact)


def update_short_term_memory(user_message, assistant_message):

    global short_term_summary

    short_term_memory.append({
        "user": user_message,
        "assistant": assistant_message
    })

    if len(short_term_memory) > MAX_MEMORY_MESSAGES:
        short_term_memory.pop(0)

    short_term_summary = "\n".join(
        f"User: {item['user']}\nAssistant: {item['assistant']}"
        for item in short_term_memory
    )


def get_memory_context():

    memory = load_long_term_memory()

    facts = "\n".join(
        f"- {fact}" for fact in memory["facts"]
    )

    return f"""
SHORT-TERM MEMORY SUMMARY:
{short_term_summary if short_term_summary else "No recent interactions."}

LONG-TERM MEMORY FACTS:
{facts if facts else "No saved facts yet."}
"""


def run_memory_demo():

    print("\n========== TASK 4: MEMORY MANAGEMENT ==========")

    memory = load_long_term_memory()

    print("\nLoaded Long-Term Memory:")
    print(json.dumps(memory, indent=4))

    # FIRST RUN
    question1 = "What is unit testing?"

    print("\n========== MEMORY RUN 1 ==========")
    print("Question:", question1)

    response1 = llm.invoke(
        f"""
Answer this question briefly:

{question1}

Use this information:
Unit testing checks individual components of software.
"""
    )

    answer1 = get_text(response1)

    print("\nAnswer 1:")
    print(answer1)

    update_short_term_memory(question1, answer1)

    save_fact(
        "Unit testing checks individual components of software."
    )

    # SECOND RUN
    question2 = "How does unit testing help improve software quality?"

    print("\n========== MEMORY RUN 2 ==========")
    print("Question:", question2)

    context = get_memory_context()

    print("\nRetrieved Memory:")
    print(context)

    response2 = llm.invoke(
        f"""
Answer this question briefly:

{question2}

Use the following memory from the previous interaction:

{context}

Explain how the previous information relates to software quality.
"""
    )

    answer2 = get_text(response2)

    print("\nAnswer 2:")
    print(answer2)

    update_short_term_memory(question2, answer2)

    save_fact(
        "Unit testing helps developers detect software defects early."
    )

    print("\nUpdated Short-Term Memory:")
    print(short_term_summary)

    print("\nUpdated Long-Term Memory:")
    print(json.dumps(load_long_term_memory(), indent=4))

    print("\nTask 4 completed successfully!")


# ==================================================
# TASK 5: AUTONOMOUS AGENT LOOP
# ==================================================

MAX_STEPS = 10

LOG_FILE = BASE_DIR / "agent_log.txt"

completed_subtasks = []


def log_step(subtask, tool_name, result):

    with open(LOG_FILE, "a", encoding="utf-8") as file:

        file.write("\n-----------------------------\n")
        file.write(f"Subtask: {subtask}\n")
        file.write(f"Tool Used: {tool_name}\n")
        file.write(
            f"Result Length: {len(str(result))} characters\n"
        )
        file.write("-----------------------------\n")


def execute_autonomous_subtask(subtask, call_budget):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),

        HumanMessage(
            content=f"""
Complete this research subtask:

{subtask}

Use the available tools to collect relevant information.
Select the most appropriate tool.
You must attempt to use a tool.
"""
        )
    ]

    # Count the model call
    if call_budget["used"] >= MAX_STEPS:
        print("Maximum model-call limit reached.")
        return None

    response = llm_tools.invoke(messages)
    call_budget["used"] += 1

    if not response.tool_calls:

        print("No tool selected. Stopping safely.")

        log_step(subtask, "No tool selected", "No result")

        return None

    messages.append(response)

    collected_results = []

    for call in response.tool_calls:

        tool_name = call["name"]
        tool_args = call["args"]

        print(f"\nExecuting tool: {tool_name}")
        print("Arguments:", tool_args)

        if tool_name not in tools:

            result = "Error: Unknown tool selected."

        else:

            try:
                result = tools[tool_name].invoke(tool_args)

            except Exception as e:
                result = f"Error: Tool execution failed: {e}"

        print("\nTool result:")
        print(result)

        log_step(subtask, tool_name, result)

        # Stop safely if tool execution fails
        if str(result).startswith("Error:"):

            print("Tool failed. Stopping safely.")

            return None

        collected_results.append(str(result))

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=call["id"]
            )
        )

    # Check model-call limit before final response
    if call_budget["used"] >= MAX_STEPS:
        print("Maximum model-call limit reached.")
        return None

    final_response = llm_tools.invoke(messages)
    call_budget["used"] += 1

    answer = get_text(final_response)

    return (
        "Tool information:\n"
        + "\n".join(collected_results)
        + "\nModel summary:\n"
        + answer
    )


def run_autonomous_agent(goal):

    print("\n========== TASK 5: AUTONOMOUS AGENT ==========")

    completed_subtasks.clear()

    # Reset log for this run
    with open(LOG_FILE, "w", encoding="utf-8") as file:
        file.write("AUTONOMOUS AGENT EXECUTION LOG\n")

    # Generate research plan
    print("\nGenerating research plan...")

    plan = decompose(goal)

    print("\nResearch Plan:")

    for item in plan:
        print(
            f"{item['id']}. {item['description']}"
        )

    call_budget = {"used": 0}

    research_results = []

    # Execute subtasks
    for subtask in plan:

        if call_budget["used"] >= MAX_STEPS:
            print("\nMaximum model-call limit reached.")
            break

        description = subtask["description"]

        print("\n--------------------------------")
        print("Working on:", description)

        # Retrieve memory
        memory_context = get_memory_context()

        full_subtask = (
            description
            + "\nUse this available memory:\n"
            + memory_context
        )

        result = execute_autonomous_subtask(
            full_subtask,
            call_budget
        )

        if result is None:

            print("\nSubtask failed. Stopping agent safely.")
            break

        # Store completed results
        research_results.append(result)

        completed_subtasks.append(description)

        # Update memory
        update_short_term_memory(description, result)

        save_fact(
            f"Research completed: {description}"
        )

        print("\nSubtask completed successfully!")

    # Completion check
    print("\n========== COMPLETION CHECK ==========")

    print(
        f"Completed {len(completed_subtasks)} "
        f"out of {len(plan)} subtasks."
    )

    print(
        f"Model calls used: {call_budget['used']} / {MAX_STEPS}"
    )

    if len(completed_subtasks) != len(plan):

        print("Research incomplete. No final brief generated.")
        return

    # Generate final brief
    print("\nGenerating final research brief...")

    if call_budget["used"] >= MAX_STEPS:

        print("Maximum model-call limit reached.")
        return

    context = "\n".join(research_results)

    final_prompt = f"""
You are a Research Brief Agent.

Research goal:
{goal}

Research information:
{context}

Write a Markdown research brief containing:
- A suitable heading.
- Exactly 5 sentences in the brief body.
- Clear and concise language.
- No unsupported claims.

Return only the final Markdown brief.
"""

    final_response = llm.invoke(final_prompt)
    call_budget["used"] += 1

    brief = get_text(final_response)

    # Save final brief using write_file tool
    save_result = write_file.invoke({
        "path": "brief.md",
        "text": brief
    })

    print("\nFinal Brief:")
    print(brief)

    print("\nFile result:", save_result)

    if str(save_result).startswith("Successfully"):

        print("\nResearch brief saved to brief.md")

    else:

        print("\nCould not save the research brief.")

    log_step(
        "Generate final research brief",
        "write_file",
        save_result
    )

    print(
        f"\nTotal model calls: {call_budget['used']} / {MAX_STEPS}"
    )

    print("\nAutonomous agent finished!")


# ==================================================
# TASK 5: DELIBERATE FAILURE TEST
# ==================================================

def run_failure_test():

    print("\n========== TASK 5: FAILURE TEST ==========")

    test_subtask = "Test reading a missing file."

    print("\nTesting a deliberately failing tool...")

    # Intentionally read a file that does not exist
    result = read_file.invoke({
        "path": "this_file_does_not_exist.txt"
    })

    print("\nTool result:")
    print(result)

    log_step(
        test_subtask,
        "read_file",
        result
    )

    if str(result).startswith("Error:"):

        print("\nFailure detected successfully.")
        print("Agent can stop safely when a tool fails.")

    else:

        print("\nFailure test did not behave as expected.")


# ==================================================
# MAIN PROGRAM: RUN ALL FIVE TASKS
# ==================================================

if __name__ == "__main__":

    # ----------------------------------------------
    # RUN TASK 1
    # ----------------------------------------------

    print("\n========== TASK 1: LLM CONNECTION ==========")

    print("\nAgent Goal:")
    print(GOAL)

    print("\nSystem Prompt:")
    print(SYSTEM_PROMPT)

    print("\nTesting Gemini connection:")

    response = llm.invoke(
        "Explain what an AI agent is in exactly 3 sentences."
    )

    print(get_text(response))

    print("\nTask 1 completed successfully!")

    # ----------------------------------------------
    # RUN TASK 2
    # ----------------------------------------------

    print("\n========== TASK 2: DECOMPOSITION ==========")

    plan = decompose(GOAL)

    print("\nGenerated Research Plan:")

    for subtask in plan:
        print(
            f"{subtask['id']}. {subtask['description']}"
        )

    print("\nTesting invalid JSON handling:")

    try:
        decompose(GOAL, force_bad_json=True)

        print(
            "The model returned valid JSON despite "
            "the test instruction."
        )

    except ValueError as e:

        print("Agent stopped safely:", e)

    print("\nTask 2 completed successfully!")

    # ----------------------------------------------
    # RUN TASK 3
    # ----------------------------------------------

    print("\n========== TASK 3: TOOL EXECUTION ==========")

    subtask = "Find three important facts about unit testing."

    run_tool_demo(subtask)

    print("\nTask 3 completed successfully!")

    # ----------------------------------------------
    # RUN TASK 4
    # ----------------------------------------------

    run_memory_demo()

    # ----------------------------------------------
    # RUN TASK 5
    # ----------------------------------------------

    run_autonomous_agent(GOAL)

    # Deliberately test a failing tool
    run_failure_test()

    print("\n========== ALL FIVE TASKS FINISHED ==========")