# Lab 08: Research Brief Agent

## Project Description
This project implements an AI-powered Research Brief Agent using Python, LangChain, and Google Gemini.

The agent can break research goals into smaller subtasks, use tools to collect information, manage short-term and long-term memory, and autonomously generate research briefs.

## Features
- Gemini LLM integration
- Task decomposition
- Tool execution using LangChain
- Short-term and long-term memory
- Autonomous task execution
- Error handling and safe stopping
- Automatic generation of a Markdown research brief

## Technologies Used
- Python
- LangChain
- Google Gemini
- python-dotenv

## How to Run

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install the required packages:
   `pip install langchain langchain-core langchain-google-genai python-dotenv`
4. Create a `.env` file and add your Gemini API key:
   `GOOGLE_API_KEY=your_api_key`
5. Run:
   `python agent.py`

## Output Files
- `brief.md`: Generated research brief.
- `memory.json`: Stored long-term memory.
- `agent_log.txt`: Agent execution log.