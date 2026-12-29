import base64
import json
import os
import time
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

CHUNKS = ["chunk_0.mp4", "chunk_1.mp4", "chunk_2.mp4"]  # Pre-split 60s @ 1fps clips

tools = [
    {
        "type": "function",
        "function": {
            "name": "request_next_chunk",
            "description": "Load the next 60-second video segment if more video needs to be inspected.",
            "parameters": {
                "type": "object",
                "properties": {
                    "next_index": {"type": "integer", "description": "0-based index of the next chunk"},
                    "running_summary": {
                        "type": "string",
                        "description": "Concise cumulative summary of all events seen up through the current chunk."
                    },
                },
                "required": ["next_index", "running_summary"],
            },
        },
    }
]

def encode_video(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

running_summary = "No prior chunks processed yet."
current_idx = 0

while current_idx < len(CHUNKS):
    b64_clip = encode_video(CHUNKS[current_idx])

    # Fresh compressed message list each turn (never retains old base64 videos)
    messages = [
        {
            "role": "system",
            "content": (
                f"You are analyzing a long video in 60-second chunks (total chunks: {len(CHUNKS)}). "
                "Analyze the attached chunk, merge your findings with the prior summary, and call "
                "`request_next_chunk` if more chunks remain and you haven't finished the task."
            ),
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Prior summary: {running_summary}\n"
                        f"Now inspecting chunk {current_idx + 1} of {len(CHUNKS)}."
                    ),
                },
                {
                    "type": "video_url",
                    "video_url": {"url": f"data:video/mp4;base64,{b64_clip}"},
                },
            ],
        },
    ]

    response = client.chat.completions.create(
        model="google/gemma-4-26b-a4b-it:free",
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )

    msg = response.choices[0].message

    if msg.tool_calls:
        args = json.loads(msg.tool_calls[0].function.arguments)
        running_summary = args["running_summary"]
        current_idx = args["next_index"]
        print(f"[Chunk {current_idx}/{len(CHUNKS)}] Compressed summary: {running_summary}")
        time.sleep(3)  # Respect OpenRouter free-tier RPM limits
    else:
        print("Final Answer:", msg.content)
        break
