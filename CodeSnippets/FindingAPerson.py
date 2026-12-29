import base64
import json
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# 1. Your 10 labeled reference face photos
reference_faces = [
    {"name": "Alice", "path": "faces/alice.jpg"},
    {"name": "Bob", "path": "faces/bob.jpg"},
    # ... up to 10 people
]

# 2. Build the interleaved prompt
content = [
    {
        "type": "text",
        "text": (
            "Below are reference photos of known people, followed by a target video frame. "
            "Identify which of the known people appear in the target frame. "
            "Return ONLY valid JSON with a list of matches (name, confidence, and brief visual reason)."
        ),
    }
]

for person in reference_faces:
    content.append({"type": "text", "text": f"Reference person: {person['name']}"})
    content.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{encode_image(person['path'])}"},
    })

# 3. Append the target video frame at the end
content.append({"type": "text", "text": "Target video frame to analyze:"})
content.append({
    "type": "image_url",
    "image_url": {"url": f"data:image/jpeg;base64,{encode_image('target_frame.jpg')}"},
})

response = client.chat.completions.create(
    model="google/gemma-4-31b-it:free",  # Best accuracy for dense multi-image visual comparison
    messages=[{"role": "user", "content": content}],
    temperature=0.1,  # Keep low to reduce false-positive name guesses
)

print(response.choices[0].message.content)
