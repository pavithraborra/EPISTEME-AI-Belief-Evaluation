import time
import ollama

def ask_model(prompt, model="qwen2.5:3b", temperature=0.0, system_prompt=None, max_retries=3):
    """
    Call Ollama model with deterministic temperature.
    Supports system prompt and automatic retries.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            result = ollama.chat(
                model=model,
                messages=messages,
                options={"temperature": temperature}
            )
            return result["message"]["content"].strip()
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            time.sleep(1.5 * (attempt + 1))

if __name__ == "__main__":
    resp = ask_model("Say READY", model="qwen2.5:3b")
    print(f"Test call successful: {resp}")
