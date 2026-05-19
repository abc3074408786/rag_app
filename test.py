import requests

url = "http://127.0.0.1:18082/v1/chat/completions"

payload = {
    "model": "Qwen3.6-35B-A3B-NVFP4-lora-test",
    "messages": [
        {"role": "user", "content": "请帮我写一篇100字的开学典礼"}
    ],
    "temperature": 0.7,
    "max_tokens": 1024
}

response = requests.post(url, json=payload)
print(response.json()["choices"][0]["message"]["content"])
