from groq import Groq

class LLM:
    def __init__(self, key, model):
        if not key: raise RuntimeError("GROQ_API_KEY is not set.")
        self.client, self.model = Groq(api_key=key, timeout=60, max_retries=2), model
    def __call__(self, system, user, json_mode=False):
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = self.client.chat.completions.create(model=self.model, temperature=0.1,
            max_completion_tokens=4000,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
        return r.choices[0].message.content or ""
