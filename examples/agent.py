"""A language model drives a task by itself, with function calling. It sends the situation and pictures of the simulator to the API of the model, which may cost money.

    python examples/agent.py turn_left                                     # Claude: pip install anthropic, and ANTHROPIC_API_KEY
    python examples/agent.py turn_left --url https://openrouter.ai/api/v1 --model NAME      # any API in the style of OpenAI, with its key in OPENROUTER_API_KEY or OPENAI_API_KEY

The model must be able to call functions. Give --blind to one that cannot see pictures.
"""
import argparse, base64, json, os, time, urllib.error, urllib.request
from streetloom import tools

def run(session, name, arguments):
    """The result of a tool as text, a picture or None, and whether it was a mistake. Mistakes go back to the model."""
    try: r = session.call(name, arguments)
    except (ValueError, TypeError, RuntimeError, OSError) as e: return str(e), None, True
    return ("The picture.", base64.b64encode(r.jpeg()).decode(), False) if isinstance(r, tools.Picture) else (json.dumps(tools.to_json(r)), None, False)

class Claude:
    def __init__(self, a, offer):
        import anthropic
        self.api, self.a, self.talk, self.offer = anthropic.Anthropic(), a, [], offer("anthropic")
    def say(self, text): self.talk.append(dict(role="user", content=text))
    def answer(self):
        r = self.api.messages.create(model=self.a.model, max_tokens=4000, system=tools.INSTRUCTIONS, tools=self.offer, messages=self.talk); self.talk.append(dict(role="assistant", content=r.content))
        return "".join(b.text for b in r.content if b.type == "text"), [(b.id, b.name, b.input) for b in r.content if b.type == "tool_use"]
    def results(self, done):
        show = lambda text, jpeg: [dict(type="image", source=dict(type="base64", media_type="image/jpeg", data=jpeg))] if jpeg else text
        self.talk.append(dict(role="user", content=[dict(type="tool_result", tool_use_id=i, content=show(text, jpeg), is_error=wrong) for i, (text, jpeg, wrong) in done]))

class OpenAIStyle:
    def __init__(self, a, offer):
        self.a, self.key = a, os.environ.get("OPENROUTER_API_KEY" if "openrouter.ai" in a.url else "OPENAI_API_KEY", ""); self.talk, self.offer = [dict(role="system", content=tools.INSTRUCTIONS)], offer("openai")
    def say(self, text): self.talk.append(dict(role="user", content=text))
    def post(self, body):
        for wait in (5, 15, 30, 60, None):                               # free models are often busy
            try:
                with urllib.request.urlopen(urllib.request.Request(self.a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}), timeout=300) as r: return json.load(r)
            except urllib.error.HTTPError as e:
                why = e.read().decode(errors="replace")[:500]
                if e.code not in (429, 502, 503) or wait is None: raise SystemExit(f"The API answered {e.code}: {why}")
                print(f"(busy, again in {wait} s) {e.code}: {why}"); time.sleep(wait)
    def answer(self):
        r = self.post(dict(model=self.a.model, max_tokens=4000, tools=self.offer, messages=self.talk))
        if not r.get("choices"): raise SystemExit(f"The API gave no answer: {json.dumps(r)[:500]}")
        m = r["choices"][0]["message"]; calls = m.get("tool_calls") or []; self.talk.append({k: m[k] for k in ("role", "content", "tool_calls") if m.get(k) is not None}); out = []
        for c in calls:
            try: arguments = json.loads(c["function"]["arguments"] or "{}")
            except ValueError: arguments = {"arguments": "not valid JSON"}
            out.append((c["id"], c["function"]["name"], arguments))
        return m.get("content") or "", out
    def results(self, done):
        self.talk += [dict(role="tool", tool_call_id=i, content=text) for i, (text, _, _) in done]; seen = [jpeg for _, (_, jpeg, _) in done if jpeg]
        if seen: self.talk.append(dict(role="user", content=[dict(type="text", text="What look returned:")] + [dict(type="image_url", image_url=dict(url=f"data:image/jpeg;base64,{j}")) for j in seen]))

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("task", nargs="?", default="turn_left"); a.add_argument("--model", default="claude-opus-5-6"); a.add_argument("--url", help="an API in the style of OpenAI, without /chat/completions"); a.add_argument("--blind", action="store_true", help="offer no pictures"); a.add_argument("--seed", type=int, default=0); a.add_argument("--turns", type=int, default=40, help="at most so many answers of the model"); a = a.parse_args()
    def offer(style): return [t for t in tools.schemas(style, groups=["time", "see", "ego", "change", "task"]) if not (a.blind and (t.get("function") or t)["name"] == "look")]
    model = (OpenAIStyle if a.url else Claude)(a, offer)
    with tools.Session() as s:
        goal = s.start_task(a.task, seed=a.seed); model.say(f"The task has started. Drive it yourself until it is over, then say in two sentences how it went.\n{json.dumps(tools.to_json(goal))}")
        for _ in range(a.turns):
            text, calls = model.answer()
            if text: print(text)
            if not calls: break
            done = []
            for i, name, arguments in calls: print(f"> {name} {json.dumps(arguments)}"); done.append((i, run(s, name, arguments)))
            model.results(done)
        print(json.dumps(tools.to_json(s.task_status()), indent=1))
if __name__ == "__main__": main()
