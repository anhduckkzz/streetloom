"""A language model drives a task by itself, with function calling. Needs: pip install anthropic, and ANTHROPIC_API_KEY. It sends the situation and pictures of the simulator to the API, which costs money.

    python examples/agent.py turn_left --model claude-opus-5-6
"""
import argparse, base64, json
import streetloom
from streetloom import tools

def answer(session, call):
    """The result of a tool as the API wants it. Mistakes go back to the model as text."""
    try: r = session.call(call.name, call.input)
    except (ValueError, TypeError, RuntimeError, OSError) as e: return dict(type="tool_result", tool_use_id=call.id, content=str(e), is_error=True)
    if isinstance(r, tools.Picture): content = [dict(type="image", source=dict(type="base64", media_type="image/jpeg", data=base64.b64encode(r.jpeg()).decode()))]
    else: content = json.dumps(tools.to_json(r))
    return dict(type="tool_result", tool_use_id=call.id, content=content)

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("task", nargs="?", default="turn_left"); a.add_argument("--model", default="claude-opus-5-6"); a.add_argument("--seed", type=int, default=0); a.add_argument("--turns", type=int, default=40, help="at most so many answers of the model"); a = a.parse_args()
    import anthropic
    client = anthropic.Anthropic(); offer = tools.schemas("anthropic", groups=["time", "see", "ego", "change", "task"])
    with tools.Session() as s:
        goal = s.start_task(a.task, seed=a.seed); talk = [dict(role="user", content=f"The task has started. Drive it yourself until it is over, then say in two sentences how it went.\n{json.dumps(tools.to_json(goal))}")]
        for _ in range(a.turns):
            r = client.messages.create(model=a.model, max_tokens=4000, system=tools.INSTRUCTIONS, tools=offer, messages=talk); talk.append(dict(role="assistant", content=r.content)); calls = [b for b in r.content if b.type == "tool_use"]
            for b in r.content: print(b.text if b.type == "text" else f"> {b.name} {json.dumps(b.input)}" if b.type == "tool_use" else "")
            if not calls: break
            talk.append(dict(role="user", content=[answer(s, c) for c in calls]))
        print(json.dumps(s.task_status(), indent=1))
if __name__ == "__main__": main()
