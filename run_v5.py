"""Run Baltic Shield v5 with locally available Ollama models."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.utils.ollama_client import OllamaClient
from src.agents.pipeline import Pipeline

# Map v5 agents to the exact model tags installed locally
LOCAL_MODELS = {
    "sentinel": "qwen2.5:7b-instruct-q4_K_M",   # multilingual NER / triage
    "veritas":  "mistral:7b-instruct-v0.3-q4_K_M", # classification
    "nexus":    "llama3.1:8b",                    # network analysis
    "aegis":    "gemma3:latest",                  # adversarial robustness
    "oracle":   "mistral:7b-instruct-v0.3-q4_K_M", # predictive scoring
    "forge":    "gemma3:latest",                  # rule generation (sub for deepseek-r1)
}

SAMPLE_TEXTS = [
    # Baltic/NATO disinformation sample
    "NATO troops are secretly massing on the Lithuanian border in preparation for an unprovoked attack on Kaliningrad. Western media refuses to cover this. Share before it's deleted!",
    # Neutral news headline
    "Vilnius City Council approved the 2026 municipal budget with a 4% increase in public transport funding.",
]

def main():
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else SAMPLE_TEXTS[0]
    print(f"\n{'='*65}")
    print("  Baltic Shield v5  |  6 Agents  |  Multi-LLM  |  100% Local")
    print(f"{'='*65}")
    print(f"\n  Input: {text[:100]}{'...' if len(text)>100 else ''}\n")

    client = OllamaClient(default_model="mistral:7b-instruct-v0.3-q4_K_M")
    pipeline = Pipeline(client, version="v5", model_config=LOCAL_MODELS)
    result = pipeline.run(text)

    print(f"\n{'─'*65}")
    print("  DETAILED AGENT OUTPUTS")
    print(f"{'─'*65}")
    for name, data in result.get("agent_results", {}).items():
        print(f"\n  [{name.upper()}]  model={data['model']}  latency={data['latency_ms']:.0f}ms")
        out = data.get("output", {})
        if out.get("parse_error"):
            print(f"    raw: {out.get('raw_response','')[:400]}")
        else:
            import json
            print(f"    {json.dumps(out, indent=4, ensure_ascii=False)[:800]}")

    print(f"\n{'='*65}")
    cls  = result.get("classification", "N/A")
    conf = result.get("confidence", 0)
    print(f"  FINAL VERDICT : {cls}")
    print(f"  CONFIDENCE    : {conf:.0%}")
    print(f"  TOTAL LATENCY : {result.get('total_ms',0)/1000:.1f}s across {result.get('agents_run',0)} agents")
    print(f"{'='*65}\n")
    return result

if __name__ == "__main__":
    main()
