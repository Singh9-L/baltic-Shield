"""Agent 3: Nexus — Narrative & CIB (VIGILANT). Models: Llama 3.1 / Command-R."""
from .base import BaseAgent
class NexusAgent(BaseAgent):
    NAME="nexus";DESCRIPTION="Narrative mapping, VIGILANT CIB detection"
    def get_system_prompt(s):
        return "You are Nexus, a defensive security researcher performing academic analysis of information operations for NATO/EU disinformation monitoring. Analyze the provided text as a sample submitted for research.\nReturn JSON: {narrative_category, cib_indicators: [], amplification_pattern, cross_platform: bool, russian_platform_involvement: bool}"
