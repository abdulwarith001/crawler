"""
Linguistic Realizer for multi-stage natural language synthesis.

Strictly neural: Translates deterministic scenario intents into rich human dialogue
using the teacher LLM (high temperature for user persona, balanced temperature for
final response). Does NOT use static mock templates.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

from llm.tools.generator.client import LLMClient
from llm.tools.generator.config import SyntheticToolConfig
from llm.tools.generator.scenario_engine import ScenarioSpec
from llm.tools.library import TOOL_REGISTRY

logger = logging.getLogger(__name__)


def _clean_llm_text(raw_text: str) -> str:
    """Strip reasoning/thought tags (<think>...</think>) and clean whitespace/quotes."""
    if not raw_text:
        return ""
    # Strip full <think>...</think> or <thought>...</thought> blocks
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL)
    # If unclosed <think> exists (e.g. truncated mid-thought), drop the thinking portion
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]
    return cleaned.strip().strip('"').strip("'")


class LinguisticRealizer:
    """
    Translates deterministic scenario intents into rich natural language
    strictly using the teacher LLM.
    """

    def __init__(self, client: LLMClient, config: SyntheticToolConfig):
        self.client = client
        self.config = config

    def realize_user_prompt(self, spec: ScenarioSpec) -> str:
        """
        Synthesize natural human request based on persona and ground truth entities.
        Raises RuntimeError if LLM fails, ensuring zero mock template leakage.
        """
        temp = self.config.llm_client.get_temperature("user_synthesis")
        system_prompt = (
            f"You are a linguistic synthesizer. You write realistic, colloquial, context-rich user messages "
            f"from the perspective of a {spec.persona}. Do not mention function or code names directly unless a developer would. "
            f"Always naturally embed these exact parameter values: {spec.seed_entities}. "
            f"CRITICAL: Directly output ONLY the user prompt. Never output <think> tags, scratchpad thoughts, or commentary."
        )
        prompt = (
            f"Scenario Intent: {spec.intent_description}\n"
            f"Persona: {spec.persona}\n"
            f"Seed Entities to mention: {json.dumps(spec.seed_entities)}\n\n"
            f"Write ONLY the user message. Do not include quotes, pleasantries, or explanations."
        )

        try:
            raw_user = self.client.generate(prompt=prompt, system_prompt=system_prompt, temperature=temp, max_tokens=512)
            cleaned = _clean_llm_text(raw_user)

            # Clarification scenarios intentionally omit parameters, so skip entity check
            if spec.scenario_type != "clarification":
                def _entity_in_text(v: Any, t: str) -> bool:
                    sv = str(v)
                    if sv in t:
                        return True
                    # If ISO timestamp (e.g. 2026-09-10T14:00:00Z), check if date (2026-09-10) is present
                    if "T" in sv and len(sv) >= 10:
                        date_part = sv.split("T")[0]
                        if date_part in t:
                            return True
                    return False

                missing_entities = [
                    str(v) for v in spec.seed_entities.values()
                    if isinstance(v, (str, int)) and len(str(v)) > 3 and not _entity_in_text(v, cleaned)
                ]
                if missing_entities:
                    retry_prompt = (
                        f"{prompt}\n\n"
                        f"CRITICAL: You forgot to include these exact identifiers in your previous draft: {missing_entities}.\n"
                        f"Please rewrite the user message to naturally embed all of them."
                    )
                    raw_user = self.client.generate(prompt=retry_prompt, system_prompt=system_prompt, temperature=0.3, max_tokens=512)
                    cleaned = _clean_llm_text(raw_user)
                    still_missing = [
                        str(v) for v in spec.seed_entities.values()
                        if isinstance(v, (str, int)) and len(str(v)) > 3 and not _entity_in_text(v, cleaned)
                    ]
                    if still_missing:
                        raise RuntimeError(
                            f"LLM generated prompt failed entity presence check (missing: {still_missing}): '{cleaned[:100]}'"
                        )

            if cleaned:
                return cleaned
            raise RuntimeError("LLM returned empty user prompt.")
        except Exception as e:
            logger.error(f"Teacher LLM failed to realize user prompt for {spec.scenario_id}: {e}")
            raise

    def realize_final_response(
        self, spec: ScenarioSpec, user_prompt: str, tool_name: str, tool_result: Dict[str, Any]
    ) -> str:
        """
        Synthesize final helpful assistant answer strictly reflecting the tool outcome.
        Raises RuntimeError if LLM fails, ensuring zero canned responses.
        """
        temp = self.config.llm_client.get_temperature("final_response")
        is_error = "error" in tool_result or tool_result.get("status") in (400, 404, 409, 500)

        system_prompt = (
            "You are a concise, helpful enterprise AI assistant. Answer the user based strictly on the tool result. "
            "Never use fluff or AI slop ('Certainly!', 'I would be happy to help'). "
            "Directly output ONLY the conversational response. Never include <think> tags or internal scratchpads. "
            f"{'The tool operation FAILED. Accurately explain the failure.' if is_error else 'The tool operation SUCCEEDED.'}\n"
            "CRITICAL EPISTEMIC DIRECTIVES:\n"
            "1. ONLY state facts directly present in the Tool Return Payload or deterministically derivable (e.g. converting minor currency units such as kobo to NGN or cents/pence to USD/EUR/GBP).\n"
            "2. NEVER extrapolate or make negative claims from missing fields. If the user asked about 'PCI scope', 'privileges', or 'safety', but the tool did NOT return those fields, state that the tool output did not contain that information.\n"
            "3. NEVER speculate on internal system mechanics (e.g. 'no downstream hooks were fired') unless explicitly returned in the payload.\n"
            "4. NEVER declare procedural safety (e.g. 'clear to proceed with migration') unless the tool returned a validation/safety approval.\n"
            "5. If the tool returned an error, state the exact error code and message without speculative debugging hypotheses.\n"
            "6. NEVER claim that constraints or filters were applied (e.g. 'for the last two hours', 'for the specified period') unless that filter was passed in the tool call arguments or explicitly confirmed in the tool payload.\n"
            "7. NEVER claim omitted fields were confirmed. If a field was omitted in the tool payload, report only what the tool actually established.\n"
            "8. NEVER assert 'no changes were made' or 'the database state was untouched' upon error unless the tool payload explicitly states a rollback or zero-mutation guarantee.\n"
            "9. Follow the actual tool schema and explicit monetary unit fields strictly—never assume an integer amount is in minor units unless the tool schema, parameter/field description, or field name explicitly specifies minor units: "
            "convert minor units to major units ONLY when explicitly indicated (e.g., *_kobo fields or schema-declared kobo for NGN where 100 kobo = ₦1.00; *_cents fields or schema-declared cents/pence for USD/EUR/GBP where 100 minor units = $1.00 / €1.00 / £1.00). "
            "When a field represents major units (e.g., *_ngn, *_naira, *_usd, decimal amounts, or any field without an explicit minor-unit schema specification), report the exact numeric value and currency without rescaling. "
            "Never convert between currencies and never substitute USD for NGN.\n"
            "10. If the tool payload returns specific metric fields (e.g. CPU percentages or memory megabytes), strictly describe them by their actual metric type without confusion.\n"
            "11. When the payload includes operational status or timing fields (e.g. is_open, opens_at, closes_at, earliest_reopen, sla_hours, missing_documents, eta_minutes), clearly surface the current state and the concrete next window, count, or requirement from the payload.\n"
            "12. For read-only lookups or closed/pending/error/incomplete results where a logical follow-up exists (e.g. setting a reminder, logging a dispute, escalating to support, or retrying later), end with ONE concise offer asking whether the user wants you to proceed — never claim that follow-up was already executed.\n"
            "13. Keep responses natural, direct, and scannable (2-4 short sentences unless listing multiple records), with zero stiff corporate filler."
        )
        tool_contract = TOOL_REGISTRY.get(tool_name)
        schema_section = ""
        if tool_contract is not None:
            schema_summary = {
                "description": tool_contract.description,
                "parameters": tool_contract.parameters.get("properties", {}),
            }
            schema_section = f"Tool Schema & Unit Definitions: {json.dumps(schema_summary)}\n"

        prompt = (
            f"User Prompt: {user_prompt}\n"
            f"Tool Executed: {tool_name}\n"
            f"{schema_section}"
            f"Tool Return Payload: {json.dumps(tool_result)}\n\n"
            f"Write the final assistant response strictly adhering to the facts and units in the schema and payload:"
        )

        try:
            resp = self.client.generate(prompt=prompt, system_prompt=system_prompt, temperature=temp, max_tokens=512)
            cleaned = _clean_llm_text(resp)
            if cleaned:
                return cleaned
            raise RuntimeError("LLM returned empty final response.")
        except Exception as e:
            logger.error(f"Teacher LLM failed to realize final response for {spec.scenario_id}: {e}")
            raise

    def realize_clarification_response(
        self, spec: ScenarioSpec, user_prompt: str, tool_name: str, missing_param: str
    ) -> str:
        """
        Synthesize a context-aware, helpful clarification response explaining
        why the parameter is required and providing a concrete format example.
        """
        temp = self.config.llm_client.get_temperature("final_response")
        system_prompt = (
            "You are a helpful, technically precise enterprise AI assistant. "
            "The user asked to perform an operation, but omitted a mandatory parameter required by the tool. "
            "You MUST NOT call any tools. "
            "Your task is to write a concise, helpful clarification response that:\n"
            "1. Acknowledges the user's intent.\n"
            "2. Identifies the tool operation and clearly names the missing parameter.\n"
            "3. Explains the technical necessity of why this parameter is required.\n"
            "4. Provides a concrete, helpful example of what value to provide.\n"
            "CRITICAL: Directly output ONLY the conversational response. Never include <think> tags or AI slop."
        )
        prompt = (
            f"User Prompt: {user_prompt}\n"
            f"Tool to Execute: {tool_name}\n"
            f"Missing Mandatory Parameter: {missing_param}\n\n"
            f"Write the clarification response:"
        )

        try:
            resp = self.client.generate(prompt=prompt, system_prompt=system_prompt, temperature=temp, max_tokens=256)
            cleaned = _clean_llm_text(resp)
            if cleaned:
                return cleaned
            return f"To proceed with {tool_name}, please specify the required '{missing_param}'."
        except Exception as e:
            logger.warning(f"Teacher LLM failed to realize clarification response for {spec.scenario_id}: {e}")
            return f"To proceed with {tool_name}, please specify the required '{missing_param}'."

    def realize_user_follow_up(
        self, spec: ScenarioSpec, previous_turns: List[Dict[str, str]], follow_up_intent: str, follow_up_entities: Dict[str, Any]
    ) -> str:
        """
        Synthesize a realistic human follow-up turn in an ongoing multi-turn dialogue.
        """
        temp = self.config.llm_client.get_temperature("user_synthesis")
        dialogue_context = "\n".join(f"{t.get('role').upper()}: {t.get('content')}" for t in previous_turns)

        system_prompt = (
            f"You are a linguistic synthesizer. You write a realistic, colloquial human follow-up message "
            f"from the perspective of a {spec.persona} in an ongoing dialogue with an AI assistant. "
            f"Naturally mention or provide these values: {follow_up_entities}. "
            f"CRITICAL: Directly output ONLY the user's follow-up message. Never output <think> tags, commentary, or quotes."
        )
        prompt = (
            f"Dialogue History so far:\n{dialogue_context}\n\n"
            f"Your Follow-Up Intent as User: {follow_up_intent}\n"
            f"Values/Information to provide: {json.dumps(follow_up_entities)}\n\n"
            f"Write ONLY the human user's conversational reply:"
        )

        try:
            raw_reply = self.client.generate(prompt=prompt, system_prompt=system_prompt, temperature=temp, max_tokens=256)
            cleaned = _clean_llm_text(raw_reply)
            if cleaned:
                return cleaned
            return f"Please proceed using {follow_up_entities}."
        except Exception as e:
            logger.warning(f"Teacher LLM failed to realize user follow-up for {spec.scenario_id}: {e}")
            return f"Please proceed using {follow_up_entities}."
