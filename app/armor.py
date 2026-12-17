"""Model Armor: a filter outside the model, on the question and on the reply.

Gemini follows the prompt's rules, but a rule written in the prompt is only as
strong as the model's judgement. Model Armor is a separate Google Cloud service
that screens text for prompt injection and jailbreak attempts before Gemini sees
it, and screens Gemini's reply before the customer sees it.

Off unless MODEL_ARMOR_TEMPLATE is set to a template's full name:
    projects/PROJECT_ID/locations/LOCATION/templates/TEMPLATE_ID

Calls use Application Default Credentials (locally, run once:
gcloud auth application-default login). If Model Armor can't be reached, the
message goes through and the error is logged: the prompt's own rules still apply.
"""

import logging
from dataclasses import dataclass, field

from google.api_core.client_options import ClientOptions
from google.cloud import modelarmor_v1

logger = logging.getLogger(__name__)

MATCH = modelarmor_v1.FilterMatchState.MATCH_FOUND

# Fields of a FilterResult that can carry a match_state.
_RESULT_FIELDS = (
    "pi_and_jailbreak_filter_result",
    "rai_filter_result",
    "malicious_uri_filter_result",
    "csam_filter_filter_result",
    "virus_scan_filter_result",
)


@dataclass
class Verdict:
    blocked: bool
    filters: list[str] = field(default_factory=list)  # names of the filters that matched


def template_location(template: str) -> str:
    parts = template.split("/")
    if len(parts) != 6 or parts[0::2] != ["projects", "locations", "templates"]:
        raise ValueError(
            "MODEL_ARMOR_TEMPLATE must look like "
            "projects/PROJECT_ID/locations/LOCATION/templates/TEMPLATE_ID"
        )
    return parts[3]


class ModelArmor:
    def __init__(self, template: str, multi_language: bool = True, client=None):
        location = template_location(template)
        self.template = template
        self.multi_language = multi_language
        self.client = client or modelarmor_v1.ModelArmorClient(
            transport="rest",
            client_options=ClientOptions(api_endpoint=f"modelarmor.{location}.rep.googleapis.com"),
        )

    def check_question(self, text: str, multi_language: bool | None = None) -> Verdict:
        request = modelarmor_v1.SanitizeUserPromptRequest(
            name=self.template,
            user_prompt_data=modelarmor_v1.DataItem(text=text),
            multi_language_detection_metadata=self._language(multi_language),
        )
        return _verdict(self.client.sanitize_user_prompt(request=request).sanitization_result)

    def check_reply(self, text: str, multi_language: bool | None = None) -> Verdict:
        request = modelarmor_v1.SanitizeModelResponseRequest(
            name=self.template,
            model_response_data=modelarmor_v1.DataItem(text=text),
            multi_language_detection_metadata=self._language(multi_language),
        )
        return _verdict(self.client.sanitize_model_response(request=request).sanitization_result)

    def _language(self, multi_language: bool | None):
        enabled = self.multi_language if multi_language is None else multi_language
        # Without a source language, Model Armor detects the language itself.
        return modelarmor_v1.MultiLanguageDetectionMetadata(enable_multi_language_detection=enabled)


def _verdict(result) -> Verdict:
    matched = []
    for name, filter_result in result.filter_results.items():
        states = [getattr(getattr(filter_result, f), "match_state", 0) for f in _RESULT_FIELDS]
        sdp = filter_result.sdp_filter_result
        states += [sdp.inspect_result.match_state, sdp.deidentify_result.match_state]
        if MATCH in states:
            matched.append(name)
    return Verdict(blocked=result.filter_match_state == MATCH, filters=sorted(matched))


def screen(check, text: str) -> Verdict | None:
    """Run one Model Armor check; None if Model Armor failed (the message goes through)."""
    try:
        return check(text)
    except Exception:
        logger.exception("Model Armor check failed; letting the message through")
        return None
