"""Constrain response formats while leaving evidence checks to the semantic readers."""
from __future__ import annotations

from rsi.chat.providers.base import StructuredOutputError
from rsi.chat.support import read_json


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


CLARITY_SCHEMA = _object({"subjects": {"type": "array", "items": {"type": ["string", "null"]}}})
DRAFT_SCHEMA = _object({
    "status": {"type": "string", "enum": ["answered", "partial", "clarify", "insufficient"]},
    "claims": {"type": "array", "items": _object({
        "evidence": {"type": "array", "items": _object({
            "source": {"type": "integer"}, "quote": {"type": "string"},
        })},
        "text": {"type": "string"},
    })},
    "question": {"type": ["string", "null"]},
})
VERIFICATION_SCHEMA = _object({"claims": {"type": "array", "items": _object({
    "id": {"type": "integer"}, "supported": {"type": "boolean"},
})}})


def check_schema(schema: dict) -> None:
    """Reject schema features the native decoder can silently ignore."""
    from jsonschema import Draft202012Validator, SchemaError

    def check(node: dict) -> None:
        if not isinstance(node, dict) or set(node) - {
            "type", "properties", "required", "additionalProperties", "items", "enum",
        }:
            raise StructuredOutputError("Unsupported response schema keyword or node")
        kind = node.get("type")
        if kind is None:
            raise StructuredOutputError("Response schema nodes require a type")
        if kind == "object":
            if set(node) - {"type", "properties", "required", "additionalProperties", "enum"}:
                raise StructuredOutputError("Unsupported response schema keyword for object")
            properties = node.get("properties", {})
            if node.get("additionalProperties") is not False or set(node.get("required", [])) != set(properties):
                raise StructuredOutputError("Response objects must require all properties and reject extra properties")
            for child in properties.values():
                check(child)
        elif kind == "array":
            if set(node) - {"type", "items", "enum"}:
                raise StructuredOutputError("Unsupported response schema keyword for array")
            if "items" not in node:
                raise StructuredOutputError("Response arrays require an items schema")
            check(node["items"])
        elif set(node) - {"type", "enum"}:
            raise StructuredOutputError("Unsupported response schema keyword for type")
        if isinstance(kind, list) and kind != ["string", "null"]:
            raise StructuredOutputError("Only nullable strings support a union type")

    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise StructuredOutputError("Invalid response schema") from exc
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise StructuredOutputError("The response schema must describe an object")
    check(schema)


def validate_response(raw: str, schema: dict) -> str:
    """Check actual output, including replies from servers that ignore the format request."""
    from jsonschema import Draft202012Validator, ValidationError

    try:
        Draft202012Validator(schema).validate(read_json(raw))
    except (ValueError, TypeError, ValidationError) as exc:
        raise StructuredOutputError("The response did not match the requested schema") from exc
    return raw
