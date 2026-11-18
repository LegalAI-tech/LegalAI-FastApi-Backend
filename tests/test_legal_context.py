import asyncio

import tests._stubs  # noqa: F401  (must come before importing app modules)

import orchestrator.nodes.synthesizer_node as synthesizer
from prompts.chat import MAIN_CHAT_PROMPT
from services.docgen_service import LEGACY_CRIMINAL_CODE_TEMPLATES, legacy_code_warning
from prompts.shared import CRIMINAL_CODE_GUIDANCE


def test_guidance_names_every_old_and_new_code():
    for code in ("BNS", "IPC", "BNSS", "CrPC", "BSA", "Indian Evidence Act", "1 July 2024"):
        assert code in CRIMINAL_CODE_GUIDANCE, code


def test_chat_prompt_still_formats_and_carries_guidance():
    messages = MAIN_CHAT_PROMPT.format_messages(
        audience="", today="6 November 2026", summary="", recent_block="", user_input="Is cheating bailable?"
    )
    system = messages[0].content

    assert "Section 420 IPC (now Section 318(4) BNS)" in system
    assert CRIMINAL_CODE_GUIDANCE in system


def test_final_answer_prompt_carries_guidance():
    captured = {}

    async def fake_llm(prompt):
        captured["prompt"] = prompt
        return '{"final_response": "ok", "updated_summary": "s"}'

    synthesizer.llm_generate = fake_llm
    asyncio.run(synthesizer._llm_synthesize(query="Is cheating bailable?", previous_summary="", chat="c"))

    assert CRIMINAL_CODE_GUIDANCE in captured["prompt"]


def test_each_legacy_template_gets_a_specific_warning():
    for template, (old_code, new_code, _) in LEGACY_CRIMINAL_CODE_TEMPLATES.items():
        warning = legacy_code_warning(template)
        assert f"cites {old_code} sections" in warning
        assert f"the {new_code} equivalents apply" in warning
        # The Node backend drops non-ASCII characters from the warning header
        assert warning.isascii(), template


def test_defamation_warning_calls_out_the_wrong_section():
    assert "Section 356 IPC" in legacy_code_warning("defamation_notice.j2")


def test_unaffected_templates_get_no_warning():
    for template in ("rent_agreement.j2", "loan_agreement.j2", "affidavit.j2"):
        assert legacy_code_warning(template) is None


def test_combined_warning_fits_the_header_limit():
    incomplete = (
        "Document is incomplete: 12 field(s) need to be filled. "
        "Review placeholders marked with [FIELD NAME] before final submission."
    )
    for template in LEGACY_CRIMINAL_CODE_TEMPLATES:
        assert len(f"{incomplete} {legacy_code_warning(template)}") <= 500, template


if __name__ == "__main__":
    # Lets the suite run without pytest installed: python -m tests.test_legal_context
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")
