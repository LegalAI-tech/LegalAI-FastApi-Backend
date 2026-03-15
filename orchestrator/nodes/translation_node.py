from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger


translation_agent = service_registry.translation_agent


async def translation_node(state: GraphState) -> GraphState:
    """
    Handles translation for both:
    - Query normalization (→ English)
    - Final response translation (→ target language)
    """

    try:

        detected_lang = state.get("detected_language")
        target_lang = state.get("output_language")

        query = state.get("translated_query") or state.get("query")
        final_response = state.get("final_response")


        # QUERY TRANSLATION (Pre-Agent)
        if query and not state.get("translated_query"):

            if (
                detected_lang
                and detected_lang not in ["en", "", "string"]
            ):

                logger.info(
                    f"[TranslationNode] Translating query {detected_lang} → en"
                )

                result = await translation_agent.run({
                    "text": query,
                    "source_lang": detected_lang,
                    "target_lang": "en"
                })

                if result.get("status") == "success":

                    translated = result.get("output")

                    state["translated_query"] = translated

                else:

                    logger.warning(
                        "Query translation failed, using original query"
                    )

                    state["translated_query"] = query

                # Observability
                state.setdefault("agents_used", []).append("translation")

                state.setdefault("agent_outputs", {})[
                    "query_translation"
                ] = result

                state.setdefault("execution_trace", []).append({
                    "agent": "translation",
                    "stage": "query_translation",
                    "source": detected_lang,
                    "target": "en"
                })

            else:

                state["translated_query"] = query


        
        # RESPONSE TRANSLATION
        if final_response and not state.get("translated_response"):

            if (
                target_lang
                and target_lang not in ["en", "", "string"]
            ):

                logger.info(
                    f"[TranslationNode] Translating response en → {target_lang}"
                )

                result = await translation_agent.run({
                    "text": final_response,
                    "source_lang": "en",
                    "target_lang": target_lang
                })

                if result.get("status") == "success":

                    translated = result.get("output")

                    state["translated_response"] = translated
                    state["final_response"] = translated

                else:

                    logger.warning(
                        "Response translation failed, returning English"
                    )

                    state["translated_response"] = final_response

                # Observability
                state.setdefault("agents_used", []).append("translation")

                state.setdefault("agent_outputs", {})[
                    "response_translation"
                ] = result

                state.setdefault("execution_trace", []).append({
                    "agent": "translation",
                    "stage": "response_translation",
                    "source": "en",
                    "target": target_lang
                })

            else:

                state["translated_response"] = final_response

        return state


    except Exception as e:

        logger.error("[TranslationNode] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state