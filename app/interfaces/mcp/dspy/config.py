import os
import logging
import dspy

logger = logging.getLogger(__name__)
_configured = False


class DSPyConfig:
    @staticmethod
    def initialize() -> bool:
        global _configured
        if _configured:
            return True

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.warning("OPENAI_API_KEY not set — DSPy disabled")
            return False

        model = os.getenv("OPENAI_MODEL", "openai/gpt-4.1")
        base_url = os.getenv("OPENAI_API_BASE")
        temperature = float(os.getenv("DSPY_TEMPERATURE", "0.1"))
        max_tokens = int(os.getenv("DSPY_MAX_TOKENS", "4096"))

        kwargs = dict(model=model, api_key=api_key, temperature=temperature, max_tokens=max_tokens)
        if base_url:
            kwargs["api_base"] = base_url

        lm = dspy.LM(**kwargs, cache=False)
        dspy.configure(lm=lm)
        _configured = True
        logger.info("DSPy configured with model=%s", model)
        return True


def ensure_dspy_configured() -> bool:
    return DSPyConfig.initialize()
