"""Pass 4: Targeted repair agent for invalid bars using Gemini Flash."""

import logging
from typing import Optional
from PIL import Image

import config
from swaralens.gemini import GeminiService
from swaralens.prompts import REPAIR_PROMPT
from swaralens.schema import Bar, LLMBar
from swaralens.validate import RuleValidator

logger = logging.getLogger(__name__)


class RepairAgent:
    """Agent that performs targeted re-querying of failing bars using Gemini."""

    def __init__(
        self,
        gemini_service: GeminiService,
        validator: Optional[RuleValidator] = None,
        max_retries: int = config.MAX_REPAIR_RETRIES,
        model: str = config.GEMINI_FLASH_MODEL,
    ):
        self.gemini = gemini_service
        self.validator = validator or RuleValidator()
        self.max_retries = max_retries
        self.model = model

    def repair_bar(
        self,
        bar: Bar,
        taal_name: str,
        crop_image: Optional[Image.Image] = None,
        total_bars: int = 1,
        use_cache: bool = True,
    ) -> Bar:
        """Attempt to iteratively repair an invalid bar up to max_retries."""
        if bar.is_valid:
            return bar

        taal_info = self.validator.get_taal_info(taal_name)
        expected_beats = float(taal_info.get("beats_per_bar", 4))

        current_bar = bar
        for attempt in range(1, self.max_retries + 1):
            error_details = "\n".join(f"- {err}" for err in current_bar.validation_errors)
            current_tokens = ", ".join(
                f"{n.raw_symbol}({n.swara}/{n.modifier}/{n.octave}/{n.duration_beats:g}b)"
                for n in current_bar.notes
            ) or "(empty)"
            prompt = REPAIR_PROMPT.format(
                bar_num=current_bar.bar_index + 1,
                total_bars=max(total_bars, current_bar.bar_index + 1),
                bar_index=current_bar.bar_index,
                current_tokens=current_tokens,
                error_details=error_details,
                taal_name=taal_info.get("name", taal_name),
                expected_beats=expected_beats,
            )

            logger.info(
                "Attempting repair for Bar %d/%d (attempt %d/%d)...",
                current_bar.bar_index + 1,
                total_bars,
                attempt,
                self.max_retries,
            )

            try:
                llm_bar = self.gemini.generate_structured(
                    model=self.model,
                    prompt=prompt,
                    response_schema=LLMBar,
                    image=crop_image,
                    use_cache=use_cache if attempt == 1 else False,
                    thinking_budget=512,
                    max_output_tokens=2048,
                )
                repaired = llm_bar.to_bar(index_override=current_bar.bar_index)

                is_valid = self.validator.validate_bar(repaired, taal_name)
                if is_valid:
                    logger.info("Successfully repaired Bar %d on attempt %d!", current_bar.bar_index + 1, attempt)
                    return repaired

                # Keep whichever attempt is closer to expected beats and non-empty
                if repaired.notes and (
                    not current_bar.notes
                    or abs(repaired.total_beats - expected_beats) <= abs(current_bar.total_beats - expected_beats)
                ):
                    current_bar = repaired
            except Exception as e:
                logger.warning("Repair query attempt %d failed: %s", attempt, e)

        # If still failing after max retries, flag bar with low confidence
        for note in current_bar.notes:
            note.confidence = min(note.confidence, 0.40)

        logger.warning(
            "Bar %d could not be fully repaired after %d attempts. Flagged as low-confidence.",
            current_bar.bar_index + 1,
            self.max_retries,
        )
        return current_bar
