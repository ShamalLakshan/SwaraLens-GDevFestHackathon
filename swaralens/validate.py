"""Pass 3: Deterministic validation of swara notation against musical and taal rules."""

from collections import Counter
import logging
from typing import Dict, List, Optional
import yaml

import config
from swaralens.schema import Bar, NotationLine, SheetTranscription

logger = logging.getLogger(__name__)


class RuleValidator:
    """Validates transcribed swara notation against predefined rules and taal structures."""

    def __init__(self, rules_path=config.RULES_PATH, taals_path=config.TAALS_PATH):
        self.rules = self._load_yaml(rules_path)
        self.taals = self._load_yaml(taals_path).get("taals", {})
        self.valid_tokens = set(self.rules.get("valid_tokens", []))
        self.sinhala_swara_map = self.rules.get("sinhala_swara_map", {})

    def _load_yaml(self, path) -> dict:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.error("Failed to load YAML configuration at %s: %s", path, e)
            return {}

    def get_taal_info(self, taal_name: Optional[str]) -> dict:
        """Find matching taal configuration by name, alias, or embedded time signature."""
        if not taal_name:
            return self.taals.get("keherwa", {"beats_per_bar": 4, "name": "Keherwa"})

        norm = taal_name.strip().lower()
        for key, info in self.taals.items():
            if norm == key or norm == info.get("name", "").lower():
                return info
            for alias in info.get("aliases", []):
                if norm == alias.lower():
                    return info

        # Substring fallback for strings like "4/4 Time" or "C 4/4" or "6/8"
        for sig, taal_key in [("4/4", "keherwa"), ("3/4", "dadra"), ("6/8", "six_eight"), ("2/4", "two_four")]:
            if sig in norm and taal_key in self.taals:
                return self.taals[taal_key]

        # Default fallback
        return {"beats_per_bar": 4, "beats": 8, "name": taal_name}

    def infer_taal_if_unspecified(self, sheet: SheetTranscription, header_taal: Optional[str]) -> str:
        """Keep explicit header taal, or infer 3/4 (Dadra) / 6/8 when bars overwhelmingly follow 3 or 6 beats."""
        if header_taal and header_taal.strip():
            info = self.get_taal_info(header_taal)
            return info.get("name", header_taal)

        bar_totals: List[int] = []
        for line in sheet.lines:
            for bar in line.bars:
                total = sum(n.duration_beats for n in bar.notes)
                if total > 0:
                    bar_totals.append(round(total))

        if len(bar_totals) >= 4:
            most_common, count = Counter(bar_totals).most_common(1)[0]
            if count / len(bar_totals) >= 0.65:
                if most_common == 3:
                    return "Dadra"
                if most_common == 6:
                    return "6/8 Meter"

        return "Keherwa"

    def validate_bar(self, bar: Bar, taal_name: str) -> bool:
        """Validate an individual bar for beat consistency, symbol validity, and modifier constraints."""
        errors: List[str] = []
        taal_info = self.get_taal_info(taal_name)
        expected_beats = float(taal_info.get("beats_per_bar", 4))

        # 1. Calculate beat total
        total_beats = sum(note.duration_beats for note in bar.notes)
        bar.total_beats = round(total_beats, 3)

        if not bar.notes:
            errors.append("Empty bar contains no notes.")

        # Allow minor floating point tolerance (e.g. 0.333 * 3 = 0.999)
        if abs(bar.total_beats - expected_beats) > 0.05:
            errors.append(
                f"Beat count mismatch: bar has {bar.total_beats} beats, but taal '{taal_info.get('name')}' expects {expected_beats} beats per bar."
            )

        # 2. Check each note token
        for idx, note in enumerate(bar.notes):
            if note.duration_beats <= 0:
                errors.append(f"Note {idx+1}: Non-positive duration {note.duration_beats}.")

            # Check valid token
            if note.swara not in self.valid_tokens:
                errors.append(f"Note {idx+1}: Invalid swara symbol '{note.swara}'.")

            # Check achala (immovable) swaras: Sa and Pa cannot be komal or tivra
            if note.swara in ["sa", "pa"] and note.modifier != "shuddha":
                errors.append(f"Note {idx+1}: Swara '{note.swara}' is achala and cannot be '{note.modifier}'.")

            # Check tivra: only Ma can be tivra
            if note.modifier == "tivra" and note.swara != "ma":
                errors.append(f"Note {idx+1}: Only 'ma' can be tivra, found '{note.swara}'.")

            # Check sustain or rest modifier
            if note.swara in ["sustain", "rest"] and note.modifier != "shuddha":
                note.modifier = "shuddha"

        bar.validation_errors = errors
        bar.is_valid = len(errors) == 0
        return bar.is_valid

    def validate_line(self, line: NotationLine, taal_name: str) -> bool:
        """Validate all bars in a notation line."""
        all_valid = True
        for bar in line.bars:
            valid = self.validate_bar(bar, taal_name)
            if not valid:
                all_valid = False
        return all_valid

    def validate_sheet(self, sheet: SheetTranscription) -> Dict[str, any]:
        """Validate the full sheet transcription, returning summary statistics."""
        total_bars = 0
        valid_bars = 0
        all_errors = []

        for line in sheet.lines:
            for bar in line.bars:
                total_bars += 1
                is_valid = self.validate_bar(bar, sheet.taal or "Keherwa")
                if is_valid:
                    valid_bars += 1
                else:
                    all_errors.extend([f"Line {line.line_index}, Bar {bar.bar_index}: {err}" for err in bar.validation_errors])

        validity_rate = (valid_bars / total_bars) if total_bars > 0 else 1.0
        return {
            "total_bars": total_bars,
            "valid_bars": valid_bars,
            "invalid_bars": total_bars - valid_bars,
            "validity_rate": round(validity_rate, 4),
            "errors": all_errors,
        }
