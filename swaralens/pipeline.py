"""End-to-end orchestration pipeline for Swara Lens."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union
from PIL import Image

import config
from swaralens.gemini import GeminiService
from swaralens.layout import crop_lines, detect_layout
from swaralens.mapper import SwaraMapper, normalize_tonic
from swaralens.prompts import EXPLAIN_PROMPT, LINE_TRANSCRIPTION_PROMPT
from swaralens.render import midi_to_bytes, render_midi, synthesize_wav
from swaralens.repair import RepairAgent
from swaralens.schema import (
    Bar,
    LLMExplanation,
    LLMSheetTranscription,
    NotationLine,
    SheetTranscription,
)
from swaralens.transcribe import transcribe_line
from swaralens.validate import RuleValidator

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class SwaraLensPipeline:
    """Orchestrates the multi-pass agentic transcription pipeline (Configs A, B, C)."""

    def __init__(self, api_key: Optional[Union[str, List[str]]] = None):
        self.gemini = GeminiService(api_key=api_key)
        self.validator = RuleValidator()
        self.mapper = SwaraMapper()
        self.repair_agent = RepairAgent(gemini_service=self.gemini, validator=self.validator)

    def run(
        self,
        image: Image.Image,
        tonic: str = "C",
        config_level: str = "C",
        enable_voting: bool = False,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> SheetTranscription:
        """Run the end-to-end transcription pipeline.

        Args:
            image: PIL Image of the swara notation sheet.
            tonic: Selected root tonic pitch Sa (e.g. "C", "D", "Eb", or "auto").
            config_level: "A" (single-shot), "B" (layout + lines), "C" (layout + lines + validate & repair).
            enable_voting: Whether to transcribe lines multiple times and vote.
            progress_callback: Optional callback(step_name, progress_0_to_1).
        """
        config_level = config_level.upper()
        start_time = time.time()

        def report(step: str, prog: float):
            logger.info("[%s] Progress: %.1f%% - %s", config_level, prog * 100, step)
            if progress_callback:
                progress_callback(step, prog)

        report("Initializing Pipeline", 0.05)

        # -------------------------------------------------------------
        # CONFIG A: Single-shot whole page baseline
        # -------------------------------------------------------------
        if config_level == "A":
            report("Running Single-Shot Full Page Transcription (Config A)", 0.20)
            chosen_tonic = normalize_tonic(tonic if tonic.lower() != "auto" else "C")
            sheet = self._run_config_a(image, chosen_tonic)
            report("Validating & mapping Western notes", 0.80)
            self.validator.validate_sheet(sheet)
            self.mapper.map_sheet(sheet, tonic=chosen_tonic)
            sheet.metadata["pipeline_runtime_sec"] = round(time.time() - start_time, 2)
            sheet.metadata["config_level"] = config_level
            report("Complete", 1.0)
            return sheet

        # -------------------------------------------------------------
        # PASS 1: Layout Detection & CV Refinement - Configs B and C
        # -------------------------------------------------------------
        report("Pass 1: Detecting Layout & Refining Line Crops", 0.15)
        layout = detect_layout(image, gemini_service=self.gemini)
        line_crops = crop_lines(image, layout)

        resolved_tonic = (
            normalize_tonic(layout.header.tonic or "C")
            if tonic.lower() == "auto"
            else normalize_tonic(tonic)
        )

        sheet = SheetTranscription(
            title=layout.header.title or "Untitled Composition",
            raga=layout.header.raga or "Bilawal",
            taal=layout.header.taal or "Keherwa",
            tempo_bpm=layout.header.tempo_bpm or 80,
            tonic=resolved_tonic,
            lines=[],
            metadata={
                "layout": layout.model_dump(),
                "detected_tonic": layout.header.tonic,
                "taal_explicit": bool(layout.header.taal),
            },
        )

        # -------------------------------------------------------------
        # PASS 2: Parallel Line Transcription (Gemini Flash) - Configs B and C
        # -------------------------------------------------------------
        total_lines = len(line_crops)
        transcribed_lines: Dict[int, NotationLine] = {}
        crop_dict: Dict[int, Image.Image] = {idx: crop_img for idx, (_, crop_img) in enumerate(line_crops)}

        if total_lines > 0:
            max_workers = min(3, total_lines)
            completed_count = 0
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(
                        transcribe_line,
                        line_image=crop_img,
                        line_index=idx,
                        gemini_service=self.gemini,
                        enable_voting=enable_voting,
                    ): idx
                    for idx, (_, crop_img) in enumerate(line_crops)
                }
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    completed_count += 1
                    try:
                        transcribed_lines[idx] = future.result()
                    except Exception as e:
                        logger.error("Unexpected error transcribing line %d: %s", idx, e)
                        transcribed_lines[idx] = NotationLine(line_index=idx, bars=[])
                    step_pct = 0.25 + (0.35 * (completed_count / total_lines))
                    report(
                        f"Pass 2: Transcribed Line {completed_count}/{total_lines} (Gemini Flash)",
                        step_pct,
                    )

        ordered_lines = [transcribed_lines[i] for i in range(total_lines) if i in transcribed_lines]
        non_empty_lines = [ln for ln in ordered_lines if ln.bars]
        sheet.lines = non_empty_lines if non_empty_lines else ordered_lines

        # Rebuild crop_dict aligned to final sheet.lines indices
        aligned_crops: Dict[int, Image.Image] = {}
        for new_idx, ln in enumerate(sheet.lines):
            orig_idx = ln.line_index
            if orig_idx in crop_dict:
                aligned_crops[new_idx] = crop_dict[orig_idx]
            ln.line_index = new_idx

        # Infer meter if header didn't specify taal (e.g. 3/4 or 6/8 songs)
        effective_taal = self.validator.infer_taal_if_unspecified(sheet, layout.header.taal)
        sheet.taal = effective_taal

        # If Config B, stop after transcription, validation, and mapping
        if config_level == "B":
            report("Validating lines (Config B)", 0.70)
            self.validator.validate_sheet(sheet)
            report("Mapping notes (Config B)", 0.85)
            self.mapper.map_sheet(sheet, tonic=resolved_tonic)
            sheet.metadata["pipeline_runtime_sec"] = round(time.time() - start_time, 2)
            sheet.metadata["config_level"] = config_level
            report("Complete", 1.0)
            return sheet

        # -------------------------------------------------------------
        # PASS 3 & 4: Deterministic Validation & Targeted Repair (Config C)
        # -------------------------------------------------------------
        report("Pass 3 & 4: Validating & Targeted Repair Loop (Gemini)", 0.65)
        failing_tasks: List[Tuple[NotationLine, int, Bar, Optional[Image.Image], int]] = []

        for line in sheet.lines:
            line_img = aligned_crops.get(line.line_index)
            total_bars = len(line.bars)
            for b_idx, bar in enumerate(line.bars):
                is_valid = self.validator.validate_bar(bar, effective_taal)
                if not is_valid:
                    failing_tasks.append((line, b_idx, bar, line_img, total_bars))

        if failing_tasks:
            logger.info("Triggering Repair Agent for %d invalid bar(s)...", len(failing_tasks))
            with ThreadPoolExecutor(max_workers=min(3, len(failing_tasks))) as executor:
                future_map = {
                    executor.submit(
                        self.repair_agent.repair_bar,
                        bar=bar,
                        taal_name=effective_taal,
                        crop_image=line_img,
                        total_bars=total_bars,
                    ): (line, b_idx)
                    for (line, b_idx, bar, line_img, total_bars) in failing_tasks
                }
                for future in as_completed(future_map):
                    line, b_idx = future_map[future]
                    try:
                        repaired_bar = future.result()
                        line.bars[b_idx] = repaired_bar
                    except Exception as e:
                        logger.warning("Repair failed for Line %d Bar %d: %s", line.line_index, b_idx, e)

            # Refresh raw_text on repaired lines and run final validation
            for line in sheet.lines:
                if line.bars:
                    line.raw_text = (
                        "| " + " | ".join(" ".join(n.raw_symbol for n in b.notes) for b in line.bars) + " |"
                    )
            self.validator.validate_sheet(sheet)

        # -------------------------------------------------------------
        # PASS 5: Map Swaras to Western Note Names and MIDI pitches
        # -------------------------------------------------------------
        report("Pass 5: Mapping Swaras to Western Notes", 0.80)
        self.mapper.map_sheet(sheet, tonic=resolved_tonic)

        # -------------------------------------------------------------
        # PASS 7: Musical & Cultural Explanation (Sinhala + English)
        # -------------------------------------------------------------
        report("Pass 7: Generating Cultural & Musicological Explanation", 0.90)
        self._generate_explanation(sheet)

        duration = time.time() - start_time
        sheet.metadata["pipeline_runtime_sec"] = round(duration, 2)
        sheet.metadata["config_level"] = config_level
        report(f"Pipeline Complete in {duration:.1f}s", 1.0)
        return sheet

    def _run_config_a(self, image: Image.Image, tonic: str) -> SheetTranscription:
        """Config A: Baseline single-shot whole-page transcription."""
        prompt = (
            LINE_TRANSCRIPTION_PROMPT
            + "\n\nTranscribe ALL notation lines and bars present on this entire sheet into `lines`, `bars`, and `notes`."
        )
        try:
            llm_sheet = self.gemini.generate_structured(
                model=config.GEMINI_FLASH_MODEL,
                prompt=prompt,
                response_schema=LLMSheetTranscription,
                image=image,
                thinking_budget=512,
                max_output_tokens=8192,
            )
            return llm_sheet.to_sheet_transcription(tonic=tonic)
        except Exception as e:
            logger.error("Config A single-shot failed: %s. Using heuristic fallback.", e)
            return SheetTranscription(
                title="Single Shot Baseline",
                tonic=tonic,
                lines=[
                    NotationLine(
                        line_index=0,
                        raw_text="Fallback baseline transcription",
                    )
                ],
            )

    def _generate_explanation(self, sheet: SheetTranscription):
        """Pass 7: Produce bilingual musicological explanation."""
        prompt = EXPLAIN_PROMPT.format(
            title=sheet.title or "Untitled",
            raga=sheet.raga or "Standard Scale",
            taal=sheet.taal or "Keherwa",
            tempo_bpm=sheet.tempo_bpm or 80,
            tonic=sheet.tonic or "C",
        )
        try:
            res = self.gemini.generate_structured(
                model=config.GEMINI_FLASH_MODEL,
                prompt=prompt,
                response_schema=LLMExplanation,
                thinking_budget=0,
                max_output_tokens=2048,
            )
            sheet.explanation_en = res.explanation_en
            sheet.explanation_si = res.explanation_si
        except Exception as e:
            logger.warning("Could not generate explanation: %s", e)
            sheet.explanation_en = f"Raga {sheet.raga or 'scale'} set in {sheet.taal} taal."
            sheet.explanation_si = f"රාගය: {sheet.raga or 'සම්මත'} | තාලය: {sheet.taal}"


def main():
    """CLI entrypoint for Swara Lens."""
    from swaralens.mapper import format_lead_sheet
    from swaralens.sheet_renderer import render_western_sheet_image

    parser = argparse.ArgumentParser(description="Swara Lens CLI: Digitize Sinhala Swara Notation into Western Pitch")
    parser.add_argument("image_path", help="Path to notation sheet image")
    parser.add_argument("--tonic", default="C", help="Root tonic pitch (default: C, or 'auto')")
    parser.add_argument("--config", default="C", choices=["A", "B", "C"], help="Pipeline config level")
    parser.add_argument("--show-octaves", action="store_true", help="Include octave numbers (e.g. C4) in Western notes")
    parser.add_argument("--out-txt", default=None, help="Output path for Western lead sheet text file")
    parser.add_argument("--out-sheet", default=None, help="Output path for Western score PNG image")
    parser.add_argument("--out-midi", default=None, help="Output path for MIDI file")
    parser.add_argument("--out-wav", default=None, help="Output path for synthesized WAV")
    args = parser.parse_args()

    img_path = Path(args.image_path)
    if not img_path.exists():
        print(f"Error: image file {img_path} does not exist.")
        sys.exit(1)

    img = Image.open(img_path)
    pipeline = SwaraLensPipeline()
    result = pipeline.run(image=img, tonic=args.tonic, config_level=args.config)

    lead_text = format_lead_sheet(result, include_octave=args.show_octaves)
    print("\n" + lead_text)

    if args.out_txt:
        Path(args.out_txt).write_text(lead_text, encoding="utf-8")
        print(f"\nLead sheet exported to: {args.out_txt}")

    if args.out_sheet:
        render_western_sheet_image(result, output_path=Path(args.out_sheet), include_octave=args.show_octaves)
        print(f"Western sheet graphic exported to: {args.out_sheet}")

    if args.out_midi:
        render_midi(result, args.out_midi)
        print(f"MIDI exported to: {args.out_midi}")

    if args.out_wav:
        synthesize_wav(result, args.out_wav)
        print(f"WAV audio exported to: {args.out_wav}")


if __name__ == "__main__":
    main()
